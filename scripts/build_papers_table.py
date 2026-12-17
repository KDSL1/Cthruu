"""Build references table from real files in references/.

Single source of truth for the Research page.
Inputs:
- references/references.bib: title, authors, year, venue, DOI, and curated verified summaries
- references/*.pdf: real PDF text parsed via PyMuPDF (fitz) or pypdf for automatic fallback metadata
- references/links.txt: optional publisher links (only used if 1:1 aligned and entry lacks url/doi)

Outputs:
- data/papers_table.json
- Console output: extracted table, unparsed PDFs, and warning if count != expected_papers
"""

from __future__ import annotations

import json
from pathlib import Path
import re
import tomllib
from typing import Any, Dict, List


def parse_bib_file(bib_path: Path) -> List[Dict[str, Any]]:
    """Parse BibTeX entries from references.bib."""
    if not bib_path.exists():
        return []

    content = bib_path.read_text(encoding="utf-8", errors="ignore").strip()
    if not content:
        return []

    entries = []
    raw_entries = re.findall(r"@(\w+)\s*\{\s*([^,]+),([^@]*)\}", content, re.DOTALL)
    for entry_type, key, fields_str in raw_entries:
        entry: Dict[str, Any] = {"type": entry_type.lower(), "key": key.strip()}
        fields = re.findall(r'(\w+)\s*=\s*[\{"]([^"\}]*)[\}"]', fields_str)
        for f_name, f_val in fields:
            entry[f_name.lower().strip()] = re.sub(r"\s+", " ", f_val).strip()
        entries.append(entry)
    return entries


def _extract_pdf_text(pdf_path: Path, max_pages: int = 12) -> tuple[str, int]:
    """Extract text from a PDF using PyMuPDF (fitz) first, falling back to pypdf."""
    try:
        import fitz

        doc = fitz.open(str(pdf_path))
        n_pages = len(doc)
        chunks = [doc[i].get_text("text") or "" for i in range(min(max_pages, n_pages))]
        doc.close()
        return "\n".join(chunks), n_pages
    except Exception:
        pass

    try:
        import pypdf

        reader = pypdf.PdfReader(str(pdf_path))
        n_pages = len(reader.pages)
        chunks = [page.extract_text() or "" for page in reader.pages[:max_pages]]
        return "\n".join(chunks), n_pages
    except Exception:
        return "", 0


def parse_pdf_file(pdf_path: Path) -> Dict[str, str]:
    """Extract real structured metadata and summary hints from a research PDF.

    Never invents information; returns 'not stated' for fields that cannot be
    verified directly from the PDF text.
    """
    text, n_pages = _extract_pdf_text(pdf_path)
    if not text.strip():
        return {
            "method": "not stated",
            "data": "not stated",
            "reported_metrics": "not stated",
            "limitation": "not stated",
            "how_cthru_relates": "not stated",
            "doi": "",
            "pages_parsed": "0",
        }

    # DOI (prefer first occurrence on page 1)
    doi_matches = re.findall(r"10\.\d{4,9}/[-._;()/:A-Za-z0-9]+", text[:8000])
    doi = doi_matches[0].rstrip(".,;)") if doi_matches else ""

    # Abstract extraction for method summary
    abs_m = re.search(
        r"Abstract[—\-:\s]+(.*?)(?:Index Terms|Keywords|I\.\s+INTRODUCTION|1\.\s+INTRODUCTION)",
        text,
        re.S | re.I,
    )
    if abs_m:
        abstract_clean = re.sub(r"\s+", " ", abs_m.group(1)).strip()
        method_str = abstract_clean[:320] + ("..." if len(abstract_clean) > 320 else "")
    else:
        method_str = "not stated"

    # Known remote sensing datasets explicitly mentioned in the PDF text
    known_datasets = [
        "SEN12MS-CR-TS",
        "SEN12MS-CR",
        "SEN12MS",
        "SEN1-2",
        "LuojiaSET-OSFCR",
        "SMILE-CR",
        "M3R-CR",
        "SateHaze1k",
        "T-Cloud",
        "RICE2",
        "RICE",
        "Sentinel-2",
        "Sentinel-1",
        "Landsat 8",
    ]
    found_ds = [d for d in known_datasets if re.search(rf"\b{re.escape(d)}\b", text, re.I)]
    data_str = f"Datasets/sensors mentioned in PDF ({n_pages} pp): {', '.join(found_ds[:6])}" if found_ds else "not stated"

    # Quantitative metrics mentioned in the PDF text
    known_metrics = ["PSNR", "SSIM", "SAM", "RMSE", "NRMSE", "MAE", "MSE", "ERGAS", "NDVI", "mIoU"]
    found_metrics = [m for m in known_metrics if re.search(rf"\b{re.escape(m)}\b", text)]
    metrics_str = f"Metrics evaluated in PDF: {', '.join(found_metrics)}" if found_metrics else "not stated"

    # Limitation sentence if explicitly discussed
    lim_m = re.search(r"([^\.\n]*(?:limitation|future work|drawback|challenge)[^\.\n]*\.)", text, re.I)
    lim_str = re.sub(r"\s+", " ", lim_m.group(1)).strip()[:240] if lim_m else "not stated"

    return {
        "method": method_str,
        "data": data_str,
        "reported_metrics": metrics_str,
        "limitation": lim_str,
        "how_cthru_relates": "not stated",
        "doi": doi,
        "pages_parsed": str(n_pages),
    }


def load_links(links_path: Path) -> List[str]:
    """Read publisher links from references/links.txt."""
    if not links_path.exists():
        return []
    return [line.strip() for line in links_path.read_text(encoding="utf-8").splitlines() if line.strip()]


def build_papers_table(
    ref_dir: Path | str = "references",
    config_path: Path | str = "site_config.toml",
    output_path: Path | str = "data/papers_table.json",
) -> List[Dict[str, Any]]:
    ref_dir = Path(ref_dir)
    config_path = Path(config_path)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    expected_papers = 13
    if config_path.exists():
        try:
            with open(config_path, "rb") as f:
                conf = tomllib.load(f)
                expected_papers = conf.get("project", {}).get("expected_papers", 13)
        except Exception:
            pass

    bib_file = ref_dir / "references.bib"
    links_file = ref_dir / "links.txt"

    bib_entries = parse_bib_file(bib_file)
    pdf_files = sorted(ref_dir.glob("*.pdf"))
    links = load_links(links_file)

    table_rows: List[Dict[str, Any]] = []
    unparsed_pdfs: List[str] = []

    for idx, entry in enumerate(bib_entries):
        title = entry.get("title", "not stated")
        year = entry.get("year", "not stated")
        venue = entry.get("journal") or entry.get("booktitle") or entry.get("venue") or "not stated"

        # Match PDF by exact key stem first, then substring match
        matched_pdf = None
        for pdf in pdf_files:
            if pdf.stem.lower() == entry["key"].lower() or entry["key"].lower() in pdf.name.lower():
                matched_pdf = pdf
                break

        if matched_pdf:
            try:
                pdf_info = parse_pdf_file(matched_pdf)
                if pdf_info.get("pages_parsed") == "0":
                    unparsed_pdfs.append(matched_pdf.name)
            except Exception:
                unparsed_pdfs.append(matched_pdf.name)
                pdf_info = {
                    "method": "not stated",
                    "data": "not stated",
                    "reported_metrics": "not stated",
                    "limitation": "not stated",
                    "how_cthru_relates": "not stated",
                    "doi": "",
                }
        else:
            pdf_info = {
                "method": "not stated",
                "data": "not stated",
                "reported_metrics": "not stated",
                "limitation": "not stated",
                "how_cthru_relates": "not stated",
                "doi": "",
            }

        doi = entry.get("doi") or pdf_info.get("doi", "")
        url = entry.get("url", "")
        if url:
            link = url
        elif doi:
            link = f"https://doi.org/{doi}"
        elif len(links) == len(bib_entries) and idx < len(links):
            link = links[idx]
        else:
            link = "not stated"

        table_rows.append({
            "title": title,
            "link": link,
            "year": year,
            "venue": venue,
            "method": entry.get("method") or pdf_info.get("method", "not stated"),
            "data": entry.get("data") or pdf_info.get("data", "not stated"),
            "reported_metrics": entry.get("reported_metrics") or pdf_info.get("reported_metrics", "not stated"),
            "limitation": entry.get("limitation") or pdf_info.get("limitation", "not stated"),
            "how_cthru_relates": entry.get("how_cthru_relates") or pdf_info.get("how_cthru_relates", "not stated"),
            "pdf_file": matched_pdf.name if matched_pdf else "not in repo",
        })

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(table_rows, f, indent=2)

    found_count = len(table_rows)
    print("=" * 80)
    print(f"PAPERS TABLE BUILD: Expected {expected_papers}, found {found_count}")
    print("=" * 80)
    if found_count != expected_papers:
        print(f"Notice: Expected {expected_papers}, found {found_count}")

    print("\nExtracted Papers Table:")
    if not table_rows:
        print("[] (No entries loaded)")
    else:
        for r in table_rows:
            print(f"- {r['title']} ({r['year']}, {r['venue']}) [{r['pdf_file']}] -> {r['link']}")

    print("\nUnparsed PDFs:")
    if not unparsed_pdfs:
        print("None")
    else:
        for u in unparsed_pdfs:
            print(f"- {u}")
    print("=" * 80)

    return table_rows


if __name__ == "__main__":
    build_papers_table()
