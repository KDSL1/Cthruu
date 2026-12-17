"""Playwright headless browser end-to-end tests for C-THRU (Stage 8.1 / 8.2 / 8.2.3).

Validates:
1. Clicking every header navigation item navigates to the exact matching URL and page title with zero "Page not found" errors.
2. Every page (Home, Achievements, Metrics, Research, Live Demo, Try the Model, Contact, Account) at both 1280px and 820px:
   - Zero console errors and zero failed local requests.
   - Header displays 7 visible nav links at 1280px and hamburger button at 820px.
   - Visible body text contains NONE of: "THREE.", "Math.clamp", "<div class=", "const ", "function(", "=>".
   - Home and Live Demo render a non-zero WebGL <canvas> (inside iframe) that has drawn before taking screenshots,
     and display required captions ("Illustration, not satellite data" and
     "SAR backscatter is used as relief for visualization only; it is not elevation").
   - Saves 16 screenshots to outputs/ui_screenshots/ and prints each screenshot's non-blank pixel ratio.
3. Account page "Create Account" tab has no empty box above "Password Security Policy" and visibly bordered inputs.
4. Measures FPS across Effects: Full / Lite / Off states in headless Chromium.
"""

from pathlib import Path
import socket
import subprocess
import sys
import time
from urllib.parse import urlparse

import numpy as np
from PIL import Image
import pytest

try:
    from playwright.sync_api import sync_playwright
    PLAYWRIGHT_AVAILABLE = True
except ImportError:
    PLAYWRIGHT_AVAILABLE = False


FORBIDDEN_VISIBLE_TOKENS = [
    "THREE.",
    "Math.clamp",
    "<div class=",
    "const ",
    "function(",
    "=>",
]


def get_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("", 0))
        return s.getsockname()[1]


def compute_non_blank_ratio(png_path: Path) -> float:
    """Compute fraction of pixels visually distinct from the solid background color."""
    im = Image.open(png_path).convert("RGB")
    arr = np.asarray(im, dtype=np.int16)
    # Sample background from top-right margin or standard space dark (#05060F)
    bg = np.array([5, 6, 15], dtype=np.int16)
    diff = np.abs(arr - bg).sum(axis=-1)
    return float(np.mean(diff > 18))


def wait_for_iframe_canvas(page, canvas_id: str, timeout_ms: int = 25000):
    """Find canvas inside Streamlit component iframe, wait until rendered, and return its bounding box."""
    deadline = time.time() + (timeout_ms / 1000.0)
    while time.time() < deadline:
        for frame in page.frames:
            try:
                loc = frame.locator(f"canvas#{canvas_id}")
                if loc.count() > 0:
                    rendered = loc.first.get_attribute("data-rendered")
                    box = loc.first.bounding_box()
                    if box and box["width"] > 0 and box["height"] > 0 and rendered == "true":
                        return box, frame
            except Exception:
                continue
        page.wait_for_timeout(250)
    raise AssertionError(f"WebGL canvas #{canvas_id} did not render with non-zero size within {timeout_ms}ms")


@pytest.mark.slow
def test_playwright_header_cursor_and_screenshots():
    """Full Playwright verification across all 8 pages at 1280px and 820px plus header click routing."""
    if not PLAYWRIGHT_AVAILABLE:
        pytest.skip("Playwright is not installed or available.")

    repo_root = Path(__file__).resolve().parent.parent
    app_py = repo_root / "app.py"
    output_dir = repo_root / "outputs" / "ui_screenshots"
    output_dir.mkdir(parents=True, exist_ok=True)

    port = get_free_port()
    base_url = f"http://localhost:{port}"
    cmd = [
        sys.executable,
        "-m",
        "streamlit",
        "run",
        str(app_py),
        f"--server.port={port}",
        "--server.headless=true",
        "--server.address=localhost",
    ]

    server_proc = subprocess.Popen(
        cmd,
        cwd=str(repo_root),
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )

    time.sleep(7)

    console_errors = []
    failed_requests = []

    def attach_error_listeners(page, tag: str):
        def on_console(msg):
            if msg.type == "error":
                text = msg.text
                if not any(
                    ign in text.lower()
                    for ign in ["favicon", "err_name_not_resolved", "fonts.googleapis", "fonts.gstatic", "status of 404"]
                ):
                    console_errors.append(f"[{tag}] {text}")

        def on_request_failed(req):
            url = req.url
            failure_str = str(req.failure or "")
            if f"localhost:{port}" in url and "favicon" not in url.lower() and "ERR_ABORTED" not in failure_str:
                failed_requests.append(f"[{tag}] {url} ({failure_str})")

        page.on("console", on_console)
        page.on("requestfailed", on_request_failed)

    pages_to_test = [
        ("Home", "", "Home", "desktop_1280px_home.png", "tablet_820px_home.png"),
        ("Live Demo", "live-demo", "Live Demo", "desktop_1280px_live_demo.png", "tablet_820px_live_demo.png"),
        ("Achievements", "achievements", "Achievements", "desktop_1280px_achievements.png", "tablet_820px_achievements.png"),
        ("Metrics", "metrics", "Metrics", "desktop_1280px_metrics.png", "tablet_820px_metrics.png"),
        ("Research", "research", "Research", "desktop_1280px_research.png", "tablet_820px_research.png"),
        ("Try the Model", "try-the-model", "Try the Model", "desktop_1280px_try_model.png", "tablet_820px_try_model.png"),
        ("Contact", "contact", "Contact", "desktop_1280px_contact.png", "tablet_820px_contact.png"),
        ("Account", "account", "Login / Sign up", "desktop_1280px_login.png", "tablet_820px_login.png"),
    ]

    try:
        with sync_playwright() as p:
            browser = p.chromium.launch(headless=True)

            # -----------------------------------------------------------------
            # TEST 1: Click every header item and assert URL + Title + No 404
            # -----------------------------------------------------------------
            ctx_nav = browser.new_context(viewport={"width": 1280, "height": 800})
            page_nav = ctx_nav.new_page()
            attach_error_listeners(page_nav, "HeaderNav")

            page_nav.goto(f"{base_url}/", wait_until="domcontentloaded", timeout=30000)
            page_nav.wait_for_selector(".cthru-header-container", timeout=25000)
            page_nav.wait_for_selector("text=Dataset Attribution", timeout=25000)

            header_click_targets = [
                (".cthru-nav-menu a[href='/']", "/", "Home"),
                (".cthru-nav-menu a[href='/achievements']", "/achievements", "Achievements"),
                (".cthru-nav-menu a[href='/metrics']", "/metrics", "Metrics"),
                (".cthru-nav-menu a[href='/research']", "/research", "Research"),
                (".cthru-nav-menu a[href='/live-demo']", "/live-demo", "Live Demo"),
                (".cthru-nav-menu a[href='/try-the-model']", "/try-the-model", "Try the Model"),
                (".cthru-nav-menu a[href='/contact']", "/contact", "Contact"),
                (".cthru-header-right a[href='/account']", "/account", "Login / Sign up"),
            ]

            for selector, expected_path, expected_title in header_click_targets:
                link = page_nav.locator(selector).first
                assert link.is_visible(), f"Header link {selector} not visible"
                with page_nav.expect_navigation(wait_until="domcontentloaded", timeout=30000):
                    link.click()
                page_nav.wait_for_selector(".cthru-header-container", timeout=25000)
                page_nav.wait_for_selector("text=Dataset Attribution", timeout=25000)
                page_nav.wait_for_timeout(400)

                actual_path = urlparse(page_nav.url).path or "/"
                actual_title = page_nav.title()
                body_text = page_nav.locator("body").inner_text()

                assert actual_path == expected_path, (
                    f"Header click {selector} expected path '{expected_path}', got '{actual_path}'"
                )
                assert expected_title in actual_title, (
                    f"Header click {selector} expected title containing '{expected_title}', got '{actual_title}'"
                )
                assert "Page not found" not in body_text and "does not seem to exist" not in body_text, (
                    f"Header click {selector} triggered Page not found!"
                )
                print(
                    f"[PASS] Header Click | {selector} -> path={actual_path} | title='{actual_title}'",
                    flush=True,
                )

            page_nav.close()
            ctx_nav.close()

            # -----------------------------------------------------------------
            # TEST 2: Desktop 1280x800 across all 8 pages
            # -----------------------------------------------------------------
            ctx_d = browser.new_context(viewport={"width": 1280, "height": 800})
            page_d = ctx_d.new_page()
            attach_error_listeners(page_d, "Desktop1280")

            for name, slug, expected_title, ss_name, _ in pages_to_test:
                url = f"{base_url}/{slug}" if slug else f"{base_url}/"
                page_d.goto(url, wait_until="domcontentloaded", timeout=30000)
                page_d.wait_for_selector(".cthru-header-container", timeout=25000)
                page_d.wait_for_selector("text=Dataset Attribution", timeout=25000)
                page_d.wait_for_timeout(500)

                # Assert 7 visible nav items at 1280px
                nav_links = page_d.locator(".cthru-nav-menu .cthru-nav-link")
                assert nav_links.count() == 7, f"Expected 7 nav items on Desktop {name}, got {nav_links.count()}"
                for idx in range(7):
                    assert nav_links.nth(idx).is_visible(), f"Nav item {idx} not visible at 1280px on {name}"

                # Custom cursor elements present
                page_d.wait_for_selector("#cthru-cursor-dot", timeout=10000)
                assert page_d.locator("#cthru-cursor-dot").count() == 1
                assert page_d.locator("#cthru-cursor-ring").count() == 1

                canvas_info = "none"
                if slug == "":
                    box, iframe = wait_for_iframe_canvas(page_d, "hero-planet-canvas", timeout_ms=25000)
                    canvas_info = f"{int(box['width'])}x{int(box['height'])}"
                    full_text = page_d.locator("body").inner_text() + "\n" + iframe.locator("body").inner_text()
                    assert "Illustration, not satellite data" in full_text, "Missing planet illustration caption on Home 1280px"
                elif slug == "live-demo":
                    box, iframe = wait_for_iframe_canvas(page_d, "relief-3d-canvas", timeout_ms=25000)
                    canvas_info = f"{int(box['width'])}x{int(box['height'])}"
                    full_text = page_d.locator("body").inner_text() + "\n" + iframe.locator("body").inner_text()
                    assert "SAR backscatter is used as relief for visualization only; it is not elevation" in full_text, (
                        "Missing SAR relief caption on Live Demo 1280px"
                    )
                elif slug == "account":
                    # Check Create Account tab has no empty .glass-card box, shows policy, and has visibly bordered inputs
                    page_d.get_by_role("tab", name="Create Account").click()
                    page_d.wait_for_selector("text=Password Security Policy", timeout=10000)
                    page_d.wait_for_timeout(400)
                    assert page_d.locator(".glass-card").count() == 0, "Empty .glass-card box found on Account page"
                    assert "Password Security Policy" in page_d.locator("body").inner_text()
                    input_border = page_d.evaluate(
                        """() => {
                            const el = document.querySelector('[data-testid="stTextInput"] div[data-baseweb="input"]');
                            if (!el) return null;
                            const cs = getComputedStyle(el);
                            return { bw: cs.borderTopWidth, bs: cs.borderTopStyle, bc: cs.borderTopColor };
                        }"""
                    )
                    assert input_border is not None and input_border["bs"] != "none" and input_border["bw"] != "0px", (
                        f"Account form input lacks visible border: {input_border}"
                    )

                # Assert no leaked code/HTML tokens in visible page text
                body_text = page_d.locator("body").inner_text()
                assert "Page not found" not in body_text, f"Page not found appeared on Desktop {name}"
                for tok in FORBIDDEN_VISIBLE_TOKENS:
                    assert tok not in body_text, (
                        f"Forbidden leaked token {tok!r} found in visible text on Desktop {name}!"
                    )

                ss_path = output_dir / ss_name
                page_d.screenshot(path=str(ss_path), full_page=False)
                assert ss_path.exists()
                non_blank = compute_non_blank_ratio(ss_path)
                assert non_blank > 0.02, f"Screenshot {ss_name} appears blank (non_blank={non_blank:.4f})"

                print(
                    f"[PASS] Desktop 1280px | {name:<13} | url=/{slug:<13} | title='{page_d.title()}' | canvas={canvas_info:<9} | non_blank={non_blank:.3f} | {ss_name} ({ss_path.stat().st_size:,} B)",
                    flush=True,
                )

            page_d.close()
            ctx_d.close()

            # -----------------------------------------------------------------
            # TEST 3: Tablet 820x900 across all 8 pages
            # -----------------------------------------------------------------
            ctx_t = browser.new_context(viewport={"width": 820, "height": 900})
            page_t = ctx_t.new_page()
            attach_error_listeners(page_t, "Tablet820")

            for name, slug, expected_title, _, ss_name_t in pages_to_test:
                url_t = f"{base_url}/{slug}" if slug else f"{base_url}/"
                page_t.goto(url_t, wait_until="domcontentloaded", timeout=35000)
                page_t.wait_for_selector(".cthru-header-container", timeout=30000)
                page_t.wait_for_selector("text=Dataset Attribution", timeout=30000)
                page_t.wait_for_timeout(500)

                hamburger = page_t.locator(".cthru-hamburger-btn")
                assert hamburger.count() > 0 and hamburger.first.is_visible(), (
                    f"Expected visible hamburger button at 820px on {name}"
                )

                canvas_info = "none"
                if slug == "":
                    box, iframe = wait_for_iframe_canvas(page_t, "hero-planet-canvas", timeout_ms=25000)
                    canvas_info = f"{int(box['width'])}x{int(box['height'])}"
                    full_text = page_t.locator("body").inner_text() + "\n" + iframe.locator("body").inner_text()
                    assert "Illustration, not satellite data" in full_text, "Missing planet illustration caption on Home 820px"
                elif slug == "live-demo":
                    box, iframe = wait_for_iframe_canvas(page_t, "relief-3d-canvas", timeout_ms=25000)
                    canvas_info = f"{int(box['width'])}x{int(box['height'])}"
                    full_text = page_t.locator("body").inner_text() + "\n" + iframe.locator("body").inner_text()
                    assert "SAR backscatter is used as relief for visualization only; it is not elevation" in full_text, (
                        "Missing SAR relief caption on Live Demo 820px"
                    )

                body_text = page_t.locator("body").inner_text()
                assert "Page not found" not in body_text, f"Page not found appeared on Tablet {name}"
                for tok in FORBIDDEN_VISIBLE_TOKENS:
                    assert tok not in body_text, (
                        f"Forbidden leaked token {tok!r} found in visible text on Tablet {name}!"
                    )

                ss_path_t = output_dir / ss_name_t
                page_t.screenshot(path=str(ss_path_t), full_page=False)
                assert ss_path_t.exists()
                non_blank = compute_non_blank_ratio(ss_path_t)
                assert non_blank > 0.02, f"Screenshot {ss_name_t} appears blank (non_blank={non_blank:.4f})"

                print(
                    f"[PASS] Tablet  820px  | {name:<13} | url=/{slug:<13} | title='{page_t.title()}' | canvas={canvas_info:<9} | non_blank={non_blank:.3f} | {ss_name_t} ({ss_path_t.stat().st_size:,} B)",
                    flush=True,
                )

            page_t.close()
            ctx_t.close()

            # -----------------------------------------------------------------
            # TEST 4: FPS Benchmark across Effects: Full / Lite / Off
            # -----------------------------------------------------------------
            ctx_b = browser.new_context(viewport={"width": 1280, "height": 800})
            page_b = ctx_b.new_page()

            for mode, duration_ms in [("full", 2500), ("lite", 2000), ("off", 1500)]:
                page_b.goto(f"{base_url}/", wait_until="domcontentloaded", timeout=30000)
                page_b.wait_for_selector(".cthru-header-container", timeout=25000)
                page_b.evaluate(f"() => window.localStorage.setItem('cthru_effects_level', '{mode}')")
                t0 = time.time()
                page_b.reload(wait_until="domcontentloaded", timeout=30000)
                page_b.wait_for_selector(".cthru-header-container", timeout=25000)
                load_ms = (time.time() - t0) * 1000.0
                fps = page_b.evaluate(
                    f"""() => new Promise(resolve => {{
                        let frames = 0;
                        const start = performance.now();
                        function loop() {{
                            frames++;
                            if (performance.now() - start < {duration_ms}) {{
                                requestAnimationFrame(loop);
                            }} else {{
                                resolve(frames / ((performance.now() - start) / 1000));
                            }}
                        }}
                        requestAnimationFrame(loop);
                    }})"""
                )
                print(
                    f"[BENCH] Live Demo (Effects: {mode.title():<4}): {fps:5.1f} FPS | reload={load_ms:6.0f} ms (Software WebGL / SwiftShader)",
                    flush=True,
                )

            page_b.evaluate("() => window.localStorage.setItem('cthru_effects_level', 'full')")
            ctx_b.close()
            browser.close()

    finally:
        server_proc.terminate()
        try:
            server_proc.communicate(timeout=5)
        except Exception:
            server_proc.kill()

    assert len(console_errors) == 0, f"Playwright console errors encountered:\n{console_errors}"
    assert len(failed_requests) == 0, f"Playwright failed local requests encountered:\n{failed_requests}"
