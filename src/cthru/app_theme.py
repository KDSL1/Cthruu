"""Space-themed UI styles and HTML components for C-THRU Streamlit app.

Theme features:
- Dark "deep space" palette with nebula accents (#7C5CFF, #22D3EE, #E879F9).
- Space Grotesk / Orbitron headers, Inter body, JetBrains Mono readouts with offline fallbacks.
- Pure CSS animated starfield and nebula glow (disables under prefers-reduced-motion).
- Glassmorphism panels (backdrop blur, gradient borders, glowing highlights).
- Mission Stepper tracking real workflow state.
- Instrument readouts for validation metrics with baseline comparison logic.
- Shared footer and site configuration loading.
"""

from pathlib import Path
import tomllib
from typing import Any, Dict, List, Optional
from cthru.paths import resolve_path


def load_site_config(config_path: Path | str = "site_config.toml") -> Dict[str, Any]:
    """Load editable text and configuration from site_config.toml."""
    p = resolve_path(config_path)
    if not p.exists():
        return {
            "project": {
                "name": "C-THRU",
                "tagline": "See through the clouds",
                "contact_email": "contact@c-thru.space",
                "ai_assistance_disclosure": "",
                "expected_papers": 15,
            },
            "social_links": {
                "github": "https://github.com/KDSL1",
            },
            "plans": {
                "demo_free_name": "Community Tier",
                "demo_free_price": "$0 / month",
                "pro_name": "Research Tier",
                "pro_price": "Contact for Academic License",
                "enterprise_name": "Enterprise Space Tier",
                "enterprise_price": "Custom Deployment",
            },
        }

    with open(p, "rb") as f:
        return tomllib.load(f)


def clean_html(html_str: str) -> str:
    """De-indent HTML and strip blank lines so CommonMark never turns HTML into a code block."""
    return "\n".join(line.strip() for line in html_str.splitlines() if line.strip())


NAV_ITEMS = [
    {"title": "Home", "slug": "", "href": "/"},
    {"title": "Achievements", "slug": "achievements", "href": "/achievements"},
    {"title": "Metrics", "slug": "metrics", "href": "/metrics"},
    {"title": "Research", "slug": "research", "href": "/research"},
    {"title": "Live Demo", "slug": "live-demo", "href": "/live-demo"},
    {"title": "Try the Model", "slug": "try-the-model", "href": "/try-the-model"},
    {"title": "Contact", "slug": "contact", "href": "/contact"},
]


def render_footer() -> str:
    """Render universal footer with dataset attribution, sensor clarity, and AI disclosure."""
    conf = load_site_config()
    disclosure = conf.get("project", {}).get("ai_assistance_disclosure", "").strip()
    disclosure_html = f"<div style='margin-top: 6px; color: #7C5CFF;'>🤖 {disclosure}</div>" if disclosure else ""

    social = conf.get("social_links", {})
    links_html_parts = []
    for platform, url in social.items():
        if url and str(url).strip():
            links_html_parts.append(f"<a href='{url}' target='_blank' style='color: #22D3EE; text-decoration: none; margin: 0 8px;'>{platform.title()}</a>")
    links_bar = f"<div style='margin-bottom: 8px;'>{'•'.join(links_html_parts)}</div>" if links_html_parts else ""

    motion_toggle_html = (
        '<div style="margin-top: 12px;">'
        '<button id="cthru-effects-toggle-btn" '
        'onclick="if(window.__cthruCycleEffects){window.__cthruCycleEffects();}else if(window.parent.__cthruCycleEffects){window.parent.__cthruCycleEffects();}" '
        'style="background: rgba(124, 92, 255, 0.15); border: 1px solid rgba(124, 92, 255, 0.4); color: #E8ECF8; border-radius: 6px; padding: 4px 14px; font-size: 0.78rem; cursor: pointer;">'
        'Effects: Full'
        '</button>'
        '</div>'
    )

    return clean_html(f"""
<div style="margin-top: 48px; padding: 24px; border-top: 1px solid rgba(124, 92, 255, 0.25); text-align: center; font-size: 0.82rem; color: #9AA4C7; line-height: 1.6;">
{links_bar}
<div><strong>Dataset Attribution:</strong> SEN12MS-CR dataset (P. Ebel, A. Meraner, M. Schmitt, X. X. Zhu, <em>IEEE Transactions on Geoscience and Remote Sensing</em>, 2020, DOI: <a href="https://doi.org/10.1109/TGRS.2020.3024744" target="_blank" style="color: #22D3EE; text-decoration: none;">10.1109/TGRS.2020.3024744</a>, licensed under CC-BY 4.0; contains Copernicus Sentinel data 2017).</div>
<div style="margin-top: 4px;"><strong>Sensor &amp; Scope Clarification:</strong> Academic project, not for sale. Evaluated strictly on <strong>10 m Sentinel-2 false-colour bands (Green/Red/NIR)</strong> + Sentinel-1 SAR from <strong>winter scenes only</strong> (<code>ROIs2017_winter</code>); not ISRO LISS-IV.</div>
<div style="margin-top: 4px;"><strong>Geospatial Notice:</strong> Foreign (non-Indian) operators may face resolution/accuracy limits under India's 2021 DST geospatial guidelines; confirm applicability before any public deployment.</div>
{disclosure_html}
{motion_toggle_html}
</div>
""")


SPACE_THEME_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&family=JetBrains+Mono:wght@400;500;700&family=Space+Grotesk:wght@500;700&display=swap');

:root {
    --bg-space: #05060F;
    --bg-card: rgba(11, 16, 38, 0.72);
    --border-card: rgba(124, 92, 255, 0.28);
    --accent-violet: #7C5CFF;
    --accent-cyan: #22D3EE;
    --accent-magenta: #E879F9;
    --text-starwhite: #E8ECF8;
    --text-muted: #9AA4C7;
    --status-green: #34D399;
    --status-amber: #FBBF24;
    --status-red: #F87171;
}

/* Deep space background + pure CSS stars parallax */
.stApp {
    background-color: var(--bg-space);
    background-image:
        radial-gradient(1px 1px at 20px 30px, #ffffff, rgba(0,0,0,0)),
        radial-gradient(1.5px 1.5px at 150px 180px, #22D3EE, rgba(0,0,0,0)),
        radial-gradient(1px 1px at 320px 80px, #ffffff, rgba(0,0,0,0)),
        radial-gradient(2px 2px at 450px 240px, #E879F9, rgba(0,0,0,0)),
        radial-gradient(1px 1px at 600px 360px, #ffffff, rgba(0,0,0,0)),
        radial-gradient(1.5px 1.5px at 780px 120px, #7C5CFF, rgba(0,0,0,0)),
        radial-gradient(circle at 15% 25%, rgba(124, 92, 255, 0.12) 0%, transparent 45%),
        radial-gradient(circle at 85% 75%, rgba(34, 211, 238, 0.08) 0%, transparent 45%),
        linear-gradient(180deg, #05060F 0%, #0B1026 100%);
    background-size: 850px 850px, 900px 900px, 750px 750px, 800px 800px, 700px 700px, 950px 950px, 100% 100%, 100% 100%, 100% 100%;
    animation: starParallax 90s linear infinite;
    color: var(--text-starwhite);
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;
}

@keyframes starParallax {
    0% {
        background-position: 0 0, 0 0, 0 0, 0 0, 0 0, 0 0, center, center, center;
    }
    100% {
        background-position: 850px 850px, 900px 1800px, 750px 750px, 800px 1600px, 700px 1400px, 950px 950px, center, center, center;
    }
}

@media (prefers-reduced-motion: reduce) {
    .stApp {
        animation: none !important;
    }
    .orbit-ring, .scanner-line {
        animation: none !important;
    }
}

/* Headings and Typography */
h1, h2, h3, h4, .space-header {
    font-family: 'Space Grotesk', 'Orbitron', 'Trebuchet MS', sans-serif !important;
    letter-spacing: -0.02em;
    color: var(--text-starwhite);
}

.mono-num {
    font-family: 'JetBrains Mono', Consolas, 'Courier New', monospace;
}

/* Glassmorphism Card Container */
.glass-card {
    background: var(--bg-card);
    backdrop-filter: blur(14px);
    -webkit-backdrop-filter: blur(14px);
    border: 1px solid var(--border-card);
    border-radius: 12px;
    padding: 20px;
    margin-bottom: 24px;
    box-shadow: 0 8px 32px 0 rgba(0, 0, 0, 0.45);
    transition: transform 0.2s ease, border-color 0.2s ease;
}

.glass-card:hover {
    border-color: rgba(34, 211, 238, 0.4);
}

/* Hero Header Component */
.hero-box {
    display: flex;
    align-items: center;
    justify-content: space-between;
    background: linear-gradient(135deg, rgba(20, 26, 60, 0.75) 0%, rgba(9, 12, 32, 0.85) 100%);
    border: 1px solid rgba(124, 92, 255, 0.4);
    border-radius: 16px;
    padding: 24px 32px;
    margin-bottom: 24px;
    box-shadow: 0 12px 40px rgba(124, 92, 255, 0.15);
    position: relative;
    overflow: hidden;
}

.hero-box::before {
    content: '';
    position: absolute;
    top: -50%;
    left: -20%;
    width: 140%;
    height: 200%;
    background: radial-gradient(circle, rgba(124, 92, 255, 0.1) 0%, transparent 60%);
    pointer-events: none;
}

.hero-title {
    font-size: 2.4rem;
    font-weight: 700;
    margin: 0;
    background: linear-gradient(90deg, #FFFFFF 0%, #22D3EE 50%, #E879F9 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    display: flex;
    align-items: center;
    gap: 12px;
}

.hero-tagline {
    font-size: 1.05rem;
    color: var(--text-muted);
    margin-top: 6px;
    font-weight: 400;
}

/* Orbit Graphic Animation */
.planet-container {
    position: relative;
    width: 64px;
    height: 64px;
    display: flex;
    align-items: center;
    justify-content: center;
}

.planet-sphere {
    width: 32px;
    height: 32px;
    border-radius: 50%;
    background: radial-gradient(circle at 30% 30%, #22D3EE 0%, #7C5CFF 70%, #05060F 100%);
    box-shadow: 0 0 16px rgba(34, 211, 238, 0.6);
}

.orbit-ring {
    position: absolute;
    width: 60px;
    height: 24px;
    border: 2px solid rgba(232, 121, 249, 0.7);
    border-radius: 50%;
    transform: rotate(-25deg);
    animation: orbitSpin 10s linear infinite;
}

@keyframes orbitSpin {
    0% { transform: rotate(-25deg) rotateZ(0deg); }
    100% { transform: rotate(-25deg) rotateZ(360deg); }
}

/* Mission Stepper */
.stepper-container {
    display: flex;
    justify-content: space-between;
    gap: 12px;
    margin-bottom: 24px;
    width: 100%;
}

.step-item {
    flex: 1;
    display: flex;
    align-items: center;
    gap: 10px;
    padding: 12px 16px;
    border-radius: 10px;
    background: rgba(11, 16, 38, 0.6);
    border: 1px solid rgba(255, 255, 255, 0.08);
    transition: all 0.25s ease;
}

.step-item.active {
    background: rgba(124, 92, 255, 0.16);
    border-color: var(--accent-violet);
    box-shadow: 0 0 16px rgba(124, 92, 255, 0.3);
}

.step-item.done {
    background: rgba(34, 211, 238, 0.08);
    border-color: rgba(34, 211, 238, 0.4);
}

.step-num {
    display: flex;
    align-items: center;
    justify-content: center;
    width: 26px;
    height: 26px;
    border-radius: 50%;
    font-size: 0.85rem;
    font-weight: 700;
    font-family: 'JetBrains Mono', monospace;
    background: rgba(255, 255, 255, 0.1);
    color: var(--text-muted);
}

.step-item.active .step-num {
    background: var(--accent-violet);
    color: #FFFFFF;
}

.step-item.done .step-num {
    background: var(--accent-cyan);
    color: #05060F;
}

.step-label {
    font-size: 0.88rem;
    font-weight: 500;
    color: var(--text-muted);
}

.step-item.active .step-label {
    color: var(--text-starwhite);
    font-weight: 600;
}

.step-item.done .step-label {
    color: var(--accent-cyan);
}

/* Sidebar Control Panel Pill */
.status-pill {
    display: inline-block;
    padding: 5px 12px;
    border-radius: 20px;
    font-size: 0.78rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    margin-bottom: 8px;
}

.pill-green {
    background: rgba(52, 211, 153, 0.15);
    color: #34D399;
    border: 1px solid rgba(52, 211, 153, 0.4);
}

.pill-amber {
    background: rgba(251, 191, 36, 0.15);
    color: #FBBF24;
    border: 1px solid rgba(251, 191, 36, 0.4);
}

.pill-red {
    background: rgba(248, 113, 113, 0.2);
    color: #F87171;
    border: 1px solid rgba(248, 113, 113, 0.6);
    box-shadow: 0 0 10px rgba(248, 113, 113, 0.3);
}

/* Instrument Readouts & Metric Cards */
.instrument-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(260px, 1fr));
    gap: 16px;
    margin: 16px 0;
}

.instrument-card {
    background: rgba(11, 16, 38, 0.85);
    border: 1px solid rgba(124, 92, 255, 0.2);
    border-radius: 10px;
    padding: 16px;
    display: flex;
    flex-direction: column;
    gap: 8px;
}

.instrument-card:hover {
    border-color: rgba(34, 211, 238, 0.4);
}

.metric-header {
    display: flex;
    justify-content: space-between;
    align-items: baseline;
    border-bottom: 1px solid rgba(255, 255, 255, 0.06);
    padding-bottom: 6px;
}

.metric-name {
    font-size: 0.85rem;
    font-weight: 600;
    color: var(--text-starwhite);
    text-transform: uppercase;
    letter-spacing: 0.03em;
}

.metric-unit {
    font-size: 0.75rem;
    color: var(--text-muted);
}

.metric-body {
    display: flex;
    justify-content: space-between;
    align-items: flex-end;
    margin-top: 4px;
}

.model-val {
    font-family: 'JetBrains Mono', monospace;
    font-size: 1.4rem;
    font-weight: 700;
}

.model-val.beats {
    color: var(--status-green);
    text-shadow: 0 0 12px rgba(52, 211, 153, 0.35);
}

.model-val.trails {
    color: var(--status-amber);
}

.baseline-stack {
    text-align: right;
    font-size: 0.74rem;
    color: var(--text-muted);
    font-family: 'JetBrains Mono', monospace;
    line-height: 1.35;
}

/* Data Integrity Honesty Card */
.integrity-card {
    background: linear-gradient(135deg, rgba(20, 24, 45, 0.8) 0%, rgba(13, 17, 36, 0.9) 100%);
    border-left: 4px solid var(--accent-violet);
    border-top: 1px solid rgba(124, 92, 255, 0.2);
    border-right: 1px solid rgba(124, 92, 255, 0.2);
    border-bottom: 1px solid rgba(124, 92, 255, 0.2);
    border-radius: 8px;
    padding: 16px 20px;
    margin: 16px 0 24px 0;
}

.integrity-title {
    font-size: 0.95rem;
    font-weight: 700;
    color: #FFFFFF;
    display: flex;
    align-items: center;
    gap: 8px;
    margin-bottom: 8px;
}

.integrity-body {
    font-size: 0.85rem;
    color: var(--text-muted);
    line-height: 1.5;
}

/* Empty State Box */
.empty-state {
    text-align: center;
    padding: 48px 24px;
    background: rgba(11, 16, 38, 0.5);
    border: 1px dashed rgba(124, 92, 255, 0.3);
    border-radius: 12px;
    margin: 16px 0;
}

.radar-art {
    width: 60px;
    height: 60px;
    margin: 0 auto 16px auto;
    border-radius: 50%;
    border: 2px solid rgba(34, 211, 238, 0.4);
    position: relative;
    display: flex;
    align-items: center;
    justify-content: center;
    background: radial-gradient(circle, rgba(34, 211, 238, 0.1) 0%, transparent 70%);
}

.radar-art::after {
    content: '';
    position: absolute;
    width: 8px;
    height: 8px;
    background: var(--accent-cyan);
    border-radius: 50%;
    box-shadow: 0 0 10px var(--accent-cyan);
}

.scanner-box {
    position: relative;
    overflow: hidden;
    border-radius: 8px;
}

.scanner-box:hover::after {
    content: '';
    position: absolute;
    top: -100%;
    left: 0;
    width: 100%;
    height: 100%;
    background: linear-gradient(180deg, transparent 0%, rgba(34, 211, 238, 0.25) 50%, transparent 100%);
    animation: scannerSweep 2s infinite linear;
    pointer-events: none;
}

@keyframes scannerSweep {
    0% { top: -100%; }
    100% { top: 100%; }
}

/* Accessibility: Keyboard focus outlines */
button:focus-visible, input:focus-visible, select:focus-visible, [tabindex]:focus-visible {
    outline: 2px solid var(--accent-cyan) !important;
    outline-offset: 2px !important;
}
</style>
"""


def render_hero_header() -> str:
    """Render hero header with logo, title, tagline, and animated orbit."""
    conf = load_site_config()
    name = conf.get("project", {}).get("name", "C-THRU")
    tagline = conf.get("project", {}).get("tagline", "See through the clouds")
    return clean_html(f"""
<div class="hero-box">
<div>
<h1 class="hero-title">🛰️ {name}</h1>
<div class="hero-tagline">{tagline} — Multimodal Synthetic Aperture Radar & Optical Fusion</div>
</div>
<div class="planet-container">
<div class="planet-sphere"></div>
<div class="orbit-ring"></div>
</div>
</div>
""")


def render_mission_stepper(current_step: int) -> str:
    """Render mission stepper reflecting real app workflow state."""
    steps = [
        (1, "1. Load Data"),
        (2, "2. Inspect"),
        (3, "3. Reconstruct"),
        (4, "4. Verify & Export"),
    ]

    html_parts = ['<div class="stepper-container">']
    for step_num, label in steps:
        if step_num < current_step:
            state_cls = "done"
            num_display = "✓"
        elif step_num == current_step:
            state_cls = "active"
            num_display = str(step_num)
        else:
            state_cls = "pending"
            num_display = str(step_num)

        html_parts.append(
            f'<div class="step-item {state_cls}">'
            f'<div class="step-num">{num_display}</div>'
            f'<div class="step-label">{label}</div>'
            f'</div>'
        )
    html_parts.append('</div>')
    return clean_html("".join(html_parts))


def render_data_integrity_card(
    ckpt_name: str,
    epochs: int,
    cirrus_thresh: float,
    is_smoke: bool,
) -> str:
    """Render prominent data integrity and honesty card."""
    smoke_note = (
        "<div style='color: #F87171; font-weight: 600; margin-top: 6px;'>"
        "🚨 Smoke test checkpoint active: model weights are from a verification run (< 10 epochs). Output is not meaningful."
        "</div>"
        if is_smoke else ""
    )

    return clean_html(f"""
<div class="integrity-card">
<div class="integrity-title">
<span>🛡️ Data Integrity & Operational Honesty</span>
</div>
<div class="integrity-body">
<div>• <strong>Composite Guarantee:</strong> Pixels inside the detected cloud mask are model-estimated from SAR+optical fusion (not optical observations); clear pixels outside the mask are copied <em>byte-identical</em> unchanged from the calibrated optical input.</div>
<div>• <strong>Sensor &amp; Scope:</strong> Sentinel-2 10 m false-colour bands (Green/Red/NIR) + Sentinel-1 SAR on SEN12MS-CR <strong>winter scenes only</strong> (<code>ROIs2017_winter</code>). Not ISRO LISS-IV.</div>
<div>• <strong>Model Provenance:</strong> Checkpoint <code>{ckpt_name}</code> (trained for {epochs} epoch{'s' if epochs != 1 else ''}, cirrus threshold = {cirrus_thresh:.4f}).</div>
{smoke_note}
</div>
</div>
""")


def evaluate_metric_beating(metric_key: str, model_val: float, baseline_val: float) -> bool:
    """Compute whether model value beats the baseline value."""
    if "psnr" in metric_key.lower() or "ssim" in metric_key.lower():
        return model_val > baseline_val
    elif "sam" in metric_key.lower() or "mse" in metric_key.lower():
        return model_val < baseline_val
    return False


def render_instrument_card(
    metric_name: str,
    unit: str,
    model_val: float,
    baseline_cloudy_val: float,
    baseline_mean_val: float,
    higher_is_better: bool = True,
) -> str:
    """Render a single instrument readout card with computed beating color."""
    beats_cloudy = (model_val > baseline_cloudy_val) if higher_is_better else (model_val < baseline_cloudy_val)
    beats_mean = (model_val > baseline_mean_val) if higher_is_better else (model_val < baseline_mean_val)
    beats_all = beats_cloudy and beats_mean

    status_cls = "beats" if beats_all else "trails"
    status_icon = "🟢" if beats_all else "🟡"

    if "MSE" in metric_name:
        fmt = ".5f"
    elif "SSIM" in metric_name or "SAM" in metric_name:
        fmt = ".4f"
    else:
        fmt = ".2f"

    return clean_html(f"""
<div class="instrument-card">
<div class="metric-header">
<span class="metric-name">{status_icon} {metric_name}</span>
<span class="metric-unit">{unit}</span>
</div>
<div class="metric-body">
<div class="model-val {status_cls}">{model_val:{fmt}}</div>
<div class="baseline-stack">
<div>Cloudy: {baseline_cloudy_val:{fmt}}</div>
<div>Mean: {baseline_mean_val:{fmt}}</div>
</div>
</div>
</div>
""")


def render_empty_state() -> str:
    """Render subtle CSS empty state when no input data is loaded."""
    return clean_html("""
<div class="empty-state">
<div class="radar-art"></div>
<div style="font-size: 1.1rem; font-weight: 600; color: #E8ECF8; margin-bottom: 6px;">No Input Imagery Staged</div>
<div style="font-size: 0.88rem; color: #9AA4C7; max-width: 480px; margin: 0 auto;">
Stage real satellite captures to begin: click <strong>"🎲 Load a real example"</strong> above to pick a calibrated train/val triplet, or upload real Sentinel-2 and Sentinel-1 GeoTIFFs below.
</div>
</div>
""")


def render_custom_header(active_page_path: str, user: Optional[Dict[str, Any]] = None) -> str:
    """Render custom sticky glass header with 7 primary navigation links, logo, and auth status."""
    norm_active = (active_page_path or "").strip().strip("/")

    links_html = []
    for item in NAV_ITEMS:
        is_active = (norm_active == item["slug"])
        active_cls = " active" if is_active else ""
        links_html.append(
            f'<li class="cthru-nav-item"><a href="{item["href"]}" target="_self" class="cthru-nav-link{active_cls}">{item["title"]}</a></li>'
        )

    nav_list_html = "".join(links_html)

    # Auth chip on the right
    if user:
        plan_name = user.get("plan", "Free")
        display_name = user.get("display_name", user.get("email", "User"))
        auth_html = (
            f'<div class="cthru-account-chip">'
            f'<span>👤 {display_name}</span>'
            f'<span class="cthru-plan-pill">{plan_name}</span>'
            f'</div>'
            f'<a href="/account" target="_self" class="cthru-btn cthru-btn-outline" style="font-size: 0.78rem; padding: 0.35rem 0.7rem;">Account</a>'
        )
    else:
        auth_html = (
            '<a href="/account" target="_self" class="cthru-btn cthru-btn-outline">Log in</a>'
            '<a href="/account" target="_self" class="cthru-btn cthru-btn-primary">Sign up</a>'
        )

    # Mobile drawer items
    mobile_items = [
        f'<a href="{item["href"]}" target="_self" class="cthru-nav-link">{item["title"]}</a>'
        for item in NAV_ITEMS
    ]
    if user:
        mobile_items.append('<a href="/account" target="_self" class="cthru-nav-link">👤 Account & Logout</a>')
    else:
        mobile_items.append('<a href="/account" target="_self" class="cthru-nav-link">🔐 Login / Sign up</a>')
    mobile_drawer_html = "".join(mobile_items)

    return clean_html(
        f'<div class="cthru-header-container">'
        f'<div class="cthru-header-left">'
        f'<a href="/" target="_self" class="cthru-logo-link" aria-label="C-THRU Home">'
        f'<svg width="28" height="28" viewBox="0 0 32 32" fill="none" xmlns="http://www.w3.org/2000/svg">'
        f'<circle cx="16" cy="16" r="14" stroke="#7C5CFF" stroke-width="1.5" stroke-dasharray="2 3"/>'
        f'<circle cx="16" cy="16" r="8" fill="url(#grad1)"/>'
        f'<ellipse cx="16" cy="16" rx="14" ry="5" stroke="#22D3EE" stroke-width="1.2" transform="rotate(-25 16 16)"/>'
        f'<defs><linearGradient id="grad1" x1="8" y1="8" x2="24" y2="24" gradientUnits="userSpaceOnUse"><stop stop-color="#7C5CFF"/><stop offset="1" stop-color="#22D3EE"/></linearGradient></defs>'
        f'</svg><span>C-THRU</span></a>'
        f'<ul class="cthru-nav-menu">{nav_list_html}<div id="cthru-sliding-indicator"></div></ul>'
        f'</div>'
        f'<div class="cthru-header-right">{auth_html}'
        f'<button class="cthru-hamburger-btn" onclick="document.querySelector(\'.cthru-mobile-drawer\')?.classList.toggle(\'open\');" aria-label="Toggle navigation drawer">'
        f'<svg width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">'
        f'<line x1="3" y1="12" x2="21" y2="12"></line>'
        f'<line x1="3" y1="6" x2="21" y2="6"></line>'
        f'<line x1="3" y1="18" x2="21" y2="18"></line>'
        f'</svg></button></div></div>'
        f'<div class="cthru-mobile-drawer">{mobile_drawer_html}</div>'
    )


def render_breadcrumb(page_name: str) -> str:
    """Render inner page breadcrumb under sticky header."""
    if page_name.lower() in ("home", ""):
        return ""
    return clean_html(f"""
<div class="cthru-breadcrumb-bar">
<a href="/" target="_self">Mission Control</a>
<span>/</span>
<span style="color: #E8ECF8;">{page_name}</span>
</div>
""")

