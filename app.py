"""Main application router for C-THRU Multipage Platform.

Streamlit multipage using st.navigation & st.Page with canonical top navigation bar.
"""

import streamlit as st
import streamlit.components.v1 as components

from cthru.app_theme import SPACE_THEME_CSS, render_custom_header
from cthru.paths import resolve_path
from cthru.site_pages.account import show_account
from cthru.site_pages.achievements import show_achievements
from cthru.site_pages.contact import show_contact
from cthru.site_pages.demo import show_demo
from cthru.site_pages.home import show_home
from cthru.site_pages.metrics import show_metrics
from cthru.site_pages.privacy import show_privacy
from cthru.site_pages.research import show_research
from cthru.site_pages.try_model import show_try_model

# Omit hardcoded page_title here so each st.Page's own title is reflected in document.title
st.set_page_config(layout="wide")

# Read versioned CSS and JS bundles
css_content = resolve_path("src/cthru/web/app_style.css").read_text(encoding="utf-8")
js_content = resolve_path("src/cthru/web/app_bundle.js").read_text(encoding="utf-8")

# Injected CSS via st.markdown
st.markdown(f"<style>{css_content}</style>", unsafe_allow_html=True)
st.markdown(SPACE_THEME_CSS, unsafe_allow_html=True)

# Injected JS bundle via components.html with access to parent window
components.html(
    f"<script>{js_content}</script>",
    height=0,
    width=0,
)

# State initialization
if "authenticated_user" not in st.session_state:
    st.session_state["authenticated_user"] = None

user = st.session_state.get("authenticated_user")
account_title = "Account" if user else "Login / Sign up"

# Define pages for st.navigation using exact slugs matching NAV_ITEMS in app_theme.py.
# Home is default=True so Streamlit mounts it at "/" (url_path == "").
p_home = st.Page(show_home, title="Home", icon="🏠", default=True)
p_demo = st.Page(show_demo, title="Live Demo", icon="🛰️", url_path="live-demo")
p_achieve = st.Page(show_achievements, title="Achievements", icon="🏆", url_path="achievements")
p_metrics = st.Page(show_metrics, title="Metrics", icon="📐", url_path="metrics")
p_research = st.Page(show_research, title="Research", icon="📚", url_path="research")
p_try = st.Page(show_try_model, title="Try the Model", icon="⚡", url_path="try-the-model")
p_contact = st.Page(show_contact, title="Contact", icon="✉️", url_path="contact")
p_privacy = st.Page(show_privacy, title="Privacy & Terms", icon="🛡️", url_path="privacy")
p_account = st.Page(show_account, title=account_title, icon="👤", url_path="account")

pages_dict = {
    "Navigation": [p_home, p_achieve, p_metrics, p_research, p_demo, p_try, p_contact, p_privacy, p_account]
}

nav = st.navigation(pages_dict, position="hidden")

# Render custom sticky glass header matching the active page's exact url_path
active_path = getattr(nav, "url_path", "")
st.markdown(render_custom_header(active_path, user=user), unsafe_allow_html=True)

nav.run()
