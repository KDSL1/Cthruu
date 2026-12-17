"""Contact Page for C-THRU.

Features:
- Single source of truth from site_config.toml
- Contact form persisted to local SQLite database (data/messages.db)
- Never hard-codes emails or social links
"""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
import sqlite3
from typing import Optional

import streamlit as st

from cthru.app_theme import load_site_config, render_breadcrumb, render_footer
from cthru.paths import resolve_path


def save_contact_message(
    name: str,
    email: str,
    subject: str,
    message: str,
    db_path: Optional[Path | str] = None,
) -> int:
    """Persist a contact inquiry into the local SQLite messages database and return its row id."""
    target_db = Path(db_path) if db_path is not None else resolve_path("data/messages.db")
    target_db.parent.mkdir(parents=True, exist_ok=True)
    created_at = datetime.now(timezone.utc).isoformat()
    conn = sqlite3.connect(str(target_db))
    try:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS messages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT,
                email TEXT,
                subject TEXT,
                message TEXT,
                created_at TEXT
            )
            """
        )
        cur = conn.execute(
            "INSERT INTO messages (name, email, subject, message, created_at) VALUES (?, ?, ?, ?, ?)",
            (name.strip(), email.strip(), subject.strip(), message.strip(), created_at),
        )
        conn.commit()
        return int(cur.lastrowid)
    finally:
        conn.close()


def show_contact():
    st.markdown(render_breadcrumb("Contact"), unsafe_allow_html=True)
    conf = load_site_config()
    proj = conf.get("project", {})
    social = conf.get("social_links", {})

    st.markdown("## 🛰️ Mission Contact & Communications")
    st.caption("Get in touch regarding research collaborations, model weights, or benchmark reproducibility.")

    with st.container(border=True):
        c1, c2 = st.columns([2, 1])

        with c1:
            st.markdown("### Send an Inquiry")
            name = st.text_input("Name or Institution", value="", placeholder="Your name or organization")
            sender_email = st.text_input("Contact Email", value="", placeholder="you@institution.org")
            subject = st.selectbox("Subject Area", ["Academic License", "Dataset & Benchmark", "Bug Report / Evaluation", "Other Inquiry"])
            message = st.text_area("Message Transmission", value="", placeholder="Enter your message...", height=120)

            if st.button("📡 Transmit Message", type="primary"):
                if not sender_email.strip() or not message.strip():
                    st.error("Please provide both a contact email and a message.")
                else:
                    try:
                        msg_id = save_contact_message(name, sender_email, subject, message)
                        st.success(f"✅ Message saved locally to `data/messages.db` (reference #{msg_id}).")
                    except Exception as exc:
                        st.error(f"Could not save message: {exc}")

        with c2:
            st.markdown("### Official Endpoints")
            email = proj.get("contact_email", "")
            if email:
                st.markdown(f"**Email:** [{email}](mailto:{email})")

            st.markdown("**Public Channels:**")
            for platform, url in social.items():
                if url and str(url).strip():
                    st.markdown(f"- **{platform.title()}:** [{url}]({url})")

    st.markdown(render_footer(), unsafe_allow_html=True)


if __name__ == "__main__":
    show_contact()
