"""Privacy Policy and Terms of Service page for C-THRU.

Features:
- Ephemeral user data policy (per-user temporary storage deleted at logout or account deletion)
- Dataset licensing (CC-BY 4.0 SEN12MS-CR; Copernicus Sentinel 2017)
- Service terms and billing demo disclosure
"""

import streamlit as st

from cthru.app_theme import render_breadcrumb, render_footer


def show_privacy():
    st.markdown(render_breadcrumb("Privacy & Terms"), unsafe_allow_html=True)
    st.markdown("## 🛡️ Privacy Policy & Terms of Service")
    st.caption("Data governance, operational telemetry boundaries, and dataset licensing terms.")

    with st.container(border=True):
        st.markdown("### 1. Data Privacy & Storage Isolation")
        st.markdown(
            "- **Ephemeral Storage Architecture**: Uploaded GeoTIFF imagery and model reconstruction artifacts are stored "
            "exclusively in isolated per-user temporary folders (`data/user_data/user_<id>`).\n"
            "- **Automatic Session Purging**: All uploaded rasters, processed surface tiles, and preview PNGs are automatically "
            "and permanently purged upon user logout, account deletion, or explicit session reset.\n"
            "- **No Reversible Credentials**: User passwords are never stored in plaintext or reversible formats; all credentials "
            "are hashed with salted **bcrypt** algorithms in an isolated SQLite database (`data/users.db`)."
        )

    with st.container(border=True):
        st.markdown("### 2. Dataset Attribution & Intellectual Property")
        st.markdown(
            "- **SEN12MS-CR Dataset**: The benchmark data utilized in this application originates from the **SEN12MS-CR** corpus "
            "(P. Ebel, A. Meraner, M. Schmitt, X. X. Zhu, *IEEE Transactions on Geoscience and Remote Sensing*, 2020, "
            "DOI: [10.1109/TGRS.2020.3024744](https://doi.org/10.1109/TGRS.2020.3024744)).\n"
            "- **License**: Distributed under the **Creative Commons Attribution 4.0 International (CC-BY 4.0)** license.\n"
            "- **Copernicus Sentinel**: Contains modified Copernicus Sentinel-1 and Sentinel-2 data (2017).\n"
            "- **Sensor Clarification**: Ground sampling distance is 10 m Sentinel-2, not sub-5 m ISRO LISS-IV."
        )

    with st.container(border=True):
        st.markdown("### 3. Academic Scope & Terms of Use")
        st.markdown(
            "- **Academic Project, Not For Sale**: C-THRU is a final-year B.Tech academic research project. "
            "No commercial pricing, billing, or payment collection exists.\n"
            "- **Permitted Use & Provenance**: Model predictions inside cloud masks represent deep learning estimates, "
            "not physical surface reflectance observations. Results are evaluated on SEN12MS-CR **winter scenes only** "
            "(false-colour Green/Red/NIR bands, 10 m Sentinel-2) and not ISRO LISS-IV.\n"
            "- **Geospatial Compliance**: Foreign (non-Indian) operators may face resolution/accuracy limits under "
            "India's 2021 DST geospatial guidelines and must confirm applicability before any public deployment."
        )

    st.markdown(render_footer(), unsafe_allow_html=True)


if __name__ == "__main__":
    show_privacy()
