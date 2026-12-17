"""Account and Authentication Page for C-THRU (Sign up / Login / Profile).

Features:
- Real local SQLite database (data/users.db)
- Bcrypt password hashing (min length 10)
- Lockout rate-limiting (locks after 5 failures)
- Neutral error messages on signup and login
- Plan management with simulated Demo checkout
- Today's real usage tracking
- Password change and account deletion
"""

import streamlit as st

from cthru.app_theme import load_site_config, render_breadcrumb, render_footer
from cthru.auth import (
    authenticate_user,
    change_user_password,
    change_user_plan,
    cleanup_user_temp_files,
    delete_user_account,
    get_daily_usage,
    get_plan_limits,
    register_user,
)


def show_account():
    st.markdown(render_breadcrumb("Account"), unsafe_allow_html=True)
    conf = load_site_config()
    plans_conf = conf.get("plans", {})

    if "authenticated_user" not in st.session_state:
        st.session_state["authenticated_user"] = None

    user = st.session_state.get("authenticated_user")

    if user:
        usage = get_daily_usage(user["id"])
        limits = get_plan_limits(user["plan"])

        st.markdown(f"## 👤 Operator Console: `{user['display_name']}`")
        st.caption(f"Email: {user['email']} | Registered: {user['created_at'][:10]} | Session Active")

        # 1. Plan & Real Daily Usage Card
        with st.container(border=True):
            st.markdown(f"### 🚀 Current Tier: `{user['plan']}`")

            c1, c2, c3 = st.columns(3)
            with c1:
                st.metric(
                    label="Reconstructions Today",
                    value=f"{usage['reconstruction_count']} / {limits['max_runs_per_day']}",
                    help="Daily limit enforced in code. Resets at midnight UTC.",
                )
            with c2:
                st.metric(
                    label="Tiles Processed Today",
                    value=f"{usage['tiles_processed']}",
                    help="Total 256x256 sub-patches reconstructed today.",
                )
            with c3:
                st.metric(
                    label="Max Tiles Per Run",
                    value=f"{limits['max_tiles_per_run']}",
                    help="Maximum area mosaic capacity supported by active plan tier.",
                )

            st.markdown("#### Entitlements")
            st.markdown(f"- **Uncertainty Mapping**: {'✅ Enabled' if limits['uncertainty_map'] else '❌ Extended Research Access Feature'}")
            st.caption("Diffusion and physics-guided models are planned future work and are not implemented in this release.")

            st.markdown("---")
            st.markdown("#### Access Tier Switcher (Academic project, not for sale)")
            st.info("ℹ️ **Academic project, not for sale.** Switching tiers only adjusts local evaluation limits; no billing or payment exists.")

            new_target_plan = "Pro" if user["plan"] == "Free" else "Free"
            btn_label = f"⚡ Switch to {plans_conf.get('pro_name', 'Extended Research Access')} (Academic project, not for sale)" if user["plan"] == "Free" else "Switch to Standard Access"

            if st.button(btn_label, type="primary"):
                ok, msg = change_user_plan(user["id"], new_target_plan, note="User switched academic access tier")
                if ok:
                    st.session_state["authenticated_user"]["plan"] = new_target_plan
                    st.success(msg)
                    st.rerun()
                else:
                    st.error(msg)

        # 2. Change Password Card
        with st.container(border=True):
            st.markdown("### 🔑 Change Password")
            old_pwd = st.text_input("Current Password", type="password", placeholder="Enter current password", key="cp_old")
            new_pwd = st.text_input("New Password (minimum 10 characters)", type="password", placeholder="At least 10 characters", key="cp_new")

            if st.button("Update Password"):
                if not old_pwd or not new_pwd:
                    st.error("Please fill in both current and new passwords.")
                else:
                    ok, msg = change_user_password(user["id"], old_pwd, new_pwd)
                    if ok:
                        st.success(msg)
                    else:
                        st.error(msg)

        # 3. Account Actions Card (Logout & Deletion)
        with st.container(border=True):
            st.markdown("### ⚙️ Account Management")
            col_out, col_del = st.columns([1, 1])

            with col_out:
                if st.button("🚪 Sign Out", type="secondary", width="stretch"):
                    cleanup_user_temp_files(user["id"])
                    st.session_state["authenticated_user"] = None
                    st.session_state["s2_cloudy_arr"] = None
                    st.session_state["s1_sar_arr"] = None
                    st.session_state["reconstruction"] = None
                    st.session_state["reconstructed_surface_path"] = None
                    st.session_state["cloud_mask_path"] = None
                    st.success("Signed out successfully.")
                    st.rerun()

            with col_del:
                confirm_delete = st.checkbox("I understand deleting my account permanently removes all my data.")
                if st.button("🗑️ Delete Account", type="primary", disabled=not confirm_delete, width="stretch"):
                    delete_user_account(user["id"])
                    st.session_state["authenticated_user"] = None
                    st.success("Your account and all associated temporary files have been permanently deleted.")
                    st.rerun()

    else:
        st.markdown("## 🔐 Mission Access & Authentication")
        st.caption("Access model training checkpoints, custom GeoTIFF uploads, and high-resolution exports.")

        tab_login, tab_signup = st.tabs(["Sign In", "Create Account"])

        with tab_login:
            with st.container(border=True):
                u_email = st.text_input("Account Email", placeholder="operator@institution.org", key="login_email")
                u_pass = st.text_input("Password", type="password", placeholder="Enter your password", key="login_pass")

                if st.button("🚀 Sign In to Mission Control", type="primary"):
                    if not u_email or not u_pass:
                        st.error("Please enter both email and password.")
                    else:
                        user_dict, err = authenticate_user(u_email, u_pass)
                        if user_dict:
                            st.session_state["authenticated_user"] = user_dict
                            st.success(f"Welcome back, {user_dict['display_name']}!")
                            st.rerun()
                        else:
                            st.error(err)

        with tab_signup:
            with st.container(border=True):
                st.markdown("### Password Security Policy")
                st.caption("• Minimum 10 characters in length • Rate-limited against automated dictionary attempts.")

                new_display = st.text_input("Operator Name or Call-Sign", placeholder="e.g., Dr. A. Sharma", key="reg_display")
                new_email = st.text_input("Institutional / Account Email", placeholder="name@institution.org", key="reg_email")
                new_pwd1 = st.text_input("Password (min 10 characters)", type="password", placeholder="Minimum 10 characters", key="reg_pwd1")

                initial_plan = st.selectbox(
                    "Select Access Level",
                    ["Free", "Pro"],
                    format_func=lambda x: f"{plans_conf.get('demo_free_name', 'Standard Access') if x == 'Free' else plans_conf.get('pro_name', 'Extended Research Access')} — Academic project, not for sale",
                )

                if st.button("Create Account", type="primary"):
                    ok, msg = register_user(new_email, new_display, new_pwd1, plan=initial_plan)
                    if ok:
                        st.success(msg)
                    else:
                        st.error(msg)

    st.markdown(render_footer(), unsafe_allow_html=True)


if __name__ == "__main__":
    show_account()
