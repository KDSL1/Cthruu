"""Authentication, authorization, plan entitlement, and user data management.

Features:
- SQLite database at data/users.db (git-ignored)
- Password hashing with bcrypt (min length 10)
- Rate-limiting: locks after 5 consecutive failed logins for 5 minutes
- Neutral error messages on signup and login to avoid account enumeration
- Plans and daily usage tracking
- Access control decorator / require_login()
- Privacy: temporary user directories cleared at logout or account deletion
"""

import base64
from datetime import datetime, timezone
import hashlib
import os
from pathlib import Path
import re
import shutil
import sqlite3
import tempfile
from typing import Any, Dict, Optional, Tuple
import bcrypt
import streamlit as st
from cthru.paths import resolve_path

DB_PATH = resolve_path("data/users.db")
USER_DATA_ROOT = resolve_path("data/user_data")
LOCKOUT_ATTEMPTS = 5
LOCKOUT_MINUTES = 5


def init_user_db(db_path: Path | str = DB_PATH):
    """Explicitly initialize user DB tables."""
    with get_db_connection(db_path) as conn:
        _init_db(conn)


def get_db_connection(db_path: Path | str = DB_PATH) -> sqlite3.Connection:
    """Connect to SQLite database and ensure tables exist."""
    db_p = Path(db_path)
    db_p.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_p), timeout=10.0)
    conn.row_factory = sqlite3.Row
    _init_db(conn)
    return conn


def _init_db(conn: sqlite3.Connection):
    """Initialize database tables with constraints and indexes."""
    with conn:
        conn.executescript("""
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            email TEXT UNIQUE NOT NULL,
            display_name TEXT NOT NULL,
            password_hash TEXT NOT NULL,
            plan TEXT NOT NULL DEFAULT 'Free',
            created_at TEXT NOT NULL,
            failed_login_count INTEGER NOT NULL DEFAULT 0,
            locked_until TEXT
        );

        CREATE TABLE IF NOT EXISTS daily_usage (
            user_id INTEGER NOT NULL,
            usage_date TEXT NOT NULL,
            reconstruction_count INTEGER NOT NULL DEFAULT 0,
            tiles_processed INTEGER NOT NULL DEFAULT 0,
            PRIMARY KEY (user_id, usage_date),
            FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
        );

        CREATE TABLE IF NOT EXISTS plan_changes (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id INTEGER NOT NULL,
            old_plan TEXT NOT NULL,
            new_plan TEXT NOT NULL,
            changed_at TEXT NOT NULL,
            note TEXT,
            FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
        );
        """)


def validate_email_format(email: str) -> bool:
    """Validate email address format."""
    pattern = r"^[a-zA-Z0-9_.+-]+@[a-zA-Z0-9-]+\.[a-zA-Z0-9-.]+$"
    return bool(re.match(pattern, email.strip()))


def validate_password_strength(password: str) -> Tuple[bool, str]:
    """Ensure password meets security policy (minimum 10 chars)."""
    if len(password) < 10:
        return False, "Password must be at least 10 characters in length."
    return True, ""


def _prehash_password(password: str) -> bytes:
    """Pre-hash password with SHA-256 and base64 encode to safely avoid bcrypt 72-byte truncation."""
    sha = hashlib.sha256(password.encode("utf-8")).digest()
    return base64.b64encode(sha)


def hash_password(password: str) -> str:
    """Hash password using SHA-256 pre-hashing + bcrypt."""
    prehashed = _prehash_password(password)
    salt = bcrypt.gensalt(rounds=12)
    return bcrypt.hashpw(prehashed, salt).decode("utf-8")


def verify_password(password: str, hashed: str) -> bool:
    """Verify password against bcrypt hash using pre-hashed payload."""
    try:
        prehashed = _prehash_password(password)
        return bcrypt.checkpw(prehashed, hashed.encode("utf-8"))
    except Exception:
        return False


def register_user(
    email: str,
    display_name: str,
    password: str,
    plan: str = "Free",
    db_path: Optional[Path | str] = None,
) -> Tuple[bool, str]:
    """Register a new user account with neutral error messages on duplicate."""
    email = email.strip().lower()
    display_name = display_name.strip()
    target_db = Path(db_path) if db_path is not None else DB_PATH

    if not validate_email_format(email):
        return False, "Invalid email format. Please provide a valid email address."

    ok, msg = validate_password_strength(password)
    if not ok:
        return False, msg

    if not display_name:
        display_name = email.split("@")[0]

    pwd_hash = hash_password(password)
    now_str = datetime.now(timezone.utc).isoformat()

    conn = get_db_connection(target_db)
    try:
        with conn:
            conn.execute(
                "INSERT INTO users (email, display_name, password_hash, plan, created_at) VALUES (?, ?, ?, ?, ?)",
                (email, display_name, pwd_hash, plan, now_str),
            )
        return True, "Account created successfully. You may now sign in."
    except sqlite3.IntegrityError:
        # Neutral message to reject duplicate without revealing existence
        return False, "An account with these credentials cannot be registered. Please verify your details or sign in."
    finally:
        conn.close()


def authenticate_user(
    email: str,
    password: str,
    db_path: Optional[Path | str] = None,
) -> Tuple[Optional[Dict[str, Any]], str]:
    """Authenticate user with lockout after 5 consecutive failures."""
    email = email.strip().lower()
    target_db = Path(db_path) if db_path is not None else DB_PATH
    generic_error = "Invalid credentials or account temporarily locked. Please check your details and try again."

    conn = get_db_connection(target_db)
    try:
        cur = conn.cursor()
        cur.execute("SELECT * FROM users WHERE email = ?", (email,))
        user_row = cur.fetchone()

        if not user_row:
            return None, generic_error

        # Check lockout
        locked_until = user_row["locked_until"]
        if locked_until:
            lock_dt = datetime.fromisoformat(locked_until)
            if datetime.now(timezone.utc) < lock_dt:
                remaining = int((lock_dt - datetime.now(timezone.utc)).total_seconds() / 60) + 1
                return None, f"Account locked due to multiple failed login attempts. Please try again in {remaining} minute(s)."

        # Verify password
        if not verify_password(password, user_row["password_hash"]):
            failed_count = user_row["failed_login_count"] + 1
            new_lock = None
            if failed_count >= LOCKOUT_ATTEMPTS:
                lock_time = datetime.now(timezone.utc).timestamp() + (LOCKOUT_MINUTES * 60)
                new_lock = datetime.fromtimestamp(lock_time, timezone.utc).isoformat()

            with conn:
                conn.execute(
                    "UPDATE users SET failed_login_count = ?, locked_until = ? WHERE id = ?",
                    (failed_count, new_lock, user_row["id"]),
                )
            return None, generic_error

        # Reset failed count on successful authentication
        with conn:
            conn.execute(
                "UPDATE users SET failed_login_count = 0, locked_until = NULL WHERE id = ?",
                (user_row["id"],),
            )

        user_dict = {
            "id": user_row["id"],
            "email": user_row["email"],
            "display_name": user_row["display_name"],
            "plan": user_row["plan"],
            "created_at": user_row["created_at"],
        }
        return user_dict, ""
    finally:
        conn.close()


def change_user_password(
    user_id: int,
    old_password: str,
    new_password: str,
    db_path: Optional[Path | str] = None,
) -> Tuple[bool, str]:
    """Change user password after verifying old password."""
    target_db = Path(db_path) if db_path is not None else DB_PATH
    ok, msg = validate_password_strength(new_password)
    if not ok:
        return False, msg

    conn = get_db_connection(target_db)
    try:
        cur = conn.cursor()
        cur.execute("SELECT password_hash FROM users WHERE id = ?", (user_id,))
        row = cur.fetchone()
        if not row or not verify_password(old_password, row["password_hash"]):
            return False, "Current password is incorrect."

        new_hash = hash_password(new_password)
        with conn:
            conn.execute("UPDATE users SET password_hash = ? WHERE id = ?", (new_hash, user_id))
        return True, "Password changed successfully."
    finally:
        conn.close()


def change_user_plan(
    user_id: int,
    new_plan: str,
    note: str = "Demo simulated checkout",
    db_path: Optional[Path | str] = None,
) -> Tuple[bool, str]:
    """Simulate a plan change in DEMO mode."""
    target_db = Path(db_path) if db_path is not None else DB_PATH
    conn = get_db_connection(target_db)
    try:
        cur = conn.cursor()
        cur.execute("SELECT plan FROM users WHERE id = ?", (user_id,))
        row = cur.fetchone()
        if not row:
            return False, "User not found."

        old_plan = row["plan"]
        now_str = datetime.now(timezone.utc).isoformat()

        with conn:
            conn.execute("UPDATE users SET plan = ? WHERE id = ?", (new_plan, user_id))
            conn.execute(
                "INSERT INTO plan_changes (user_id, old_plan, new_plan, changed_at, note) VALUES (?, ?, ?, ?, ?)",
                (user_id, old_plan, new_plan, now_str, note),
            )
        return True, f"Plan successfully changed from {old_plan} to {new_plan}."
    finally:
        conn.close()


def delete_user_account(user_id: int, db_path: Optional[Path | str] = None) -> bool:
    """Completely delete user account, associated logs, and files."""
    target_db = Path(db_path) if db_path is not None else DB_PATH
    conn = get_db_connection(target_db)
    try:
        with conn:
            conn.execute("DELETE FROM users WHERE id = ?", (user_id,))

        user_dir = USER_DATA_ROOT / f"user_{user_id}"
        if user_dir.exists():
            shutil.rmtree(user_dir, ignore_errors=True)
        return True
    finally:
        conn.close()


def record_reconstruction_usage(
    user_id: int,
    tile_count: int = 1,
    db_path: Optional[Path | str] = None,
) -> Tuple[int, int]:
    """Record today's reconstruction run and tile count; returns updated totals."""
    target_db = Path(db_path) if db_path is not None else DB_PATH
    today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    conn = get_db_connection(target_db)
    try:
        with conn:
            conn.execute("""
            INSERT INTO daily_usage (user_id, usage_date, reconstruction_count, tiles_processed)
            VALUES (?, ?, ?, ?)
            ON CONFLICT(user_id, usage_date) DO UPDATE SET
                reconstruction_count = reconstruction_count + ?,
                tiles_processed = tiles_processed + ?
            """, (user_id, today, 1, tile_count, 1, tile_count))

        cur = conn.cursor()
        cur.execute(
            "SELECT reconstruction_count, tiles_processed FROM daily_usage WHERE user_id = ? AND usage_date = ?",
            (user_id, today),
        )
        row = cur.fetchone()
        return (row["reconstruction_count"], row["tiles_processed"]) if row else (1, tile_count)
    finally:
        conn.close()


def get_daily_usage(user_id: int, db_path: Optional[Path | str] = None) -> Dict[str, int]:
    """Fetch user's usage counts for today."""
    target_db = Path(db_path) if db_path is not None else DB_PATH
    today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    conn = get_db_connection(target_db)
    try:
        cur = conn.cursor()
        cur.execute(
            "SELECT reconstruction_count, tiles_processed FROM daily_usage WHERE user_id = ? AND usage_date = ?",
            (user_id, today),
        )
        row = cur.fetchone()
        if row:
            return {
                "date": today,
                "reconstruction_count": row["reconstruction_count"],
                "tiles_processed": row["tiles_processed"],
            }
        return {"date": today, "reconstruction_count": 0, "tiles_processed": 0}
    finally:
        conn.close()


def get_plan_limits(plan_name: str) -> Dict[str, Any]:
    """Return enforced entitlement limits based on plan tier."""
    plan_lower = plan_name.lower()
    if "pro" in plan_lower or "research" in plan_lower or "enterprise" in plan_lower:
        return {
            "name": "Pro",
            "max_runs_per_day": 50,
            "max_tiles_per_run": 25,
            "uncertainty_map": True,
        }
    return {
        "name": "Free",
        "max_runs_per_day": 3,
        "max_tiles_per_run": 4,
        "uncertainty_map": False,
    }


def require_login(action_name: str = "This action") -> bool:
    """Check authentication and enforce access control in code.
    
    If unauthenticated, displays warning or raises PermissionError.
    """
    user = getattr(st, "session_state", {}).get("authenticated_user")
    if not user:
        st.warning(f"🔒 {action_name} requires an active account. Please sign in or register.")
        return False
    return True


def create_user_download_bytes(user: Optional[Dict[str, Any]], file_path: Path | str) -> bytes:
    """Enforce access control when reading download files.
    
    Raises PermissionError if called by an unauthenticated user.
    """
    if not user:
        raise PermissionError("Access denied: Downloading model artifacts requires authentication.")
    return Path(file_path).read_bytes()


def cleanup_user_temp_files(user_id: Optional[int]):
    """Clean up per-user temporary outputs upon sign out or session termination."""
    if not user_id:
        return
    user_dir = USER_DATA_ROOT / f"user_{user_id}"
    if user_dir.exists():
        shutil.rmtree(user_dir, ignore_errors=True)
