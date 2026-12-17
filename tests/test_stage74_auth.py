"""Unit and integration tests for STAGE 7.4 authentication, plans, and access control."""

from pathlib import Path
import pytest
import sqlite3
import tempfile
import time

from cthru.auth import (
    authenticate_user,
    change_user_password,
    change_user_plan,
    create_user_download_bytes,
    delete_user_account,
    get_daily_usage,
    get_plan_limits,
    hash_password,
    init_user_db,
    record_reconstruction_usage,
    register_user,
    require_login,
    verify_password,
)


@pytest.fixture(autouse=True)
def temp_db(monkeypatch, tmp_path):
    """Provide an isolated temporary database for test execution."""
    db_file = tmp_path / "test_users.db"
    user_data_dir = tmp_path / "test_user_data"
    user_data_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr("cthru.auth.DB_PATH", db_file)
    monkeypatch.setattr("cthru.auth.USER_DATA_ROOT", user_data_dir)
    init_user_db(db_file)
    return db_file, user_data_dir


def test_password_hashing():
    """Verify password hashing produces bcrypt format and never matches plaintext."""
    pwd = "CorrectHorseBatteryStaple123!"
    h = hash_password(pwd)
    assert h.startswith("$2b$") or h.startswith("$2a$")
    assert h != pwd
    assert verify_password(pwd, h) is True
    assert verify_password("WrongPassword123!", h) is False


def test_password_longer_than_72_bytes_distinct():
    """Verify passwords sharing the first 72 bytes are not treated as equal due to SHA-256 pre-hashing."""
    prefix = "VeryLongSecretKey1234567890" * 3  # 81 characters
    pwd1 = prefix + "_variant_alpha"
    pwd2 = prefix + "_variant_beta"

    assert len(pwd1.encode("utf-8")) > 72
    assert len(pwd2.encode("utf-8")) > 72
    assert pwd1[:72] == pwd2[:72]  # Identical first 72 bytes

    h1 = hash_password(pwd1)
    assert verify_password(pwd1, h1) is True
    assert verify_password(pwd2, h1) is False, "Collision detected on passwords sharing first 72 bytes!"


def test_user_registration_and_duplicate_handling(temp_db):
    """Test user signup, password storage, and neutral duplicate rejection."""
    db_file, _ = temp_db
    ok, msg = register_user("scientist@example.org", "Scientist", "SuperSecretPass123!")
    assert ok is True
    assert "successfully" in msg.lower()

    # Verify directly in SQLite that plaintext password is NOT stored
    conn = sqlite3.connect(db_file)
    cursor = conn.cursor()
    cursor.execute("SELECT id, email, password_hash, plan FROM users WHERE email = ?", ("scientist@example.org",))
    row = cursor.fetchone()
    conn.close()
    assert row is not None
    uid = row[0]
    assert row[1] == "scientist@example.org"
    assert row[2].startswith("$2b$")
    assert "SuperSecretPass123!" not in row[2]
    assert row[3].lower() == "free"

    # Duplicate registration must fail with neutral message
    ok2, msg2 = register_user("scientist@example.org", "Scientist Two", "AnotherPassword999!")
    assert ok2 is False
    # Neutral message that does not leak email existence explicitly
    assert "cannot be registered" in msg2.lower()


def test_login_lockout_rate_limit(temp_db):
    """Test login lockout after 5 consecutive failed attempts."""
    register_user("operator@isro.gov.in", "Operator", "ValidPassword789!")

    # 4 failed attempts should not lock out
    for i in range(4):
        u, msg = authenticate_user("operator@isro.gov.in", f"wrong_pwd_{i}")
        assert u is None
        assert "invalid" in msg.lower()

    # 5th failed attempt triggers lockout
    u5, msg5 = authenticate_user("operator@isro.gov.in", "wrong_pwd_5")
    assert u5 is None
    assert "locked" in msg5.lower()

    # Even with correct password, account remains locked
    u_lock, msg_lock = authenticate_user("operator@isro.gov.in", "ValidPassword789!")
    assert u_lock is None
    assert "locked" in msg_lock.lower()


def test_access_control_and_download_protection(temp_db, tmp_path):
    """Verify require_login and create_user_download_bytes reject unauthenticated users."""
    test_file = tmp_path / "test_artifact.tif"
    fake_data = b"GEOTIFF_TEST_BYTES_STAGE74"
    test_file.write_bytes(fake_data)

    # 1. require_login check: None or missing session state returns False
    assert require_login("Protected action") is False

    # 2. Download protection test: None user must strictly raise PermissionError
    with pytest.raises(PermissionError, match="Access denied: Downloading model artifacts requires authentication."):
        create_user_download_bytes(None, test_file)

    # 3. Non-existent file with None user still raises PermissionError (permission checked BEFORE file access)
    non_existent = tmp_path / "non_existent.tif"
    with pytest.raises(PermissionError):
        create_user_download_bytes(None, non_existent)

    # 4. Register and authenticate test user in isolated temp DB
    register_user("test_analyst@domain.local", "TestAnalyst", "ValidPassword789!")
    user_dict, _ = authenticate_user("test_analyst@domain.local", "ValidPassword789!")
    assert user_dict is not None
    assert user_dict["email"] == "test_analyst@domain.local"

    # 5. Authenticated user successfully downloads bytes
    res_auth = create_user_download_bytes(user_dict, test_file)
    assert res_auth == fake_data


def test_plan_limits_and_daily_usage(temp_db):
    """Test plan limit enforcement, usage recording, and daily boundaries."""
    _, user_dir = temp_db
    register_user("farmer@field.in", "Farmer", "StrongPassWord123!")
    user, _ = authenticate_user("farmer@field.in", "StrongPassWord123!")
    user_id = user["id"]

    limits_free = get_plan_limits("Free")
    assert limits_free["max_runs_per_day"] == 3
    assert limits_free["max_tiles_per_run"] == 4
    assert limits_free["uncertainty_map"] is False

    limits_pro = get_plan_limits("Pro")
    assert limits_pro["max_runs_per_day"] == 50
    assert limits_pro["uncertainty_map"] is True

    # Check 0 usage initially
    usage0 = get_daily_usage(user_id)
    assert usage0["reconstruction_count"] == 0
    assert usage0["tiles_processed"] == 0

    # Record 3 runs of 1 tile each
    for _ in range(3):
        record_reconstruction_usage(user_id, tile_count=1)

    usage3 = get_daily_usage(user_id)
    assert usage3["reconstruction_count"] == 3
    assert usage3["tiles_processed"] == 3
    assert usage3["reconstruction_count"] >= limits_free["max_runs_per_day"]


def test_plan_upgrade_downgrade(temp_db):
    """Test demo plan upgrade and downgrade writing audit records."""
    db_file, _ = temp_db
    register_user("client@space.co", "Client", "ClientPassword123!")
    user, _ = authenticate_user("client@space.co", "ClientPassword123!")
    uid = user["id"]

    ok_up, msg_up = change_user_plan(uid, "Pro")
    assert ok_up is True

    conn = sqlite3.connect(db_file)
    conn.row_factory = sqlite3.Row
    cursor = conn.cursor()
    cursor.execute("SELECT plan FROM users WHERE id = ?", (uid,))
    assert cursor.fetchone()["plan"] == "Pro"

    cursor.execute("SELECT old_plan, new_plan FROM plan_changes WHERE user_id = ?", (uid,))
    change = cursor.fetchone()
    assert change["old_plan"] == "Free"
    assert change["new_plan"] == "Pro"
    conn.close()


def test_change_password_and_delete_account(temp_db):
    """Test password update and account deletion with temp file cleanup."""
    db_file, user_dir = temp_db
    register_user("delete_me@domain.com", "ToDelete", "InitialPassword123!")
    user, _ = authenticate_user("delete_me@domain.com", "InitialPassword123!")
    uid = user["id"]

    # Verify password change
    ok_pwd, _ = change_user_password(uid, "InitialPassword123!", "BrandNewPassword456!")
    assert ok_pwd is True

    # Failed auth with old password
    user_old, _ = authenticate_user("delete_me@domain.com", "InitialPassword123!")
    assert user_old is None

    # Success with new password
    user_new, _ = authenticate_user("delete_me@domain.com", "BrandNewPassword456!")
    assert user_new is not None

    # Create dummy user file in user directory
    user_folder = user_dir / f"user_{uid}"
    user_folder.mkdir(parents=True, exist_ok=True)
    dummy_file = user_folder / "test_artifact.tif"
    dummy_file.write_text("dummy")
    assert dummy_file.exists()

    # Delete user account
    ok_del = delete_user_account(uid)
    assert ok_del is True

    # Verify user row deleted
    conn = sqlite3.connect(db_file)
    cursor = conn.cursor()
    cursor.execute("SELECT * FROM users WHERE id = ?", (uid,))
    assert cursor.fetchone() is None
    conn.close()

    # Verify user folder removed
    assert not user_folder.exists()
