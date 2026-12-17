# C-THRU Known Issues

## 1. Pre-Existing Playwright Header Navigation Test Failure (RESOLVED in Part E)

- **Test:** `tests/test_stage81_playwright.py::test_playwright_header_cursor_and_screenshots`
- **Original error (Phase 1 baseline):**
  ```text
  AssertionError: Header link .cthru-nav-menu a[href='/home'] not visible
  ```
- **Root Cause:** `app.py` mounts **Home** as the default route (`/` / `slug=""`) and **Live Demo** at `/live-demo` (`url_path="live-demo"`), matching `NAV_ITEMS` in `src/cthru/app_theme.py`. However, `tests/test_stage81_playwright.py` still had the older reversed mapping (`Live Demo` at `/` and `Home` at `/home`), so `.cthru-nav-menu a[href='/home']` did not exist.
- **Resolution:** Updated `pages_to_test`, `header_click_targets`, and the canvas slug checks in `tests/test_stage81_playwright.py` to match `app.py` (`Home` at `/`, `Live Demo` at `/live-demo`).
