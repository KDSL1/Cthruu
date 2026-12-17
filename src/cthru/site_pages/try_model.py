"""Try the Model page wrapper for C-THRU.

Requires authentication. Enforces access control in code.
"""

from cthru.site_pages.demo import show_demo

def show_try_model():
    show_demo(enforce_login=True)

if __name__ == "__main__":
    show_try_model()
