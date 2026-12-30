"""Smoke-test runner for the ngen-bmi image. Run with the ngen-bmi venv python
from /tests (see test-entrypoint.sh); exits non-zero if any suite fails."""
import sys
import unittest

SUITES = [
    ("Jupyter, terminal and HydroShare environment", "test_jupyter_env*.py"),
    ("ngen build, model libraries and t-route", "test_ngen_build*.py"),
    ("ngen_bmi: parameters and runs", "test_ngen_bmi*.py"),
    ("Model plugins", "test_plugins*.py"),
]

if __name__ == "__main__":
    verbosity = 2 if "-v" in sys.argv else 1
    failed = False
    for title, pattern in SUITES:
        print(f"\n===== {title} =====", flush=True)
        suite = unittest.TestLoader().discover(".", pattern=pattern)
        result = unittest.TextTestRunner(verbosity=verbosity).run(suite)
        failed |= not result.wasSuccessful()
    sys.exit(1 if failed else 0)
