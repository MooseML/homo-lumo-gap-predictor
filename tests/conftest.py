import os
import sys
import tempfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

# app.py opens its SQLite DB under DB_DIR and caches the connection for the whole
# process, so point it at a throwaway directory once, before any test runs the app.
os.environ["DB_DIR"] = tempfile.mkdtemp(prefix="homolumo-tests-")


@pytest.fixture(autouse=True)
def _run_from_repo_root(monkeypatch):
    """MODEL_PATH in app.py is relative to the repo root."""
    monkeypatch.chdir(ROOT)
