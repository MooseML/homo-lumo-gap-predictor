"""End-to-end tests: drive the real app.py and check what the user would see.

These only touch the UI and the DB, so they also run against older versions of
the code, whatever smiles_to_data() returns.
"""
import os
import re
import sqlite3
from pathlib import Path

from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parent.parent


def run_app(text=None, csv=None):
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=120)
    if csv is not None:
        at.session_state["csv_bytes"] = csv  # what the uploader stores
    at.run()
    if text is not None:
        at.text_area[0].set_value(text)
    at.button[0].click().run()
    assert not at.exception
    return at


def shown(at):
    """[(smiles, value)] in display order."""
    hits = (re.match(r"`(.+)` → \*\*(-?[\d.]+)", m.value) for m in at.markdown)
    return [(h[1], float(h[2])) for h in hits if h]


def db_rows():
    with sqlite3.connect(Path(os.environ["DB_DIR"]) / "predictions.db") as conn:
        return conn.execute(
            "SELECT smiles, prediction, timestamp FROM predictions ORDER BY id"
        ).fetchall()


def test_invalid_smiles_does_not_shift_predictions():
    valid = ["CCO", "CC(=O)O", "c1ccccc1"]
    alone = [shown(run_app(s))[0] for s in valid]

    at = run_app("CCO,not_a_molecule,CC(=O)O,c1ccccc1")

    assert shown(at) == alone


def test_rejected_inputs_are_shown_with_reason():
    at = run_app("CCO,not_a_molecule,c1ccccc1")

    assert any("1 of 3" in w.value for w in at.warning)
    assert at.dataframe[0].value.to_dict("records") == [
        {"SMILES": "not_a_molecule", "Reason": "Invalid SMILES"}
    ]


def test_all_invalid_keeps_no_valid_molecules_message():
    at = run_app("not_a_molecule,also_bad")

    assert "No valid molecules." in [w.value for w in at.warning]
    assert len(at.dataframe[0].value) == 2
    assert shown(at) == []


def test_headerless_csv_shows_every_molecule():
    at = run_app(csv=b"CCO\nc1ccccc1\nCC(=O)O\n")

    assert [s for s, _ in shown(at)] == ["CCO", "c1ccccc1", "CC(=O)O"]


def test_triple_bond_in_csv_matches_text_input():
    assert shown(run_app(csv=b"SMILES\nCC#N\n")) == shown(run_app("CC#N"))


def test_every_prediction_is_logged_beyond_display_cap():
    smiles = ["C" * n for n in range(1, 31)]  # 30 > MAX_DISPLAY (20)
    before = len(db_rows())

    at = run_app(",".join(smiles))

    new = db_rows()[before:]
    assert [r[0] for r in new] == smiles
    assert all(r[2].endswith("+00:00") for r in new)
    assert len(shown(at)) == 20
