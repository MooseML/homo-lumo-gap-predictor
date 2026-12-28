import math

import pytest
import torch
from torch_geometric.loader import DataLoader

from model import load_model
from utils import SmilesColumnError, parse_smiles_csv, smiles_to_data

ASPIRIN = "CC(=O)Oc1ccccc1C(=O)O"


@pytest.fixture(scope="module")
def model():
    return load_model(rdkit_dim=6, path="best_hybridgnn.pt", device="cpu")


def predict(model, results):
    batch = next(iter(DataLoader([d for _, d in results], batch_size=len(results))))
    with torch.no_grad():
        return model(batch).view(-1).tolist()


# --- smiles_to_data ---------------------------------------------------------


def test_invalid_smiles_mid_list_keeps_pairing(model):
    results, rejected = smiles_to_data(["CCO", "not_a_molecule", "c1ccccc1"])

    assert [s for s, _ in results] == ["CCO", "c1ccccc1"]
    assert [d.num_nodes for _, d in results] == [3, 6]  # each graph is its own SMILES
    assert rejected == [("not_a_molecule", "Invalid SMILES")]

    alone = [predict(model, smiles_to_data([s])[0])[0] for s in ("CCO", "c1ccccc1")]
    assert predict(model, results) == pytest.approx(alone, abs=1e-3)


@pytest.mark.parametrize("position", [0, 1, 2])
def test_nothing_is_dropped_wherever_the_bad_input_is(position):
    smiles = ["CCO", "c1ccccc1"]
    smiles.insert(position, "not_a_molecule")

    results, rejected = smiles_to_data(smiles)

    assert [s for s, _ in results] == ["CCO", "c1ccccc1"]
    assert [s for s, _ in rejected] == ["not_a_molecule"]


def test_molecule_without_atoms_is_rejected():
    # RDKit parses "" into a zero-atom molecule, which would break batching.
    assert smiles_to_data([""]) == ([], [("", "No atoms in molecule")])


# --- parse_smiles_csv -------------------------------------------------------


@pytest.mark.parametrize(
    ("raw", "smiles", "header"),
    [
        pytest.param(b"CCO\nc1ccccc1\n", ["CCO", "c1ccccc1"], None, id="headerless"),
        pytest.param(b"\xef\xbb\xbfCCO\nC\n", ["CCO", "C"], None, id="headerless-excel-bom"),
        pytest.param(b"SMILES\nCCO\nC\n", ["CCO", "C"], "SMILES", id="smiles-header"),
        pytest.param(b"molecule\nCCO\nC\n", ["CCO", "C"], "molecule", id="other-header"),
        pytest.param(b"id,Smiles\n1,CCO\n2,C\n", ["CCO", "C"], "Smiles", id="multi-column"),
        pytest.param(b"# note\nCCO\n  # note\nC\n", ["CCO", "C"], None, id="comment-lines"),
        pytest.param(b"# a\r\nCC#N\r\nC\r\n", ["CC#N", "C"], None, id="comment-lines-crlf"),
        pytest.param(b"CC#N\nC#C\n", ["CC#N", "C#C"], None, id="triple-bonds"),
        pytest.param(
            b"id,SMILES,note\n1,CC#N,x\n2,C#C,y\n",
            ["CC#N", "C#C"],
            "SMILES",
            id="triple-bonds-multi-column",
        ),
        pytest.param(b"CCO\nNA\n\nC\n", ["CCO", "NA", "C"], None, id="na-text-not-dropped"),
    ],
)
def test_parse_smiles_csv(raw, smiles, header):
    assert parse_smiles_csv(raw) == (smiles, header)


def test_multi_column_csv_without_smiles_column_is_an_error():
    with pytest.raises(SmilesColumnError, match="one column or a 'SMILES' column"):
        parse_smiles_csv(b"id,name\n1,ethanol\n")


# --- model ------------------------------------------------------------------

def test_aspirin_prediction_is_pinned(model):
    # Observed 5.662818431854248 on three consecutive runs of best_hybridgnn.pt
    # (Python 3.10, torch 2.2.0, CPU, macOS x86_64) before the fixes in this PR.
    # The tolerance only leaves room for float differences between platforms.
    first, second = (predict(model, smiles_to_data([ASPIRIN])[0])[0] for _ in range(2))

    assert math.isfinite(first)
    assert first == second
    assert first == pytest.approx(5.6628, abs=1e-3)
