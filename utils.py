from io import StringIO

import pandas as pd
import torch
from ogb.utils import smiles2graph
from rdkit import Chem
from rdkit.Chem import Descriptors
from torch_geometric.data import Data


def compute_rdkit_features(smiles):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError("Invalid SMILES")
    if mol.GetNumAtoms() == 0:  # e.g. an empty string, which RDKit accepts
        raise ValueError("No atoms in molecule")
    return [
        Descriptors.MolWt(mol),
        Descriptors.NumRotatableBonds(mol),
        Descriptors.TPSA(mol),
        Descriptors.NumHAcceptors(mol),
        Descriptors.NumHDonors(mol),
        Descriptors.RingCount(mol)
    ]

def smiles_to_data(smiles_list, device="cpu"):
    """Convert SMILES to graphs, keeping every input paired with its outcome.

    Returns (results, rejected), both in input order:
      results:  [(smiles, Data), ...]
      rejected: [(smiles, reason), ...]
    """
    results = []
    rejected = []

    for smi in smiles_list:
        try:
            rdkit_feats = compute_rdkit_features(smi)  # first: raises readable reasons
            graph = smiles2graph(smi)

            data = Data(
                x=torch.tensor(graph['node_feat'], dtype=torch.long),
                edge_index=torch.tensor(graph['edge_index'], dtype=torch.long),
                edge_attr=torch.tensor(graph['edge_feat'], dtype=torch.long),
                rdkit_feats=torch.tensor(rdkit_feats, dtype=torch.float32).unsqueeze(0),
                num_nodes=graph['num_nodes']
            )
        except Exception as e:  # noqa: BLE001 - one bad molecule must not sink the batch
            print(f"Error with SMILES '{smi}': {e}")
            rejected.append((smi, str(e) or type(e).__name__))
        else:
            results.append((smi, data))

    return results, rejected


class SmilesColumnError(ValueError):
    """The CSV has several columns and none of them is called SMILES."""


def parse_smiles_csv(raw):
    """Read SMILES from CSV bytes, with or without a header row.

    Returns (smiles_list, header); header is None if row 1 was read as data.
    A single column has a header if its first cell is not a valid SMILES.
    Several columns need a header row with a 'SMILES' column (any case).
    Lines starting with '#' are comments.
    """
    # Not read_csv(comment="#"): that also cuts triple bonds, turning CC#N into CC.
    # No SMILES starts with '#', so dropping whole lines is safe.
    # utf-8-sig drops the BOM Excel adds.
    lines = raw.decode("utf-8-sig").splitlines()
    text = "\n".join(line for line in lines if not line.lstrip().startswith("#"))

    # keep_default_na=False: text such as "NA" must reach the user as a rejected
    # input, not vanish as a missing value.
    df = pd.read_csv(
        StringIO(text),
        header=None,
        dtype=str,
        keep_default_na=False,
    ).fillna("")
    first_row = [cell.strip() for cell in df.iloc[0]]

    if len(first_row) == 1:
        col = 0
        has_header = Chem.MolFromSmiles(first_row[0]) is None
    else:
        col = next((i for i, c in enumerate(first_row) if c.lower() == "smiles"), None)
        if col is None:
            raise SmilesColumnError("CSV needs one column or a 'SMILES' column.")
        has_header = True

    cells = df[col].iloc[1 if has_header else 0:].str.strip()
    return [c for c in cells if c], first_row[col] if has_header else None
