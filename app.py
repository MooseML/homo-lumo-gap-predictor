import os
import pathlib
import sqlite3
import sys
import tempfile
from datetime import datetime, timezone

import pandas as pd
import streamlit as st
import torch
from rdkit import Chem
from rdkit.Chem import Draw
from torch_geometric.loader import DataLoader

from model import load_model
from utils import SmilesColumnError, parse_smiles_csv, smiles_to_data

#  configuration 
DEVICE, RDKIT_DIM, MODEL_PATH, MAX_DISPLAY = "cpu", 6, "best_hybridgnn.pt", 20

#  heavy imports already done above; now Streamlit starts 
@st.cache_resource
def get_model():
    return load_model(rdkit_dim=RDKIT_DIM, path=MODEL_PATH, device=DEVICE)

model = get_model()

# SQLite (cached) — DB stored in /data or /tmp
DB_DIR = pathlib.Path(os.getenv("DB_DIR", "/tmp"))
DB_DIR.mkdir(parents=True, exist_ok=True)

@st.cache_resource
def init_db():
    conn = sqlite3.connect(DB_DIR / "predictions.db", check_same_thread=False)
    conn.execute(
        """CREATE TABLE IF NOT EXISTS predictions(
               id INTEGER PRIMARY KEY AUTOINCREMENT,
               smiles TEXT, prediction REAL, timestamp TEXT)"""
    )
    conn.commit()
    return conn

conn = init_db()

#  compact info panel 
with st.sidebar.expander("Info & Env", expanded=False):
    st.write(f"Python {sys.version.split()[0]}")
    st.write(f"Temp dir: `{tempfile.gettempdir()}` "
             f"({'writable' if os.access(tempfile.gettempdir(), os.W_OK) else 'read-only'})")
    if "csv_bytes" in st.session_state:
        st.write(f"Last upload: **{len(st.session_state['csv_bytes'])/1024:.1f} KB**")

#  header and instructions (unchanged) 
st.title("HOMO-LUMO Gap Predictor")
st.markdown("""
This app predicts the HOMO-LUMO energy gap for molecules using a trained Graph Neural Network (GNN).

**Instructions:**
- Enter a **single SMILES** string or **comma/newline separated list** in the box below.
- Or **upload a CSV file** containing a single column of SMILES strings.
- **Note**: If you've uploaded a CSV and want to switch to typing SMILES, please click the "X" next to the uploaded file to clear it.
- SMILES format should look like: `O=C(C)Oc1ccccc1C(=O)O` (for aspirin).
- The app will display predictions and molecule images (up to 20 shown at once).
""")

#  uploader (outside the form) 
csv_file = st.file_uploader("CSV with SMILES", type=["csv"])
if csv_file is not None:
    st.session_state["csv_bytes"] = csv_file.getvalue()  # cache raw bytes

#  textarea and button 
smiles_list = []
with st.form("main_form"):
    smiles_text = st.text_area(
        "…or paste SMILES (comma/newline separated)",
        placeholder="CC(=O)Oc1ccccc1C(=O)O",
        height=120,
    )
    run = st.form_submit_button("Run Prediction")

#  decide which input to use 
if run:
    if smiles_text.strip():                      # user typed → override CSV
        smiles_list = [
            s.strip() for s in smiles_text.replace("\n", ",").split(",") if s.strip()
        ]
        st.session_state.pop("csv_bytes", None)  # forget previous upload
        st.success(f"{len(smiles_list)} SMILES parsed from textbox")

    elif "csv_bytes" in st.session_state:        # CSV path
        try:
            smiles_list, header = parse_smiles_csv(st.session_state["csv_bytes"])
            st.success(f"{len(smiles_list)} SMILES loaded from CSV")
            if header is not None:
                st.caption(f"Row 1 (`{header}`) was read as the column header.")
        except SmilesColumnError as e:
            st.error(str(e))
        except ValueError as e:  # bad encoding, empty file or malformed CSV
            st.error(f"CSV error: {e}")

    else:
        st.warning("No input provided.")

#  inference & display 
if smiles_list:
    results, rejected = smiles_to_data(smiles_list, device=DEVICE)

    if rejected:
        st.warning(f"{len(rejected)} of {len(smiles_list)} inputs were rejected.")
        with st.expander("Rejected inputs", expanded=True):
            st.dataframe(
                pd.DataFrame(rejected, columns=["SMILES", "Reason"]), hide_index=True
            )

    if not results:
        st.warning("No valid molecules.")
    else:
        vsmi, vdata = zip(*results)
        preds = []
        for batch in DataLoader(vdata, batch_size=64):
            with torch.no_grad():
                preds.extend(model(batch.to(DEVICE)).view(-1).cpu().numpy().tolist())

        # log everything; MAX_DISPLAY below only limits what is drawn
        now = datetime.now(timezone.utc).isoformat()
        conn.executemany(
            "INSERT INTO predictions(smiles, prediction, timestamp) VALUES (?,?,?)",
            [(smi, float(pred), now) for smi, pred in zip(vsmi, preds)],
        )
        conn.commit()

        st.subheader(f"Results (first {MAX_DISPLAY})")
        for i, (smi, pred) in enumerate(zip(vsmi, preds)):
            if i >= MAX_DISPLAY:
                st.info("...Only Displaying 20 Compounds")
                break
            mol = Chem.MolFromSmiles(smi)
            if mol:
                st.image(Draw.MolToImage(mol, size=(250, 250)))
            st.write(f"`{smi}` → **{pred:.4f} eV**")

        st.download_button(
            "Download CSV",
            pd.DataFrame({"SMILES": vsmi, "Gap (eV)": [round(p, 4) for p in preds]})
              .to_csv(index=False).encode(),
            "homolumo_predictions.csv",
            "text/csv",
        )
