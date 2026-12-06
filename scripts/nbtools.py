"""Tiny helper: build a notebook from (kind, source) cells and execute it in place (used by scripts/build_*.py)."""
import sys
from pathlib import Path

import nbformat
from nbclient import NotebookClient

NB_DIR = Path(__file__).resolve().parents[1] / "notebooks"


def build(name, cells, execute=True, timeout=7200):
    nb = nbformat.v4.new_notebook()
    nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    nb.cells = [nbformat.v4.new_markdown_cell(src.strip()) if kind == "md" else nbformat.v4.new_code_cell(src.strip())
                for kind, src in cells]
    path = NB_DIR / name
    if execute:
        NotebookClient(nb, timeout=timeout, kernel_name="python3",
                       resources={"metadata": {"path": str(NB_DIR)}}).execute()
    nbformat.write(nb, path)
    print("wrote", path, file=sys.stderr)
    return path


SETUP = r'''
import os, sys, warnings, time
os.environ["TQDM_DISABLE"] = "1"
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.abspath(".."))
import numpy as np, pandas as pd, matplotlib.pyplot as plt
pd.set_option("display.width", 200); pd.set_option("display.max_columns", 30); pd.set_option("display.max_colwidth", 80)
plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False})
FIG, TAB = os.path.abspath("../results/figures"), os.path.abspath("../results/tables")
os.makedirs(FIG, exist_ok=True); os.makedirs(TAB, exist_ok=True)
'''
