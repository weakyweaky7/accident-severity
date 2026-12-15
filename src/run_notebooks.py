"""Run project notebooks one by one and log the progress of every cell.

Usage (from the project folder):
    .venv/bin/python src/run_notebooks.py                      # all notebooks 00-08 in order
    .venv/bin/python src/run_notebooks.py 04_prioritization    # only selected notebooks

Watch the progress in another terminal:
    tail -f logs/run_notebooks.log

Outputs are written into each .ipynb file when that notebook is finished.
Notebooks run one after another (never in parallel) to keep memory use low.
"""
import sys
import time
from datetime import datetime
from pathlib import Path

import nbformat
from nbclient import NotebookClient

PROJECT_DIR = Path(__file__).resolve().parents[1]
NOTEBOOK_DIR = PROJECT_DIR / "notebooks"
LOG_FILE = PROJECT_DIR / "logs" / "run_notebooks.log"
ORDER = ["00_data_preparation", "01_eda", "02_preprocessing_features", "03_classification",
         "04_prioritization", "05_time_series", "06_clustering", "07_nlp_text_leakage", "08_experiments"]


def log(message):
    line = f"[{datetime.now():%H:%M:%S}] {message}"
    print(line, flush=True)
    with open(LOG_FILE, "a") as f:
        f.write(line + "\n")


def run_notebook(name):
    path = NOTEBOOK_DIR / f"{name}.ipynb"
    nb = nbformat.read(path, as_version=4)
    code_cells = [i for i, c in enumerate(nb.cells) if c.cell_type == "code"]
    timers = {}

    def on_start(cell, cell_index, **kwargs):
        timers[cell_index] = time.time()
        first_line = cell.source.strip().split("\n")[0][:70] if cell.source.strip() else ""
        log(f"  {name}: cell {code_cells.index(cell_index) + 1}/{len(code_cells)} started  | {first_line}")

    def on_done(cell, cell_index, **kwargs):
        seconds = time.time() - timers.get(cell_index, time.time())
        log(f"  {name}: cell {code_cells.index(cell_index) + 1}/{len(code_cells)} done in {seconds:.0f} s")

    client = NotebookClient(nb, timeout=None, kernel_name="python3",
                            resources={"metadata": {"path": str(NOTEBOOK_DIR)}},
                            on_cell_execute=on_start, on_cell_executed=on_done)
    start = time.time()
    log(f"START {name} ({len(code_cells)} code cells)")
    try:
        client.execute()
    except Exception as error:
        nbformat.write(nb, path)   # keep the outputs that were produced before the error
        log(f"ERROR in {name}: {type(error).__name__}: {str(error)[:300]}")
        raise
    nbformat.write(nb, path)
    log(f"FINISHED {name} in {(time.time() - start) / 60:.1f} min")


if __name__ == "__main__":
    LOG_FILE.parent.mkdir(exist_ok=True)
    names = sys.argv[1:] or ORDER
    for name in names:
        run_notebook(name)
    log("ALL DONE")
