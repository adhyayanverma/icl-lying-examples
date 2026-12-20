"""Build notebooks/colab.ipynb, which runs the project on a Google Colab GPU.

    python notebooks/make_colab.py

The notebook carries its own copy of the code, so run this again after changing anything in
src/, configs/ or tests/. Models and logs go to Google Drive, so a disconnected session
continues from the last checkpoint.
"""

import base64
import io
import json
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PATTERNS = ("src/*.py", "configs/*.yaml", "tests/*.py", "pytest.ini", "results/baseline_settings.json")


def packed_code():
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        for pattern in PATTERNS:
            for path in sorted(ROOT.glob(pattern)):
                archive.write(path, path.relative_to(ROOT).as_posix())
    return base64.b64encode(buffer.getvalue()).decode()


def markdown(text):
    return {"cell_type": "markdown", "metadata": {}, "source": text}


def code(text):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": text.strip()}


CELLS = [
    markdown("# Can transformers spot lying examples in their context?\n\n"
             "Trains and evaluates the depth models (E6) on a Colab GPU. Choose **Runtime > Change runtime "
             "type > GPU**, then **Run all**. If the session disconnects, run everything again: finished models "
             "are skipped and the current one continues from its last checkpoint."),
    markdown("## 1. GPU and Google Drive"),
    code("""
import torch
assert torch.cuda.is_available(), "No GPU: choose Runtime > Change runtime type > GPU"
print(torch.cuda.get_device_name(0), "| torch", torch.__version__)

from google.colab import drive
drive.mount("/content/drive")
DRIVE = "/content/drive/MyDrive/lying_examples"
"""),
    markdown("## 2. Unpack the code and run the tests"),
    code("""
import base64, io, os, zipfile
CODE = "@@CODE@@"
os.makedirs("/content/project", exist_ok=True)
zipfile.ZipFile(io.BytesIO(base64.b64decode(CODE))).extractall("/content/project")
%cd /content/project
os.makedirs(f"{DRIVE}/checkpoints", exist_ok=True)
os.makedirs(f"{DRIVE}/logs", exist_ok=True)
!python -m pytest -q 2>&1 | tail -5
"""),
    markdown("## 3. Speed test (nothing is kept)"),
    code("""
for depth in (1, 2, 8):
    !python -m src.train --config configs/mixed_depth{depth}.yaml --stop-after 1000 --checkpoints /tmp/speed --logs /tmp/speed_logs
"""),
    markdown("## 4. Train the depth models (3 depths x 3 seeds)\n\n"
             "Two streams share the GPU: the 1- and 2-layer models run in the background and write their "
             "progress to `depth12_output.txt` on Drive, and the 8-layer models run in the cell below it."),
    code("""
!nohup python -u -m src.train --config configs/mixed_depth1.yaml configs/mixed_depth2.yaml --seed 0 1 2 --checkpoints {DRIVE}/checkpoints --logs {DRIVE}/logs > {DRIVE}/depth12_output.txt 2>&1 &
"""),
    code("""
!python -u -m src.train --config configs/mixed_depth8.yaml --seed 0 1 2 --checkpoints {DRIVE}/checkpoints --logs {DRIVE}/logs; tail -n 3 {DRIVE}/depth12_output.txt
"""),
    markdown("## 5. What is saved on Drive"),
    code("""
!ls -la {DRIVE}/checkpoints/* {DRIVE}/logs
"""),
    markdown("## 6. Size test (8 layers, seed 0)\n\n"
             "Is the 8-layer model held back by its size or by its training time? Three more models: twice "
             "the parameters (`wide`), twice the training steps (`long`), and both. The first two run in the "
             "background and write to `size_*_output.txt` on Drive."),
    code("""
!nohup python -u -m src.train --config configs/mixed_depth8_wide.yaml --checkpoints {DRIVE}/checkpoints --logs {DRIVE}/logs > {DRIVE}/size_wide_output.txt 2>&1 &
!nohup python -u -m src.train --config configs/mixed_depth8_long.yaml --checkpoints {DRIVE}/checkpoints --logs {DRIVE}/logs > {DRIVE}/size_long_output.txt 2>&1 &
"""),
    code("""
!python -u -m src.train --config configs/mixed_depth8_wide_long.yaml --checkpoints {DRIVE}/checkpoints --logs {DRIVE}/logs; tail -n 2 {DRIVE}/size_wide_output.txt {DRIVE}/size_long_output.txt
"""),
    markdown("## 7. Evaluate on validation prompts\n\n"
             "Needs the models in `checkpoints/` on Drive: the 9 depth models from step 4, the size-test "
             "models from step 6 and the 12 core "
             "models (`clean`, `random`, `coord`, `mixed`, seeds 0-2). Tables and figures are copied to "
             "`results/` on Drive."),
    code("""
!mkdir -p checkpoints && cp -r {DRIVE}/checkpoints/* checkpoints/ && ls checkpoints/*/final.pt | wc -l
!python -u -m src.baseline_table 2>&1 | tail -n 30
!python -u -m src.evaluate && python -u -m src.influence && python -u -m src.plots
!mkdir -p {DRIVE}/results && cp -r results/val results/baseline_settings.json results/baseline_table_val.csv {DRIVE}/results/
"""),
]


def main():
    cells = json.loads(json.dumps(CELLS).replace("@@CODE@@", packed_code()))
    notebook = {"nbformat": 4, "nbformat_minor": 0, "cells": cells,
                "metadata": {"accelerator": "GPU", "colab": {"gpuType": "T4", "provenance": []},
                             "kernelspec": {"name": "python3", "display_name": "Python 3"}}}
    out = ROOT / "notebooks" / "colab.ipynb"
    out.write_text(json.dumps(notebook, indent=1), encoding="utf-8")
    print(f"wrote {out} ({out.stat().st_size / 1e6:.2f} MB)")


if __name__ == "__main__":
    main()
