"""Structural and syntax verification for all project Jupyter notebooks."""

from __future__ import annotations

import ast
import json
from pathlib import Path

NOTEBOOK_NAMES = (
    "Notebook_1_RAG.ipynb",
    "Notebook_2_Agentic.ipynb",
    "Notebook_3_Evaluation.ipynb",
)


def test_notebooks_are_clean_valid_python_and_json():
    for nb_name in NOTEBOOK_NAMES:
        path = Path("notebooks") / nb_name
        assert path.exists()
        raw = path.read_text(encoding="utf-8")
        data = json.loads(raw)

        assert "widgets" not in data.get("metadata", {})
        assert "accelerator" not in data.get("metadata", {})
        assert "/content/drive" not in raw
        assert "gradio.live" not in raw

        for idx, cell in enumerate(data["cells"]):
            if cell["cell_type"] == "code":
                ast.parse("".join(cell["source"]), filename=f"{nb_name}#cell{idx}")
