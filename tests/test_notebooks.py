"""Execute the walkthrough notebooks on a small synthetic log."""

import json
from pathlib import Path

import matplotlib
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
NOTEBOOKS = sorted(
    path
    for path in (REPO_ROOT / "notebooks").glob("*.ipynb")
    if not path.name.startswith("00_")
)
# The modelling notebook needs enough frauds in each fold to rank and calibrate
SYNTHETIC_ROWS = {"02_modeling_walkthrough.ipynb": 60_000}


def code_cells(path: Path) -> list[str]:
    notebook = json.loads(path.read_text())
    return [
        "".join(cell["source"])
        for cell in notebook["cells"]
        if cell["cell_type"] == "code"
    ]


@pytest.mark.parametrize("path", NOTEBOOKS, ids=lambda p: p.name)
def test_notebook_is_clean(path: Path) -> None:
    notebook = json.loads(path.read_text())
    for cell in notebook["cells"]:
        if cell["cell_type"] == "code":
            assert cell["outputs"] == []
            assert cell["execution_count"] is None


@pytest.mark.parametrize("path", NOTEBOOKS, ids=lambda p: p.name)
def test_notebook_runs_on_synthetic_data(path: Path, monkeypatch) -> None:
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    monkeypatch.chdir(REPO_ROOT)
    rows = SYNTHETIC_ROWS.get(path.name, 20_000)
    monkeypatch.setenv("FRAUD_DETECTION_SYNTHETIC_ROWS", str(rows))
    namespace: dict[str, object] = {"__name__": "__notebook__"}
    try:
        for i, source in enumerate(code_cells(path)):
            exec(compile(source, f"{path.name}[{i}]", "exec"), namespace)
    finally:
        plt.close("all")
    assert namespace["SYNTHETIC"] is True
