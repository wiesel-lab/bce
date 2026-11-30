"""Paths shared by the experiment scripts."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

DATA = ROOT / "data"
RESULTS = ROOT / "results"
RESULTS.mkdir(exist_ok=True)

# (lamda_mse, lamda_bias) of the two losses
LAMDAS = {"EMMSE": (1.0, 0.0), "BCE": (0.001, 1.0)}


def checkpoint(experiment, loss, iteration):
    path = RESULTS / experiment / "checkpoints" / f"{loss}_{iteration}.pt"
    path.parent.mkdir(parents=True, exist_ok=True)
    return path
