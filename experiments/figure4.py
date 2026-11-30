"""Reproduces Figure 4 of the paper: accuracy against the number of test-time
augmentation crops, mean and standard deviation over training checkpoints.

Usage:
    python experiments/figure4.py

Requires evaluate_cifar_student.py. Output is saved to results/figure4.png
"""
import matplotlib.pyplot as plt
import pandas as pd

from common import RESULTS, ROOT


def main():
    table = pd.read_csv(RESULTS / "cifar10" / "accuracy.csv")
    fig, ax = plt.subplots(1, 1, figsize=(5, 4), constrained_layout=True)
    for loss in ("BCE", "EMMSE"):
        groups = table[table.loss == loss].groupby("num_crops").accuracy
        mean, std = groups.mean(), groups.std(ddof=0)
        ax.errorbar(mean.index, mean, std, label=loss)
    ax.set_xlabel("number of test-time augmentation crops")
    ax.set_ylabel("accuracy")
    ax.set_xticks(sorted(table.num_crops.unique()))
    ax.legend()
    fig.savefig(RESULTS / "figure4.png", dpi=200)
    print(f"Saved {(RESULTS / 'figure4.png').relative_to(ROOT)}")


if __name__ == "__main__":
    main()
