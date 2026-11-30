"""Reproduces Figure 2 of the paper: MSE of sparse covariance estimation for
BCE and EMMSE against the Cramer-Rao bound, ordered by the bound, when the test
parameters follow (a) the training distribution and (b) a different one.

Usage:
    python experiments/figure2.py [--checkpoint 700000]

Requires train_sparse_covariance.py for both losses. The NORM baseline of the
paper is not part of this release. Output is saved to results/figure2.png
"""
import argparse

import matplotlib.pyplot as plt
import numpy as np
import torch

from common import RESULTS, ROOT, checkpoint
from src.sparse_covariance import Net, crb, generate_data

SEED = 1
N, M = 100, 500
PANELS = [("(a)", 0, 1), ("(b)", 0, 0.4)]  # title, range of y


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", type=int, default=700000)
    args = parser.parse_args()

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.5), constrained_layout=True)
    for ax, (title, low, high) in zip(axes, PANELS):
        X, Y, y = generate_data(M, N, low=low, high=high, seed=SEED)
        bound = crb(y)
        order = np.argsort(bound)
        print(f"{title} y in [{low}, {high}]  mean CRB {np.mean(bound):.6f}")
        for name in ("BCE", "EMMSE"):
            model = Net()
            model.load_state_dict(torch.load(checkpoint("sparse_covariance", name, args.checkpoint)))
            with torch.no_grad():
                Y_hat = model.estimate(X)
            mse = torch.mean(torch.mean((Y_hat - Y) ** 2, 1), 1).numpy()
            bias = torch.mean(torch.mean(Y_hat - Y, 1) ** 2).item()
            print(f"    {name:<6} mean MSE {mse.mean():.6f}   mean squared bias {bias:.6f}")
            ax.semilogy(mse[order], ".", label=name)
        ax.semilogy(bound[order], ".", label="CRB")
        ax.legend(loc=4)
        ax.set_ylabel("MSE")
        ax.set_xticks([])
        ax.set_title(title, y=0.95, pad=-12, x=0.05, size=16)
    fig.savefig(RESULTS / "figure2.png", dpi=200)
    print(f"Saved {(RESULTS / 'figure2.png').relative_to(ROOT)}")


if __name__ == "__main__":
    main()
