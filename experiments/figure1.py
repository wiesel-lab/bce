"""Reproduces Figure 1 of the paper: MSE, bias and inverse-SNR error of SNR
estimation as a function of the SNR, for BCE, EMMSE and the MLE.

Usage:
    python experiments/figure1.py [--checkpoint 200000]

Requires train_snr.py for both losses. Output is saved to results/figure1.png
"""
import argparse

import matplotlib.pyplot as plt
import numpy as np
import torch

from common import RESULTS, ROOT, checkpoint
from src.snr import SNR_MAX, SNR_MIN, Net, generate_data, mle_em

SEED = 0
M, GRID_SIZE = 100, 100
COLORS = {"BCE": "tab:blue", "MLE": "green", "EMMSE": "orange"}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", type=int, default=200000)
    args = parser.parse_args()

    np.random.seed(SEED)
    torch.random.manual_seed(SEED)
    snrs = np.linspace(SNR_MIN, SNR_MAX, GRID_SIZE)
    X, Y = generate_data(M, snrs=snrs, seed=SEED, only_snr_change=True)

    estimates = {}
    for name in ("BCE", "MLE", "EMMSE"):
        if name == "MLE":
            estimates[name] = mle_em(X)
            continue
        model = Net()
        model.load_state_dict(torch.load(checkpoint("snr", name, args.checkpoint)))
        with torch.no_grad():
            estimates[name] = model.estimate(X)

    snr_db = 10.0 * np.log10(snrs)
    curves = {}
    fig, ax = plt.subplots(1, 3, figsize=(15, 4), constrained_layout=True)
    for name, Y_hat in estimates.items():
        mse = torch.sqrt(torch.mean((Y - Y_hat) ** 2, 1)) ** 2
        bias = torch.mean(Y - Y_hat, 1)
        inverse = torch.sqrt(torch.mean((1 / Y - 1 / Y_hat) ** 2, 1))
        curves[name] = (mse, bias, inverse)
        ax[0].semilogy(snr_db, mse, label=name, color=COLORS[name])
        ax[1].plot(snr_db, bias, label=name, color=COLORS[name])
        ax[2].semilogy(snr_db, inverse, label=name, color=COLORS[name])
        print(f"{name:<6} mean MSE {mse.mean().item():9.4f}   mean squared bias {(bias ** 2).mean().item():9.4f}")
    for axis, ylabel, title in zip(ax, ("MSE", "Bias", "MSE"), ("MSE of SNR estimation", "Bias of SNR estimation",
                                                               "MSE of 1/SNR estimation")):
        axis.set_xlabel("SNR [db]")
        axis.set_ylabel(ylabel)
        axis.set_title(f"{title} as a function of the SNR")
        axis.legend()
    fig.savefig(RESULTS / "figure1.png", dpi=200)
    np.savez(RESULTS / "snr" / "figure1.npz", snrs=snrs,
             **{f"{name}_{key}": c.numpy() for name, cs in curves.items() for key, c in zip(("mse", "bias", "inverse"), cs)})
    print(f"Saved {(RESULTS / 'figure1.png').relative_to(ROOT)}")


if __name__ == "__main__":
    main()
