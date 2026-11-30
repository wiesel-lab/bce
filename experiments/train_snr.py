"""Trains the SNR estimation network of Figure 1.

Usage:
    python experiments/train_snr.py --loss {BCE,EMMSE} [--iters 300000]

Checkpoints are saved to results/snr/checkpoints/ every 10,000 iterations.
"""
import argparse

import numpy as np
import torch

from common import LAMDAS, checkpoint
from src.losses import bce_loss
from src.snr import SNR_MAX, SNR_MIN, Net, generate_data

SEED = 0
N, M = 10, 100  # SNRs per batch, samples per SNR
N_VAL, M_VAL, GRID_VAL = 100, 1000, 10
LR = 0.00002
MILESTONES, GAMMA = [40000], 0.1
LOG_INTERVAL = 1000


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--loss", choices=list(LAMDAS), required=True)
    parser.add_argument("--iters", type=int, default=300000)
    args = parser.parse_args()
    lamda_mse, lamda_bias = LAMDAS[args.loss]

    np.random.seed(SEED)
    torch.random.manual_seed(SEED)
    model = Net()
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer, milestones=MILESTONES, gamma=GAMMA)

    X_val, Y_val = generate_data(M_VAL, batch_size=N_VAL)
    grid = np.linspace(SNR_MIN, SNR_MAX, GRID_VAL)
    X_grid, Y_grid = generate_data(M_VAL, snrs=grid, seed=SEED, only_snr_change=True)

    for it in range(args.iters):
        optimizer.zero_grad()
        X, Y = generate_data(M, batch_size=N)
        loss, _, _ = bce_loss(model.estimate(X), Y, lamda_mse, lamda_bias)
        loss.backward()
        optimizer.step()
        scheduler.step()
        if it % LOG_INTERVAL == 0:
            with torch.no_grad():
                val_loss, val_mse, val_bias = bce_loss(model.estimate(X_val), Y_val, lamda_mse, lamda_bias)
            print(f"[{args.loss}] iter {it}  loss {loss.item():.4f}  val loss {val_loss.item():.4f}  "
                  f"val mse {val_mse.item():.4f}  val bias^2 {val_bias.item():.4f}", flush=True)
        if it % (LOG_INTERVAL * 10) == 0:
            with torch.no_grad():
                rmse = torch.sqrt(torch.mean((Y_grid - model.estimate(X_grid)) ** 2, 1)).reshape(-1)
            print(f"[{args.loss}] iter {it}  RMSE at SNR {grid[0]:.0f}: {rmse[0].item():.4f}, "
                  f"at SNR {grid[-1]:.0f}: {rmse[-1].item():.4f}", flush=True)
            torch.save(model.state_dict(), checkpoint("snr", args.loss, it))


if __name__ == "__main__":
    main()
