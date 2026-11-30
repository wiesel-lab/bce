"""Trains the sparse covariance estimation network of Figure 2.

Usage:
    python experiments/train_sparse_covariance.py --loss {BCE,EMMSE} [--iters 1000000] [--resume-from ITER]

Checkpoints are saved to results/sparse_covariance/checkpoints/ every 10,000
iterations. Figure 2 uses iteration 700,000.
"""
import argparse

import numpy as np
import torch

from common import LAMDAS, checkpoint
from src.losses import bce_loss
from src.sparse_covariance import Net, crb, generate_data

SEED, VAL_SEED = 0, 1
N, M = 1, 20  # covariances per batch, samples per covariance
N_VAL, M_VAL = 100, 20
LR = 0.0001
LOG_INTERVAL = 1000


def make_optimizer(model):
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    return optimizer, torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, "min", patience=20, factor=0.5)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--loss", choices=list(LAMDAS), required=True)
    parser.add_argument("--iters", type=int, default=1000000)
    parser.add_argument("--resume-from", type=int, default=-1)
    args = parser.parse_args()
    lamda_mse, lamda_bias = LAMDAS[args.loss]

    np.random.seed(SEED)
    torch.random.manual_seed(SEED)
    model = Net()
    optimizer, scheduler = make_optimizer(model)

    X_val, Y_val, y_val = generate_data(M_VAL, N_VAL, seed=VAL_SEED)
    print(f"mean CRB on the validation set: {np.mean(crb(y_val)):.6f}")

    last_checkpoint = None
    if args.resume_from > 0:
        last_checkpoint = checkpoint("sparse_covariance", args.loss, args.resume_from)
        model.load_state_dict(torch.load(last_checkpoint))

    for it in range(args.resume_from, args.iters):
        optimizer.zero_grad()
        X, Y, _ = generate_data(M, N)
        loss, _, _ = bce_loss(model.estimate(X), Y, lamda_mse, lamda_bias)
        loss.backward()
        optimizer.step()

        if it % LOG_INTERVAL == 0:
            with torch.no_grad():
                val_loss, val_mse, val_bias = bce_loss(model.estimate(X_val), Y_val, lamda_mse, lamda_bias)
            print(f"[{args.loss}] iter {it}  loss {loss.item():.6f}  val loss {val_loss.item():.6f}  "
                  f"val mse {val_mse.item():.6f}  val bias^2 {val_bias.item():.6f}", flush=True)
            scheduler.step(val_loss.item())
            if np.isnan(loss.item()):  # restart from the last checkpoint
                model = Net()
                model.load_state_dict(torch.load(last_checkpoint))
                optimizer, scheduler = make_optimizer(model)
                print(f"loaded model from {last_checkpoint}")

        if it % (LOG_INTERVAL * 10) == 0:
            last_checkpoint = checkpoint("sparse_covariance", args.loss, it)
            torch.save(model.state_dict(), last_checkpoint)


if __name__ == "__main__":
    main()
