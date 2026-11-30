"""Linear BCE as a regularizer: MSE of BCE, EMMSE and ridge as a function of
the number of samples used to estimate the prior covariance (Section IV
estimators; Figure 3 of arXiv version 2 of the paper).

Usage:
    python experiments/linear_regularization.py [--repeats 500]

Output is saved to results/linear_regularization.png
"""
import argparse

import matplotlib.pyplot as plt
import numpy as np

from common import RESULTS, ROOT
from src.linear import linear_bce, linear_mse, linear_ridge, sample_second_moment

n = d = 20
SIGMA_Y = 10
SAMPLES = np.arange(20, 80, 1)
BCE_LAMDAS = np.linspace(0, 10, 100)
RIDGE_LAMDAS = np.linspace(-0.012, 0.002, 100)


def make_problem():
    np.random.seed(0)
    root = np.random.randn(n, n) / n
    Sigma_n = root.T @ root
    root_y = np.random.randn(d, d) / d
    diag = np.eye(d)
    for i in range(5):
        diag[i, i] = 0.01 / SIGMA_Y ** 2
    Sigma_y = root_y.T @ diag @ root_y * SIGMA_Y ** 2
    np.random.randn(2 * d, d)  # unused draw, keeps H identical to the original release
    H = np.random.randn(n, d)
    return H, Sigma_n, Sigma_y


def average_mse(estimator, lamdas, N, repeats, problem):
    H, Sigma_n, Sigma_y = problem
    mse = np.zeros(len(lamdas))
    np.random.seed(0)
    for _ in range(repeats):
        Sigma_y_hat = sample_second_moment(Sigma_y, N)
        for j, lamda in enumerate(lamdas):
            mse[j] += linear_mse(estimator(H, Sigma_n, Sigma_y_hat, lamda), H, Sigma_n, Sigma_y) / repeats
    return mse


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--repeats", type=int, default=500)
    args = parser.parse_args()
    problem = make_problem()

    curves = {"BCE": [], "EMMSE": [], "Ridge": []}
    for N in SAMPLES:
        mse = average_mse(linear_bce, BCE_LAMDAS, N, args.repeats, problem)
        curves["BCE"].append(np.min(mse))
        curves["EMMSE"].append(mse[0])  # lamda = 0
        curves["Ridge"].append(np.min(average_mse(linear_ridge, RIDGE_LAMDAS, N, args.repeats, problem)))
        print(f"N={N}  " + "  ".join(f"{name} {c[-1]:.4f}" for name, c in curves.items()), flush=True)

    fig, ax = plt.subplots(1, 1, figsize=(5, 4), constrained_layout=True)
    for name, curve in curves.items():
        ax.plot(SAMPLES, curve, label=name)
    ax.set_xlabel("# of samples")
    ax.set_ylabel("MSE")
    ax.legend()
    fig.savefig(RESULTS / "linear_regularization.png", dpi=200)
    np.savez(RESULTS / "linear_regularization.npz", samples=SAMPLES, **curves)
    print(f"Saved {(RESULTS / 'linear_regularization.png').relative_to(ROOT)}")


if __name__ == "__main__":
    main()
