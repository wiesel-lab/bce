"""The bias constrained estimation (BCE) loss, Eq. (9) of the paper.

    L = lamda_mse * MSE + lamda_bias * BIAS^2

Each of the N parameters y in a batch comes with M independent observations.
The bias term averages the errors of the M observations *before* squaring.
EMMSE is (lamda_mse, lamda_bias) = (1, 0). BCE with the paper's lambda = 1000
is (0.001, 1), the same objective up to an overall scale.
"""
import torch


def bce_loss(y_hat, y, lamda_mse, lamda_bias):
    """y_hat: [N, M, dim] estimates; y: [N, 1, dim] true parameters.
    Returns (loss, mse, squared bias)."""
    mse = torch.mean(torch.mean((y_hat - y) ** 2, 1))
    bias = torch.mean(torch.mean(y_hat - y, 1) ** 2)
    return lamda_mse * mse + lamda_bias * bias, mse, bias
