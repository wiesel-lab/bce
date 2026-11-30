"""SNR estimation (Section VI-A): x_l = a_l h + w_l with unknown binary symbols
a_l, unknown h and unknown noise variance; the parameter is y = h^2 / sigma^2.
"""
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

Q = 50  # observations per sample
SNR_MIN, SNR_MAX = 2, 50
H_MAX = 10
HIDDEN_SIZE = 50


def generate_data(M, batch_size=None, snrs=None, seed=None, only_snr_change=False, device="cpu"):
    """M samples for each SNR. The SNRs are uniform on [SNR_MIN, SNR_MAX], or
    given by `snrs`. With `only_snr_change` the symbols, the noise and h are
    shared by all SNRs, which gives smooth curves as a function of the SNR.
    Returns X [batch_size, M, Q], normalized by its second moment, and
    Y [batch_size, 1, 1]."""
    if seed is not None:
        np.random.seed(seed)

    if snrs is None:
        unif = (torch.rand(batch_size).float().to(device) - 0.5) * 2
        snr = unif * (SNR_MAX - SNR_MIN) / 2 + (SNR_MIN + SNR_MAX) / 2
    else:
        batch_size = len(snrs)
        snr = torch.from_numpy(snrs).float().to(device)

    Y = snr.reshape(-1, 1, 1)
    if only_snr_change:
        h = (torch.ones([batch_size, 1, 1]) * torch.rand(1) * H_MAX).float().to(device)
        sigma = h / torch.sqrt(Y)
        a = torch.tile(torch.from_numpy(np.random.choice([-1, 1], (1, M, Q))).float().to(device), [batch_size, 1, 1])
        noise = sigma * torch.tile(torch.randn(1, M, Q).float(), [batch_size, 1, 1]).to(device)
    else:
        h = ((torch.rand(batch_size, 1, 1) + 0.1) * H_MAX).float().to(device)
        sigma = h / torch.sqrt(Y)
        a = torch.from_numpy(np.random.choice([-1, 1], (batch_size, M, Q))).float().to(device)
        noise = sigma * torch.randn(batch_size, M, Q).float().to(device)
    X = h * a + noise
    X = X / torch.sqrt(torch.mean(X ** 2, 2).reshape(batch_size, M, 1))
    return X, Y


class Net(nn.Module):
    """One hidden layer on hand-crafted moments of the normalized input."""

    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(6, HIDDEN_SIZE, bias=True)
        self.fc2 = nn.Linear(HIDDEN_SIZE, 1, bias=True)

    def forward(self, x):
        m2 = 1
        m4 = torch.mean(x ** 4, 1).reshape(-1, 1)
        m4_inv = 1 / m4
        m4_sqrt = torch.sqrt(m4)
        m4_sqrt_inv = torch.sqrt(m4_inv)
        m6 = torch.mean(x ** 6, 1).reshape(-1, 1)
        m1 = torch.mean(torch.abs(x), 1).reshape(-1, 1)
        root = 0.5 * torch.sqrt(torch.abs(6 * m2 ** 2 - 2 * m4))
        x = torch.cat([m4, m6, m1, m4_sqrt, m4_sqrt_inv, root / (m2 - root)], dim=1)
        return self.fc2(F.relu(self.fc1(x)))

    def estimate(self, X):
        """[N, M, Q] -> [N, M, 1]."""
        return self(X.reshape(-1, Q)).reshape(X.shape[0], X.shape[1], 1)


def mle_em(X, iters=10):
    """Maximum likelihood by EM, with the bias correction of the paper's baseline."""
    N, M = X.shape[0], X.shape[1]
    a = torch.sign(X)
    h = torch.mean(a * X, 2)
    var = torch.mean((X - h.reshape(N, M, 1) * a) ** 2, 2)
    for _ in range(iters):
        a = torch.tanh(X * h.reshape(N, -1, 1) / var.reshape(N, -1, 1))
        h = torch.mean(a * X, 2)
        var = torch.mean((X ** 2) - h.reshape(N, M, 1) ** 2, 2)
    y_hat = h ** 2 / var * (Q - 3) / Q - 1 / Q
    return y_hat.reshape(N, M, 1)
