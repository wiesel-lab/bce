"""Sparse covariance estimation (Section VI-B): x ~ N(0, Sigma) with the
covariance of Eq. (21), Sigma = I + sum_k y_k B_k with 0 <= y_k <= 1.
"""
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

n = 200  # observations per sample
d = 5
OFF_DIAGONAL = [(0, 3), (1, 2), (3, 4), (2, 4)]
NUM_COV = d + len(OFF_DIAGONAL)

LAYERS = 50
HIDDEN_SIZE = 100
V_SIZE = 50


def basis():
    """The matrices B_k: one per diagonal entry, one per off-diagonal pair."""
    matrices = []
    for i in range(d):
        B = np.zeros([d, d])
        B[i, i] = 1
        matrices.append(B)
    for i, j in OFF_DIAGONAL:
        B = np.zeros([d, d])
        B[i, j] = B[j, i] = 0.5
        matrices.append(B)
    return matrices


COVS = basis()
COVS_TORCH = [torch.from_numpy(B).float().reshape(d * d) for B in COVS]


def covariance(y):
    """[N, NUM_COV] -> [N, 1, d, d]."""
    y = y.reshape(-1, NUM_COV, 1, 1, 1)
    cov = 0
    for k in range(NUM_COV):
        cov = cov + y[:, k] * COVS[k]
    return cov + np.eye(d)


def generate_data(M, batch_size, low=0, high=1, seed=None):
    """M samples of n observations for each of batch_size covariances with
    y_k ~ U(low, high). Returns X [batch_size, M, n, d], the vectorized
    covariances Y [batch_size, 1, d*d], and y [batch_size, NUM_COV]."""
    if seed is not None:
        np.random.seed(seed)
    y = np.random.uniform(low=low, high=high, size=(batch_size, NUM_COV))
    cov = covariance(y)
    X = np.array([np.random.multivariate_normal(np.zeros(d), cov[i, 0], (M, n)) for i in range(batch_size)])
    X = torch.from_numpy(X).float()
    Y = torch.from_numpy(cov.reshape(batch_size, 1, d * d)).float()
    return X, Y, y


class Net(nn.Module):
    """Unrolled network: LAYERS residual updates of the coefficients y, each
    from the current covariance estimate and a hidden state v. The input of
    the first layer is the sample covariance."""

    def __init__(self):
        super().__init__()
        fc1, fc2v, fc2a = [], [], []
        for _ in range(LAYERS):
            fc1.append(nn.Linear(d * d + V_SIZE, HIDDEN_SIZE, bias=True))
            fc2v.append(nn.Linear(HIDDEN_SIZE, V_SIZE, bias=True))
            fc2a.append(nn.Linear(HIDDEN_SIZE, NUM_COV, bias=True))
        self.fc1 = nn.ModuleList(fc1)
        self.fc2v = nn.ModuleList(fc2v)
        self.fc2a = nn.ModuleList(fc2a)

    def forward(self, x):
        batch = x.shape[0]
        cov = (torch.swapaxes(x, 2, 1) @ x / n).reshape(-1, d * d)
        alpha = torch.ones(batch, NUM_COV).reshape(-1, NUM_COV, 1) / 2
        v = torch.zeros(batch, V_SIZE)
        for i in range(LAYERS):
            h = F.relu(self.fc1[i](torch.cat([v, cov], 1)))
            dv = self.fc2v[i](h)
            dalpha = self.fc2a[i](h)
            alpha = alpha + 0.1 * dalpha.reshape(-1, NUM_COV, 1)
            v = v + 0.1 * dv
            cov = 0
            for k in range(NUM_COV):
                cov = cov + alpha[:, k] * COVS_TORCH[k]
            cov = cov + torch.eye(d).reshape(-1, d * d)
        return cov

    def estimate(self, X, chunk=1000):
        """[N, M, n, d] -> [N, M, d*d], in chunks to bound the memory."""
        N, M = X.shape[0], X.shape[1]
        flat = X.reshape(N * M, n, d)
        out = torch.cat([self(flat[i:i + chunk]) for i in range(0, N * M, chunk)])
        return out.reshape(N, M, d * d)


def crb(y):
    """Cramer-Rao bound on the MSE per covariance entry, for each row of y."""
    batch = len(y)
    inv_cov = np.linalg.inv(covariance(y))
    fim = np.zeros([batch, NUM_COV, NUM_COV])
    for i in range(NUM_COV):
        for j in range(NUM_COV):
            fim[:, i, j] = 0.5 * np.squeeze(np.trace(inv_cov @ COVS[i] @ inv_cov @ COVS[j], axis1=2, axis2=3)) * n
    covs_mat = np.array([B.reshape(d * d) for B in COVS])
    bound = covs_mat.T[np.newaxis, :, :] @ np.linalg.inv(fim) @ covs_mat[np.newaxis, :, :]
    return np.trace(bound, axis1=1, axis2=2) / d ** 2
