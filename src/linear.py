"""Linear BCE (Section IV): closed-form linear estimators of y from
x = H y + noise when the covariance of y is estimated from N samples.
"""
import numpy as np


def sample_second_moment(Sigma_y, N):
    d = Sigma_y.shape[0]
    y = np.random.multivariate_normal(mean=np.zeros(d), cov=Sigma_y, size=(N))
    return y.T @ y / N


def linear_bce(H, Sigma_n, Sigma_y_hat, lamda):
    """BCE divides the prior by (lamda + 1). lamda = 0 is the LMMSE estimator,
    lamda -> infinity is weighted least squares."""
    Sn_inv = np.linalg.inv(Sigma_n)
    return np.linalg.inv(H.T @ Sn_inv @ H + 1 / (lamda + 1) * np.linalg.inv(Sigma_y_hat)) @ H.T @ Sn_inv


def linear_ridge(H, Sigma_n, Sigma_y_hat, lamda):
    Sn_inv = np.linalg.inv(Sigma_n + lamda * np.eye(H.shape[0]))
    return np.linalg.inv(H.T @ Sn_inv @ H + np.linalg.inv(Sigma_y_hat)) @ H.T @ Sn_inv


def linear_mse(A, H, Sigma_n, Sigma_y):
    """True MSE of the linear estimator A x."""
    E = A @ H - np.eye(H.shape[1])
    return np.trace(E @ Sigma_y @ E.T) + np.trace(A @ Sigma_n @ A.T)
