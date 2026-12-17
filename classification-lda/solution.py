import numpy as np


def lda_fit(X: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, float]:
    """
    Returns (w, b) for the linear discriminant boundary, computed from
    per-class means, one shared (pooled) covariance matrix, and class priors.
    """
    # TODO: Split X by class, compute each class's mean and the pooled
    # (shared) covariance, then derive w and b from Theory's formulas.
    X0, X1 = X[y==0], X[y==1]
    mu0, mu1 = X0.mean(axis=0), X1.mean(axis=0)
    n0, n1 = len(X0), len(X1)
    n = n0 + n1
    cov0 = (X0 - mu0).T @ (X0 - mu0)
    cov1 = (X1 - mu1).T @ (X1 - mu1)
    S = (cov0 + cov1) / (n-2)
    S_inv = np.linalg.inv(S)
    w = S_inv @ (mu1 - mu0)
    prior0 = (n0/n)
    prior1 = (n1/n)
    b = (-0.5*mu1 @ S_inv @ mu1) + 0.5 * (mu0 @ S_inv @ mu0) + np.log(prior1/prior0)

    return w, b
