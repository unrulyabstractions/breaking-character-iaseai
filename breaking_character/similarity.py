"""Two global similarity metrics between a baseline cloud and a fine-tuned cloud (Figure 12; Aneja et al., 2026).

Both compare the same roles in the same order. Both work on the (roles, roles) side of the problem,
so the cost does not grow with the hidden size.
"""
import numpy as np


def linear_cka(X, Y):
    """Linear centred kernel alignment of two (roles, hidden) clouds: 1 for clouds equal up to rotation and scale."""
    K, L = _centred(X) @ _centred(X).T, _centred(Y) @ _centred(Y).T
    return float((K * L).sum() / np.sqrt((K * K).sum() * (L * L).sum()))


def procrustes_disparity(X, Y):
    """The Procrustes disparity of two (roles, hidden) clouds, 0 for clouds equal up to rotation and scale.

    Every role vector is first scaled to unit length. Each cloud is then centred and scaled to unit
    Frobenius norm, and the disparity is the squared residual after the best rotation and scaling,
    1 - (sum of singular values of X'Y)^2, as scipy.spatial.procrustes computes it.
    """
    A, B = (_centred(_unit_rows(M)) for M in (X, Y))
    A, B = A / np.linalg.norm(A), B / np.linalg.norm(B)
    # X'Y is (hidden, hidden); its singular values are those of Ra Rb', where A' = Qa Ra and B' = Qb Rb.
    Ra, Rb = np.linalg.qr(A.T, mode="r"), np.linalg.qr(B.T, mode="r")
    return float(1.0 - np.linalg.svd(Ra @ Rb.T, compute_uv=False).sum() ** 2)


def _centred(X):
    X = np.asarray(X, float)
    return X - X.mean(axis=0)


def _unit_rows(X):
    X = np.asarray(X, float)
    return X / np.linalg.norm(X, axis=1, keepdims=True)
