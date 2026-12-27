"""Krylov wavefunctions, Krylov probability and Krylov complexity."""

from __future__ import annotations

import numpy as np
from scipy.sparse.linalg import expm_multiply

from .bilanczos import BiLanczosResult


def krylov_dynamics(res: BiLanczosResult, times: np.ndarray):
    """
    phi(t) = exp(i T t) e_0 in the bi-orthogonal Krylov basis, where
    O(t) = sum_n phi_n(t) |p_n>> (the phase i^n of eq. 2.4 drops out of |phi_n|).

    Returns phi (len(times) x K), total probability P(t) = sum |phi_n|^2 and
    Krylov complexity K(t) = sum n |phi_n|^2  (eqs. 2.14-2.15 of the paper).
    """
    times = np.asarray(times, dtype=float)
    T = res.tridiagonal()
    e0 = np.zeros(res.K, dtype=complex)
    e0[0] = 1.0
    if np.allclose(np.diff(times), times[1] - times[0]) and len(times) > 1:
        phi = expm_multiply(1j * T, e0, start=times[0], stop=times[-1],
                            num=len(times), endpoint=True)
    else:
        phi = np.array([expm_multiply(1j * t * T, e0) for t in times])
    with np.errstate(over="ignore", invalid="ignore"):
        w = np.abs(phi) ** 2
        n = np.arange(res.K)
        return phi, w.sum(axis=1), w @ n



def truncate(res: BiLanczosResult, n: int) -> BiLanczosResult:
    """The first n Lanczos coefficients of `res` as a new result (no bases)."""
    n = min(n, res.K)
    return BiLanczosResult(a=res.a[:n].copy(), b=res.b[: n - 1].copy(),
                           c=res.c[: n - 1].copy(), K=n, stop_reason="truncated",
                           biorth_loss=res.biorth_loss[:n].copy(),
                           info={"truncated_from": res.K})


def reliability_time(res: BiLanczosResult, n_star, times, tol: float = 1e-3):
    """
    Time up to which K(t) and P_K(t) computed from `res` can be trusted, given
    a reliability horizon n_star (e.g. from sensitivity_horizon).

    The Krylov wavefunction spreads along the chain; while its relative weight
    on sites n >= n_star,
        W(t) = sum_{n >= n*} |phi_n(t)|^2 / sum_n |phi_n(t)|^2 ,
    stays below `tol`, the unreliable part of the chain does not affect the
    dynamics.  Returns (t_K, W): t_K is the first time with W > tol (np.inf if
    never on the grid, or if n_star is None).
    """
    times = np.asarray(times, dtype=float)
    if n_star is None or n_star >= res.K:
        return np.inf, np.zeros_like(times)
    phi, _, _ = krylov_dynamics(res, times)
    with np.errstate(over="ignore", invalid="ignore"):
        w = np.abs(phi) ** 2
        W = w[:, n_star:].sum(axis=1) / w.sum(axis=1)
    W = np.where(np.isfinite(W), W, 1.0)
    bad = W > tol
    return (float(times[np.argmax(bad)]) if bad.any() else np.inf), W


def normalized_complexity(res: BiLanczosResult, times: np.ndarray):
    """K(t) / P_K(t) = sum n |phi_n|^2 / sum |phi_n|^2, the normalised Krylov
    complexity of Bhattacharya et al. (2023), eq. (2.16)."""
    _, P, K = krylov_dynamics(res, times)
    return K / P
