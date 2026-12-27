"""Reliability diagnostics: exact Krylov dimension (small Hermitian cases),
structural support (symmetry sector), reliability horizon n*, and the
Krylov-probability versus physical-norm check."""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp

from .bilanczos import BiLanczosResult, bi_lanczos
from .dynamics import krylov_dynamics


def exact_krylov_dimension_hermitian(L: sp.spmatrix, v0: np.ndarray,
                                     weight_tol: float = 1e-20,
                                     degeneracy_tol: float = 1e-9) -> int:
    """Exact Krylov dimension for a Hermitian L (small systems only):
    number of DISTINCT eigenvalues of L on which v0 has non-zero weight.
    Used to detect 'Krylov escape' (Eckseler, Pieper, Schnack, PRE 112, 025302
    (2025)): in finite precision the recursion can leave the invariant
    subspace and keep producing O(1) coefficients past the true dimension."""
    w, V = np.linalg.eigh(L.toarray())
    ov = np.abs(V.conj().T @ (v0 / np.linalg.norm(v0))) ** 2
    ws = np.sort(w[ov > weight_tol])
    return int(1 + np.sum(np.diff(ws) > degeneracy_tol)) if ws.size else 0


def structural_support(L: sp.spmatrix, v0: np.ndarray, max_iter: int = 10_000) -> np.ndarray:
    """Boolean mask of the entries reachable from the support of v0 under
    repeated application of L and L^dag (sparsity pattern only).

    Exact zeros produced by symmetry sectors (e.g. Delta S^z != 0 when L
    conserves total S^z) are never filled by round-off in a sparse matvec or
    in a re-orthogonalisation against vectors with the same support, so the
    perturbation used to probe round-off sensitivity must live on this mask.
    """
    A = (abs(sp.csr_matrix(L)) + abs(sp.csr_matrix(L).conj().T)).astype(bool).astype(np.int8)
    mask = np.asarray(v0) != 0
    for _ in range(max_iter):
        new = mask | (A @ mask.astype(np.int8) > 0)
        if new.sum() == mask.sum():
            return new
        mask = new
    return mask


def sensitivity_horizon(L: sp.spmatrix, v0: np.ndarray, kmax: int | None = None,
                        delta: float = 1e-14, rtol: float = 1e-6, seed: int = 0,
                        reference: BiLanczosResult | None = None, **kwargs):
    """
    Reliability horizon n* of the Lanczos coefficients.

    The recursion is repeated from v0 + delta * xi, xi a random unit vector
    restricted to structural_support(L, v0), i.e. to the symmetry sector that
    round-off can actually populate.
    Coefficients that are determined by v0 change by O(delta * kappa) with a
    modest kappa; coefficients produced after the recursion has started to
    amplify noise (Krylov escape, near-invariant subspaces, non-normal
    growth) change by O(1).  n* is the first index where
        |a_n - a'_n| + ||c_n| - |c'_n||  >  rtol * (1 + |a_n| + |c_n|).
    Coefficients with n >= n* are not determined at working precision and
    should not be interpreted physically.

    delta defaults to 1e-14, i.e. a perturbation of the size of the round-off
    already present after a few steps, so the test asks exactly: "do
    round-off-sized changes of O(0) change c_n at the rtol level?".  Two
    regimes are distinguished by repeating with two deltas: if diff scales
    linearly with delta, c_n is merely ill-conditioned (amplification
    kappa_n = diff_n / delta, reported by the caller); if diff is O(1) and
    independent of delta, the recursion is amplifying noise (escape).

    Returns (n_star or None, diff array, reference result, perturbed result).
    """
    rng = np.random.default_rng(seed)
    xi = rng.normal(size=v0.size) + 1j * rng.normal(size=v0.size)
    xi[~structural_support(L, v0)] = 0.0   # stay in the symmetry sector of v0
    xi /= np.linalg.norm(xi)
    v0 = np.asarray(v0, dtype=complex)
    ref = reference if reference is not None else bi_lanczos(L, v0, kmax=kmax, **kwargs)
    per = bi_lanczos(L, v0 / np.linalg.norm(v0) + delta * xi, kmax=kmax, **kwargs)
    m = min(ref.K, per.K) - 1
    diff = (np.abs(ref.a[:m] - per.a[:m])
            + np.abs(np.abs(ref.c[:m]) - np.abs(per.c[:m])))
    scale = 1.0 + np.abs(ref.a[:m]) + np.abs(ref.c[:m])
    bad = diff > rtol * scale
    n_star = int(np.argmax(bad)) if bad.any() else None
    return n_star, diff, ref, per


def norm_reliability(res: BiLanczosResult, times: np.ndarray, rtol: float = 1e-2):
    """
    Compare the 'Krylov probability' P_K(t) = sum_n |phi_n(t)|^2 used in the
    literature (eq. 2.14 of Bhattacharya et al. 2023) with the physical norm
    (O(t)|O(t)) = | sum_n phi_n(t) p_n |^2.  The two coincide only while the
    bi-orthogonal basis is well conditioned.  Requires keep_basis=True.

    Returns (P_K, P_phys, t_star): t_star is the first time at which
    |P_K - P_phys| > rtol * P_phys (np.inf if never), i.e. the time beyond which
    P_K(t) and K(t) built on |phi_n|^2 should not be interpreted physically.
    Also returns per-pair condition numbers |p_n||q_n| via res.info['pair_cond'].
    """
    if res.P is None:
        raise ValueError("run bi_lanczos(..., keep_basis=True) first")
    phi, P_K, _ = krylov_dynamics(res, times)
    P_phys = np.linalg.norm(phi @ res.P, axis=1) ** 2
    bad = np.abs(P_K - P_phys) > rtol * P_phys
    t_star = float(np.asarray(times)[np.argmax(bad)]) if bad.any() else np.inf
    res.info["pair_cond"] = np.linalg.norm(res.P, axis=1) * np.linalg.norm(res.Q, axis=1)
    return P_K, P_phys, t_star



def forward_error_onset(res: BiLanczosResult, reference: BiLanczosResult,
                        rtol: float = 1e-6):
    """
    First index at which the coefficients of `res` differ from those of a
    more accurate `reference` run (e.g. bi_lanczos_dd) by more than
    rtol * (1 + |a_n| + |c_n|), with the same metric as sensitivity_horizon.

    This measures the actual error of a computation, whereas the reliability
    horizon n* measures its sensitivity to round-off-sized perturbations of
    the input.  The result is meaningful only below the reference's own
    horizon.  Returns (index or None, error array).
    """
    m = min(res.K, reference.K) - 1
    err = (np.abs(res.a[:m] - reference.a[:m])
           + np.abs(np.abs(res.c[:m]) - np.abs(reference.c[:m])))
    scale = 1.0 + np.abs(reference.a[:m]) + np.abs(reference.c[:m])
    bad = err > rtol * scale
    return (int(np.argmax(bad)) if bad.any() else None), err


def step_noise_horizon(L, v0, kmax=None, eps=2.0**-52, rtol=1e-6, seeds=(0, 1, 2),
                       reference: BiLanczosResult | None = None, **kwargs):
    """
    Horizon obtained by injecting round-off-sized noise at every step instead
    of once in the initial vector (stochastic-arithmetic model of accumulated
    round-off).  Returns the smallest horizon over the seeds, and all of them.
    """
    ref = reference if reference is not None else bi_lanczos(L, v0, kmax=kmax, **kwargs)
    out = []
    for s in seeds:
        per = bi_lanczos(L, v0, kmax=kmax, round_noise=eps, noise_seed=s, **kwargs)
        out.append(forward_error_onset(per, ref, rtol)[0])
    found = [n for n in out if n is not None]
    return (min(found) if found else None), out


def numerical_abscissa(L) -> float:
    """omega = largest eigenvalue of the Hermitian part of iL, so that
    ||exp(iLt)|| <= exp(omega t)."""
    G = 1j * sp.csr_matrix(L)
    S = (0.5 * (G + G.conj().T)).tocsr()
    if S.shape[0] < 400:
        return float(np.linalg.eigvalsh(S.toarray())[-1])
    if abs(S).max() < 1e-14:
        return 0.0
    off = S - sp.diags(S.diagonal())
    if off.nnz == 0 or abs(off).max() < 1e-14:
        return float(S.diagonal().real.max())
    from scipy.sparse.linalg import eigsh
    return float(eigsh(S, k=1, which="LA", return_eigenvectors=False)[0])


def operator_error_bound(L, res: BiLanczosResult, times: np.ndarray, omega=None):
    """
    A posteriori bound on || O(t) - sum_n phi_n(t) p_n ||.

    With the computed bases, R = L P - P T is evaluated explicitly.  Duhamel's
    formula gives, whatever the origin of R (truncation, loss of
    bi-orthogonality or round-off),
        e(t) = i int_0^t exp(iL(t-s)) R phi(s) ds,
        ||e(t)|| <= int_0^t exp(omega (t-s)) ||R phi(s)|| ds,
    with omega the numerical abscissa of iL (0 for the TFIM and XXZ models of
    the paper).  The integral uses the trapezoidal rule on `times`, which must
    be a uniform grid starting at 0.  Requires keep_basis=True.
    """
    if res.P is None:
        raise ValueError("run bi_lanczos(..., keep_basis=True) first")
    times = np.asarray(times, dtype=float)
    omega = numerical_abscissa(L) if omega is None else omega
    phi, _, _ = krylov_dynamics(res, times)
    R = (sp.csr_matrix(L) @ res.P.T) - res.P.T @ res.tridiagonal().toarray()
    f = np.linalg.norm(phi @ R.T, axis=1)
    bound = np.zeros_like(times)
    for k in range(1, len(times)):
        h = times[k] - times[k - 1]
        g = np.exp(omega * h)
        bound[k] = g * bound[k - 1] + 0.5 * h * (g * f[k - 1] + f[k])
    return bound


def complexity_error(L, v0, times, kmax=None, eps=2.0**-52, seeds=(0, 1, 2),
                     reference: BiLanczosResult | None = None, **kwargs):
    """
    Estimated relative error of K(t): largest relative deviation of K(t) over
    recursions with round-off-sized noise injected at every step.  An estimate,
    not a bound.  Returns (K_ref, relative error array).
    """
    ref = reference if reference is not None else bi_lanczos(L, v0, kmax=kmax, **kwargs)
    _, _, K0 = krylov_dynamics(ref, times)
    err = np.zeros_like(K0)
    for s in seeds:
        per = bi_lanczos(L, v0, kmax=kmax, round_noise=eps, noise_seed=s, **kwargs)
        _, _, K1 = krylov_dynamics(per, times)
        with np.errstate(invalid="ignore", divide="ignore"):
            e = np.abs(K1 - K0) / np.maximum(np.abs(K0), 1e-12)
        err = np.fmax(err, np.where(np.isfinite(e), e, np.inf))
    return K0, err


def krylov_space_dimensions(L, v0, tol: float = 1e-8):
    """Dimensions of the right and left Krylov spaces of (L, v0), by one-sided
    Arnoldi with two orthogonalisation passes.  Subject to the same escape
    problem as any finite-precision recursion: use on small or restricted
    spaces."""
    def arnoldi(A):
        v = np.asarray(v0, dtype=complex) / np.linalg.norm(v0)
        V = [v]
        while len(V) < A.shape[0]:
            w = A @ V[-1]
            n0 = np.linalg.norm(w)
            B = np.array(V)
            for _ in range(2):
                w = w - (B.conj() @ w) @ B
            n = np.linalg.norm(w)
            if n0 == 0 or n <= tol * n0:
                break
            V.append(w / n)
        return len(V)
    A = sp.csr_matrix(L)
    return arnoldi(A), arnoldi(A.conj().T.tocsr())


def restrict_to_support(L, v0):
    """(A, w): L and v0 restricted to structural_support(L, v0), e.g. the
    Delta S^z = 0 sector of the XXZ chain.  Same recursion, smaller vectors."""
    idx = np.flatnonzero(structural_support(L, v0))
    return sp.csr_matrix(L)[idx][:, idx].tocsr(), np.asarray(v0)[idx]
