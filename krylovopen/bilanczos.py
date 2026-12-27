"""bi-Lanczos tridiagonalisation in double precision.

bi-Lanczos recursion (eqs. 2.7-2.8 of the paper):
    c_{j+1} p_{j+1} = L p_j      - a_j  p_j - b_j  p_{j-1}
    b*_{j+1} q_{j+1} = L^dag q_j - a*_j q_j - c*_j q_{j-1}
with <q_i|p_j> = delta_ij and tridiagonal [L] = Q^dag L P:
    T[j, j] = a_j,  T[j-1, j] = b_j,  T[j+1, j] = c_{j+1}."""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
import scipy.sparse as sp


def spectral_node_count(a: np.ndarray, b: np.ndarray, c: np.ndarray,
                        weight_tol: float = 1e-10) -> int:
    """
    Effective number of spectral nodes of the j x j tridiagonal T_j.

    T_j = R diag(theta) R^{-1}; the starting vector e_0 decomposes with weights
    w_k = |R[0,k] (R^{-1})[k,0]|, which sum (with phases) to 1.  In exact
    arithmetic, if the Krylov space of (L, O_0) has dimension K_true < j, then
    T_j reproduces the K_true eigenvalues of L seen by O_0 and every extra node
    carries zero weight.  In finite precision the extra nodes carry weights at
    round-off level.  Counting nodes with w_k > weight_tol therefore gives K_true
    once the recursion has passed it, and gives j (no plateau) as long as the
    Krylov space is genuinely still growing.

    For Hermitian L this identifies K_true exactly (tested against the
    spectrum).  For non-Hermitian L it is a heuristic: tiny genuine weights
    are possible for strongly non-normal L, so it is reported, not trusted
    blindly.
    """
    j = len(a)
    T = np.diag(a) + np.diag(b[: j - 1], 1) + np.diag(c[: j - 1], -1)
    if np.allclose(T, T.conj().T, atol=1e-12 * max(1.0, np.abs(T).max())):
        _, R = np.linalg.eigh(T)
        w = np.abs(R[0, :]) ** 2
    else:
        _, R = np.linalg.eig(T)
        Rinv = np.linalg.solve(R, np.eye(j))
        w = np.abs(R[0, :] * Rinv[:, 0])
    return int(np.sum(w > weight_tol))


def classify_stop(nr: float, ns: float, nLp: float, nLq: float, tol: float) -> str:
    """
    Reason for a vanishing omega = <s|r>.  The right and left Krylov spaces of a
    non-Hermitian L may have different dimensions, so the two residuals are
    tested separately, each relative to the vector it was computed from.

    'exhausted'         both residuals vanish;
    'right_exhausted'   only r vanishes: span(P) is invariant under L and O(t)
                        is represented exactly;
    'left_exhausted'    only s vanishes: span(Q) is invariant under L^dag, so
                        <O(0)|O(t)> is exact, but O(t) has components outside
                        span(P);
    'serious_breakdown' neither vanishes but <s|r> = 0.

    At exhaustion both computed residuals are amplified round-off and may
    straddle tol, so both are taken as zero when both are below 1e3 * tol; a
    genuine one-sided exhaustion or serious breakdown leaves a residual of
    order one.
    """
    x = nr / nLp if nLp > 0 else 0.0
    y = ns / nLq if nLq > 0 else 0.0
    right, left = x <= tol, y <= tol
    if max(x, y) <= 1e3 * tol:
        return "exhausted"
    if right:
        return "right_exhausted"
    if left:
        return "left_exhausted"
    return "serious_breakdown"


@dataclass
class BiLanczosResult:
    a: np.ndarray                 # diagonal, a_0 ... a_{K-1}
    b: np.ndarray                 # super-diagonal, b_1 ... b_{K-1}
    c: np.ndarray                 # sub-diagonal,   c_1 ... c_{K-1}
    K: int                        # Krylov dimension reached
    stop_reason: str              # see classify_stop; also 'escape', 'kmax', 'overflow'
    biorth_loss: np.ndarray       # max_i |<q_i|r_j>|/|r_j|, |<p_i|s_j>|/|s_j| before correction
    P: np.ndarray | None = None   # right basis (K x d), if kept
    Q: np.ndarray | None = None   # left basis  (K x d), if kept
    wall_time: float = 0.0
    info: dict = field(default_factory=dict)

    def tridiagonal(self) -> sp.csr_matrix:
        """[L] = Q^dag L P in sparse tridiagonal form."""
        K = self.K
        return sp.diags([self.c[: K - 1], self.a[:K], self.b[: K - 1]],
                        offsets=[-1, 0, 1], format="csr", dtype=complex)


def bi_lanczos(L: sp.spmatrix, v0: np.ndarray, kmax: int | None = None,
               reorth: str = "full", tol: float = 1e-7,
               monitor: bool = True, keep_basis: bool = False,
               escape_check: int = 0, escape_margin: int = 3,
               escape_weight_tol: float = 1e-10, escape_growth: float = 0.1,
               round_noise: float = 0.0, noise_seed: int = 0,
               verbose: int = 0) -> BiLanczosResult:
    """
    Two-sided (bi-)Lanczos tridiagonalisation of a non-Hermitian matrix L.

    Parameters
    ----------
    L       : sparse (d x d) superoperator.
    v0      : starting vector, p_0 = q_0 = v0 / |v0|.
    kmax    : maximal Krylov dimension (default d).
    reorth  : 'none'  -- plain three-term recursion,
              'full'  -- one pass of full two-sided Gram-Schmidt per step
                         (Bhattacharya et al. 2023),
              'full2' -- two passes per step (Baggioli et al. 2025).
    tol     : breakdown threshold on c_j = sqrt|omega_j|, relative to |L|_est.
    monitor : record loss of bi-orthogonality at each step, defined as
              max_i |<q_i|r_j>| / |r_j| (and the same for s_j): the relative
              weight of the new residual inside the already-built space.
              Needs stored bases; costs one projection when reorth='none'.
    escape_check : if > 0, count the spectral nodes of T_j (see
              spectral_node_count) at steps j = escape_check, and then after
              intervals of max(escape_check, escape_growth * j) steps.  If
              n_nodes <= j - escape_margin and the count has stalled (grown by
              less than one node per four steps over the last two intervals),
              the recursion has left the true Krylov space ("Krylov escape");
              it is stopped and truncated to K = n_nodes, stop_reason='escape'.
              One check costs O(j^3); with intervals growing in proportion to j
              the total cost of all checks is O(K^3 / escape_growth), instead
              of O(K^4 / escape_check) for fixed intervals.
    round_noise : if > 0, both matrix-vector products are perturbed at EVERY
              step by a random vector of relative size round_noise, on the
              structural support of v0.  Used by step_noise_horizon.
    escape_growth : relative growth of the check interval (0 = fixed
              intervals of escape_check steps).
    """
    if reorth not in ("none", "full", "full2"):
        raise ValueError("reorth must be 'none', 'full' or 'full2'")
    d = L.shape[0]
    kmax = d if kmax is None else min(kmax, d)
    LH = L.conj().T.tocsr()
    store = keep_basis or monitor or reorth != "none"
    t0 = time.perf_counter()

    v0 = np.asarray(v0, dtype=complex)
    p = v0 / np.linalg.norm(v0)
    q = p.copy()

    if store:
        P = np.empty((kmax, d), dtype=complex)
        Q = np.empty((kmax, d), dtype=complex)
        P[0], Q[0] = p, q

    a = np.zeros(kmax, dtype=complex)
    b = np.zeros(kmax, dtype=complex)   # b[j] stores b_j (b[0] unused)
    c = np.zeros(kmax, dtype=complex)   # c[j] stores c_j (c[0] unused)
    loss = np.zeros(kmax)
    node_history: list[tuple[int, int]] = []
    next_check = escape_check if escape_check else None

    if round_noise:
        from .diagnostics import structural_support
        nrng = np.random.default_rng(noise_seed)
        sup = structural_support(L, v0)

        def noisy(x):
            xi = nrng.normal(size=d) + 1j * nrng.normal(size=d)
            xi[~sup] = 0.0
            return x + round_noise * np.linalg.norm(x) / np.linalg.norm(xi) * xi
    else:
        def noisy(x):
            return x

    # j = 0
    r = noisy(L @ p)
    s = noisy(LH @ q)
    nLp, nLq = np.linalg.norm(r), np.linalg.norm(s)
    a[0] = np.vdot(q, r)
    r = r - a[0] * p
    s = s - np.conj(a[0]) * q
    p_prev, q_prev = p, q
    scale = max(np.linalg.norm(r), np.linalg.norm(s), 1.0)

    stop = "kmax"
    K = kmax
    for j in range(1, kmax):
        # --- two-sided Gram-Schmidt on the residuals, BEFORE normalisation.
        # Doing it here (rather than on p_j, q_j afterwards) makes c_j measure
        # the true new direction, so exhaustion of the Krylov space is detected
        # reliably instead of normalising round-off noise.
        if store and (monitor or reorth != "none"):
            Pj, Qj = P[:j], Q[:j]
            cr = Qj.conj() @ r           # <q_i|r>
            cs = Pj.conj() @ s           # <p_i|s>
            nr, ns = np.linalg.norm(r), np.linalg.norm(s)
            loss[j] = max(np.max(np.abs(cr)) / max(nr, 1e-300),
                          np.max(np.abs(cs)) / max(ns, 1e-300))
            if reorth != "none":
                r = r - cr @ Pj
                s = s - cs @ Qj
                if reorth == "full2":
                    r = r - (Qj.conj() @ r) @ Pj
                    s = s - (Pj.conj() @ s) @ Qj

        omega = np.vdot(s, r)            # <s|r> = s^dag r
        cj = np.sqrt(abs(omega))
        nr, ns = np.linalg.norm(r), np.linalg.norm(s)
        if not np.isfinite(cj):              # growth of strongly non-normal L
            stop, K = "overflow", j
            break
        if cj < tol * scale:
            stop = classify_stop(nr, ns, nLp, nLq, tol)
            K = j
            break
        bj = omega / cj                  # ensures <q_j|p_j> = 1
        c[j], b[j] = cj, bj
        p = r / cj
        q = s / np.conj(bj)
        if store:
            P[j], Q[j] = p, q

        r = noisy(L @ p)
        s = noisy(LH @ q)
        nLp, nLq = np.linalg.norm(r), np.linalg.norm(s)
        a[j] = np.vdot(q, r)
        r = r - a[j] * p - b[j] * p_prev
        s = s - np.conj(a[j]) * q - np.conj(c[j]) * q_prev
        p_prev, q_prev = p, q

        if next_check is not None and j + 1 >= next_check:
            next_check = j + 1 + max(escape_check, int(escape_growth * (j + 1)))
            n_nodes = spectral_node_count(a[: j + 1], b[1 : j + 1], c[1 : j + 1],
                                          escape_weight_tol)
            node_history.append((j + 1, n_nodes))
            # Escape = the node count has stalled (grows < 1 per 4 steps over
            # the last two check intervals) while lagging behind j.  A fixed
            # lag alone is not enough: Gauss weights at the spectral edges are
            # legitimately tiny, which gives a small CONSTANT lag in chaotic
            # systems, whereas after escape the lag keeps growing.
            if len(node_history) >= 3:
                j_old, n_old = node_history[-3]
                stalled = (n_nodes - n_old) < 0.25 * (j + 1 - j_old)
                if stalled and n_nodes <= j + 1 - escape_margin:
                    K = n_nodes
                    stop = "escape"
                    break

        if verbose and j % verbose == 0:
            print(f"  j={j:6d}  c_j={cj:.4f}  |a_j|={abs(a[j]):.3e}  "
                  f"biorth_loss={loss[j]:.2e}  t={time.perf_counter()-t0:.1f}s",
                  flush=True)

    res = BiLanczosResult(a=a[:K].copy(), b=b[1:K].copy(), c=c[1:K].copy(),
                          K=K, stop_reason=stop, biorth_loss=loss[:K].copy(),
                          wall_time=time.perf_counter() - t0,
                          info={"d": d, "reorth": reorth, "tol": tol,
                                "node_history": node_history,
                                "residuals": (float(nr), float(ns)) if kmax > 1 else None})
    if keep_basis and store:
        res.P, res.Q = P[:K].copy(), Q[:K].copy()
    return res


def hermitian_lanczos(L: sp.spmatrix, v0: np.ndarray, kmax: int | None = None,
                      tol: float = 1e-7) -> np.ndarray:
    """Independent reference: standard Lanczos with full re-orthogonalisation
    for a Hermitian L. Returns b_1 ... b_{K-1}."""
    d = L.shape[0]
    kmax = d if kmax is None else min(kmax, d)
    V = np.empty((kmax, d), dtype=complex)
    v = v0 / np.linalg.norm(v0)
    V[0] = v
    bs = []
    w = L @ v
    w = w - np.vdot(v, w) * v
    for j in range(1, kmax):
        w = w - (V[:j].conj() @ w) @ V[:j]
        w = w - (V[:j].conj() @ w) @ V[:j]
        bj = np.linalg.norm(w)
        if bj < tol:
            break
        bs.append(bj)
        v_prev, v = v, w / bj
        V[j] = v
        w = L @ v - bj * v_prev
        w = w - np.vdot(v, w) * v
    return np.array(bs)

