"""
highprec -- bi-Lanczos in double-double arithmetic (~32 digits).

Same recursion, conventions and output as krylovopen.bi_lanczos (residual
re-biorthogonalisation before normalisation), but every vector operation is
carried out in complex double-double (ddarith.CDD).  The superoperator entries
are used as exact float64 numbers: the model is defined in double precision,
only the recursion is carried out at higher precision.  This isolates the
error of the *algorithm* from the (fixed) definition of the model.

Cost: roughly 15-30x a double-precision run with full re-orthogonalisation,
so it is meant for the stretch of the chain beyond the double-precision
reliability horizon n*, or for validation at small sizes.
"""

from __future__ import annotations

import time

import numpy as np
import scipy.sparse as sp

from .ddarith import CDD, ELLMatrix, dd_add, dd_sqrt
from .bilanczos import BiLanczosResult, classify_stop
from .diagnostics import structural_support


def _scalar(z: CDD) -> CDD:
    return CDD(*(np.asarray(x, dtype=float) for x in (z.rh, z.rl, z.ih, z.il)))


def bi_lanczos_dd(L: sp.spmatrix, v0: np.ndarray, kmax: int | None = None,
                  passes: int = 2, tol: float = 1e-10, verbose: int = 0,
                  keep_basis: bool = False,
                  start: CDD | None = None) -> BiLanczosResult:
    """
    bi-Lanczos with `passes` rounds of full two-sided Gram-Schmidt on the
    residuals, in double-double arithmetic.

    tol : exhaustion threshold on c_j relative to the first residual norm.
          At exhaustion the true residual is zero, but the computed one is
          round-off amplified by the recursion (e.g. c_39 ~ 2e-15 for the
          integrable N=4 TFIM in DD, versus O(1) in double precision, which
          is why double precision cannot detect exhaustion there).  1e-10
          separates the two cleanly in all tested cases.

    Returned a, b, c are rounded to complex128; the full DD coefficients are
    in res.info['a_dd'], ['b_dd'], ['c_dd'] (as hi + lo complex pairs).
    """
    d = L.shape[0]
    kmax = d if kmax is None else min(kmax, d)
    t0 = time.perf_counter()
    Lm = ELLMatrix(sp.csr_matrix(L))
    LHm = ELLMatrix(sp.csr_matrix(L).conj().T.tocsr())

    v0 = np.asarray(v0, dtype=complex)
    p = start.copy() if start is not None else CDD.from_complex(v0 / np.linalg.norm(v0))
    # normalise in DD so that <p|p> = 1 to ~1e-32
    nh, nl = p.norm2()
    sh, sl = dd_sqrt(nh, nl)
    p = p.div_real(sh, sl)
    q = p.copy()

    P = CDD.zeros((kmax, d))
    Q = CDD.zeros((kmax, d))
    P[0], Q[0] = p, q

    a = [None] * kmax
    b = [None] * kmax
    c = [None] * kmax

    r = Lm.matvec(p)
    s = LHm.matvec(q)
    nLp, nLq = float(np.sqrt(r.norm2()[0])), float(np.sqrt(s.norm2()[0]))
    a0 = _scalar(q.vdot(r))
    a[0] = a0
    r = r - a0 * p
    s = s - a0.conj() * q
    p_prev, q_prev = p, q
    scale = max(float(np.sqrt(r.norm2()[0])), float(np.sqrt(s.norm2()[0])), 1.0)

    stop, K = "kmax", kmax
    for j in range(1, kmax):
        Pj, Qj = P[:j], Q[:j]
        for _ in range(passes):
            cr = (Qj.conj() * CDD(r.rh[None], r.rl[None], r.ih[None], r.il[None])).sum(axis=1)
            cs = (Pj.conj() * CDD(s.rh[None], s.rl[None], s.ih[None], s.il[None])).sum(axis=1)
            r = r - (CDD(cr.rh[:, None], cr.rl[:, None], cr.ih[:, None], cr.il[:, None]) * Pj).sum(axis=0)
            s = s - (CDD(cs.rh[:, None], cs.rl[:, None], cs.ih[:, None], cs.il[:, None]) * Qj).sum(axis=0)

        omega = _scalar(s.vdot(r))
        ah2, al2 = omega.abs2()
        mh, ml = dd_sqrt(ah2, al2)          # |omega|
        ch, cl = dd_sqrt(mh, ml)            # c_j = sqrt|omega|
        if float(ch) < tol * scale:
            nr = float(np.sqrt(r.norm2()[0]))
            ns = float(np.sqrt(s.norm2()[0]))
            stop = classify_stop(nr, ns, nLp, nLq, tol)
            K = j
            break
        cj = CDD(np.asarray(ch), np.asarray(cl), np.asarray(0.0), np.asarray(0.0))
        bj = omega.div_real(ch, cl)         # b_j = omega / c_j
        c[j], b[j] = cj, bj
        p = r.div_real(ch, cl)
        q = s / bj.conj()
        P[j], Q[j] = p, q

        r = Lm.matvec(p)
        s = LHm.matvec(q)
        nLp, nLq = float(np.sqrt(r.norm2()[0])), float(np.sqrt(s.norm2()[0]))
        aj = _scalar(q.vdot(r))
        a[j] = aj
        r = r - aj * p - bj * p_prev
        s = s - aj.conj() * q - cj.conj() * q_prev
        p_prev, q_prev = p, q

        if verbose and j % verbose == 0:
            print(f"  [dd] j={j:5d}  c_j={float(ch):.4f}  |a_j|={abs(aj.to_complex()):.3e}"
                  f"  t={time.perf_counter() - t0:.1f}s", flush=True)

    def pack(lst, start):
        return np.array([x.to_complex() for x in lst[start:K]], dtype=complex)

    def pack_dd(lst, start):
        return [(complex(x.rh, x.ih), complex(x.rl, x.il)) for x in lst[start:K]]

    res = BiLanczosResult(a=pack(a, 0), b=pack(b, 1), c=pack(c, 1), K=K,
                          stop_reason=stop, biorth_loss=np.zeros(K),
                          wall_time=time.perf_counter() - t0,
                          info={"d": d, "precision": "double-double",
                                "passes": passes, "tol": tol,
                                "a_dd": pack_dd(a, 0), "b_dd": pack_dd(b, 1),
                                "c_dd": pack_dd(c, 1)})
    if keep_basis:
        res.P = P[:K].to_complex()
        res.Q = Q[:K].to_complex()
    return res


def sensitivity_horizon_dd(L, v0, kmax=None, delta=1e-30, rtol=1e-6, seed=0,
                           reference=None, **kw):
    """Same test as krylovopen.sensitivity_horizon, in double-double.
    The perturbation is added in DD (below double resolution) so that it
    really is of round-off size for this precision."""
    rng = np.random.default_rng(seed)
    xi = rng.normal(size=v0.size) + 1j * rng.normal(size=v0.size)
    xi[~structural_support(L, v0)] = 0.0
    xi /= np.linalg.norm(xi)
    ref = reference if reference is not None else bi_lanczos_dd(L, v0, kmax=kmax, **kw)
    # form v0/|v0| + delta*xi in DD, so a delta far below 1e-16 is not lost
    start = (CDD.from_complex(np.asarray(v0, complex) / np.linalg.norm(v0))
             + CDD.from_complex(delta * xi))
    per = bi_lanczos_dd(L, v0, kmax=kmax, start=start, **kw)
    m = min(ref.K, per.K) - 1
    diff = (np.abs(ref.a[:m] - per.a[:m]) + np.abs(np.abs(ref.c[:m]) - np.abs(per.c[:m])))
    scale = 1.0 + np.abs(ref.a[:m]) + np.abs(ref.c[:m])
    bad = diff > rtol * scale
    return (int(np.argmax(bad)) if bad.any() else None), diff, ref, per
