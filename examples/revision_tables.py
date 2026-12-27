"""Tables of the revised paper.  Usage: python revision_tables.py PART
PART: subspace | size | xxz | syk | params | validate | detector | sides | operator | sector | syk_dd | cross"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
import csv, sys, time
import numpy as np
import scipy.sparse as sp
from krylovopen import *
from krylovopen.syk import nhsyk_hamiltonian, state_generator, tfd_state, distinct_eigenvalues

def tfim_sub(N, site, a, g, pars=(1.0, 0.0)):
    A, v, _ = pauli_subspace(*tfim_terms(N, *pars, a, g), {string({site: "z"}): 1.0}); return A, v
def tfim_full(N, site, a, g, pars=(1.0, 0.0)):
    return lindbladian(tfim_hamiltonian(N, *pars), tfim_jump_operators(N, a, g)), vec(site_op("z", site, N))
def xxz_sub(N, a, g, eps):
    A, v, _ = pauli_subspace(*xxz_terms(N, eps=eps, alpha=a, gamma=g), {string({2: "z"}): 1.0, string({N-1: "z"}): 1.0}); return A, v
def xxz_full(N, a, g, eps):
    return lindbladian(xxz_hamiltonian(N, eps=eps), xxz_jump_operators(N, a, g)), vec(site_op("z", 2, N) + site_op("z", N-1, N))
def syk(N, q, seed):
    H = nhsyk_hamiltonian(N, q, seed=seed); return state_generator(H), tfd_state(H), H
def syk_sub(H):
    """H(x)1 restricted to span{|n+>|n+>} (dimension D)."""
    D = H.shape[0]; w, R = np.linalg.eig(H); R = R/np.linalg.norm(R, axis=0)
    M = np.array([np.kron(R[:, n], R[:, n]) for n in range(D)]).T
    B, U = np.linalg.qr(M)
    A = U @ np.diag(w) @ np.linalg.inv(U); v = U.sum(axis=1)
    return sp.csr_matrix(A), v/np.linalg.norm(v)
def emit(part, rows):
    keys = list(rows[0])
    with open(f"{part}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, keys); w.writeheader(); w.writerows(rows)
def show(rows, **r):
    rows.append(r); print(" ".join(f"{k}={v}" for k, v in r.items()), flush=True)
def nh(A, v, kmax, **k):
    n, _, ref, _ = sensitivity_horizon(A, v, kmax=kmax, reorth="full2", **k); return n, ref

def subspace():
    rows = []
    for N, s in ((4, 2), (5, 2), (6, 3), (7, 3)):
        for a in (0.0, .01):
            A, v = tfim_sub(N, s, a, a); m = A.shape[0]
            n, r = nh(A, v, min(m, 700))
            show(rows, N=N, open=a > 0, full=4**N, sub=m, nstar=n, K=r.K, stop=r.stop_reason)
    emit("subspace", rows)
def size():
    rows = []
    for N in (4, 6, 8, 10, 12, 16, 20):
        for a in (0.0, .01):
            A, v = tfim_sub(N, 2, a, a); m = A.shape[0]
            n, r = nh(A, v, min(m, 400))
            show(rows, N=N, site=2, open=a > 0, sub=m, nstar=n, K=r.K, stop=r.stop_reason)
    emit("size", rows)
def xxz():
    rows = []
    for N in (6, 7):
        for eps in (0.0, .5):
            for a in (0.0, .01):
                A, v = xxz_sub(N, a, a, eps); n, r = nh(A, v, 400)
                if N == 6:
                    L, w = xxz_full(N, a, a, eps); nf, _ = nh(L, w, 400); K = exact_krylov_dimension_hermitian(A, v) if a == 0 else ""
                else: nf = K = ""
                show(rows, N=N, eps=eps, open=a > 0, sub=A.shape[0], exactK=K, nstar_full=nf, nstar_sub=n, K=r.K, stop=r.stop_reason)
    emit("xxz", rows)
def syk_part():
    rows = []
    for N, R in ((10, 20), (12, 20), (14, 5)):
        for q in (2, 4):
            for s in range(1, R+1):
                L, v, H = syk(N, q, s); K = distinct_eigenvalues(H)
                n, r = nh(L, v, 2*K+20)
                As, vs = syk_sub(H); ns, rs = nh(As, vs, None)
                show(rows, N=N, q=q, seed=s, exactK=K, K_full=r.K, stop_full=r.stop_reason, nstar_full=n, K_sub=rs.K, stop_sub=rs.stop_reason, nstar_sub=ns)
    emit("syk", rows)
def params():
    rows = []
    cases = [("TFIM int N=6 open", tfim_full(6, 3, .01, .01), 110), ("TFIM int N=5 closed", tfim_full(5, 2, 0, 0), 100),
             ("XXZ int N=6 open", xxz_full(6, .01, .01, 0.0), 110), ("SYK q=2 N=12 s=1", syk(12, 2, 1)[:2], 100)]
    for name, (L, v), k in cases:
        ref = bi_lanczos(L, v, kmax=k, reorth="full2")
        S = [nh(L, v, k, seed=s, reference=ref)[0] for s in range(20)]
        D = [nh(L, v, k, delta=10.0**-d, reference=ref)[0] for d in (15, 14, 13, 12)]
        E = [nh(L, v, k, rtol=10.0**-e, reference=ref)[0] for e in (4, 6, 8)]
        show(rows, case=name, seeds_min=min(S), seeds_max=max(S), delta_1e15_to_1e12=D, rtol_1e4_1e6_1e8=E)
    emit("params", rows)
def validate():
    rows = []
    C = [("TFIM N=4 closed", tfim_full(4, 2, 0, 0), 80), ("TFIM N=4 open", tfim_full(4, 2, .01, .01), 80),
         ("TFIM N=5 closed", tfim_full(5, 2, 0, 0), 100), ("TFIM N=5 open", tfim_full(5, 2, .01, .01), 100),
         ("TFIM N=5 a=g=0.1", tfim_full(5, 2, .1, .1), 100),
         ("TFIM N=6 open", tfim_full(6, 3, .01, .01), 100),
         ("XXZ N=6 closed", xxz_full(6, 0, 0, 0.0), 80), ("XXZ N=6 open", xxz_full(6, .01, .01, 0.0), 80)]
    C += [(f"SYK q=2 N=12 s={s}", syk(12, 2, s)[:2], 80) for s in range(1, 9)]
    for name, (L, v), k in C:
        rd = bi_lanczos(L, v, kmax=k, reorth="full2")
        n, *_ = sensitivity_horizon(L, v, kmax=k, reorth="full2", reference=rd)
        st, al = step_noise_horizon(L, v, kmax=k, reorth="full2", reference=rd)
        nq, _, rq, _ = sensitivity_horizon_dd(L, v, kmax=k)
        ne, _ = forward_error_onset(rd, rq)
        t = np.linspace(0, 20, 401)
        q = truncate(rq, nq) if nq else rq
        tq = reliability_time(rq, nq, t)[0]
        _, _, Kd = krylov_dynamics(rd, t); _, _, Kq = krylov_dynamics(q, t)
        with np.errstate(all="ignore"): e = np.abs(Kd-Kq)/np.maximum(Kq, 1e-12)
        e = np.where(np.isfinite(e), e, np.inf); e[0] = 0
        _, est = complexity_error(L, v, t, kmax=k, reorth="full2", reference=rd); est[0] = 0
        f = lambda x: float(t[np.argmax(x > .01)]) if (x > .01).any() else None
        show(rows, case=name, nstar=n, nstep=st, nstep_all=al, nerr=ne, nDD=nq, tK=reliability_time(rd, n, t)[0], t_est1pct=f(est), t_true1pct=f(e), t_ref=tq)
    emit("validate", rows)
def detector():
    """Escape detector on a Hatano-Nelson block of size m (open ends), hidden in
    a larger space by a random rotation, so the exact Krylov dimension is m."""
    rows = []
    rng = np.random.default_rng(1)
    m, d = 100, 300
    for start in ("random", "middle site"):
        for g in (0.0, .1, .2, .3, .5):
            X = np.diag(np.full(m-1, np.exp(g)), 1) + np.diag(np.full(m-1, np.exp(-g)), -1) + np.diag(.1*rng.uniform(-1, 1, m))
            A = np.zeros((d, d), complex); A[:m, :m] = X
            G = rng.normal(size=(d-m, d-m)); A[m:, m:] = (G+G.T)/np.sqrt(2*(d-m))
            U = np.linalg.qr(rng.normal(size=(d, d)))[0]; v = np.zeros(d, complex)
            if start == "random": v[:m] = rng.normal(size=m)
            else: v[m//2] = 1
            L = sp.csr_matrix(U @ A @ U.T); v = U @ v
            r = bi_lanczos(L, v, reorth="full2", escape_check=10); n, _ = nh(L, v, 200)
            show(rows, start=start, g=g, exactK=m, eigvec_cond=f"{np.linalg.cond(np.linalg.eig(X)[1]):.0e}", K=r.K, stop=r.stop_reason, nstar=n)
    emit("detector", rows)
def sides():
    """Right and left Krylov dimensions and stopping reasons."""
    rows = []
    for name, (A, v) in {"TFIM int N=4 sub": tfim_sub(4, 2, .01, .01), "TFIM int N=5 sub": tfim_sub(5, 2, .01, .01),
            "TFIM cha N=4 sub": tfim_sub(4, 2, .01, .01, (-1.05, .5))}.items():
        r = bi_lanczos(A, v, reorth="full2"); show(rows, case=name, dim=A.shape[0], right_left=krylov_space_dimensions(A, v), K=r.K, stop=r.stop_reason)
    for N in (2, 3, 4):                      # only sigma^+ at the ends: not unital in the Schroedinger picture
        s = np.sqrt(.1); J = [s*site_op("+", 1, N), s*site_op("+", N, N)]
        L = lindbladian(tfim_hamiltonian(N, -1.05, .5), J); v = vec(site_op("z", 1, N))
        r = bi_lanczos(L, v, reorth="full2"); show(rows, case=f"one-way damping TFIM cha N={N}", dim=L.shape[0], right_left=krylov_space_dimensions(L, v), K=r.K, stop=r.stop_reason)
    s = np.sqrt(.1); L = lindbladian(sp.csr_matrix((2, 2), dtype=complex), [s*site_op("+", 1, 1)]); v = vec(site_op("z", 1, 1))
    r = bi_lanczos(L, v); show(rows, case="damped qubit H=0", dim=4, right_left=krylov_space_dimensions(L, v), K=r.K, stop=r.stop_reason)
    emit("sides", rows)
def operator():
    """Error of O(t) and of K(t) after escape: integrable TFIM, N = 5, open, 100 double-precision steps."""
    from scipy.sparse.linalg import expm_multiply
    L, v = tfim_full(5, 2, .01, .01); A, w = tfim_sub(5, 2, .01, .01)
    r = bi_lanczos(L, v, kmax=100, reorth="full2", keep_basis=True); R = bi_lanczos(A, w, reorth="full2")
    t = np.linspace(0, 20, 2001); phi, P, K = krylov_dynamics(r, t); _, P0, K0 = krylov_dynamics(R, t)
    e = np.linalg.norm(expm_multiply(1j*L, v, start=0, stop=20, num=2001) - phi @ r.P, axis=1); b = operator_error_bound(L, r, t)
    rows = []
    for T in (2, 4, 6, 8, 10, 15, 20):
        i = 100*T
        show(rows, t=T, operator_error=f"{e[i]:.1e}", bound=f"{b[i]:.1e}", K_double=round(K[i], 3), K_exact=round(K0[i], 3), Knorm_double=round(K[i]/P[i], 3), Knorm_exact=round(K0[i]/P0[i], 3))
    emit("operator", rows)
def sector():
    """XXZ in the structural S^z sector of the matrix-unit basis, N = 6 to 8."""
    rows = []
    for N in (6, 7, 8):
        for eps in (0.0, .5):
            for a in (0.0, .01):
                A, v = restrict_to_support(*xxz_full(N, a, a, eps))
                n, r = nh(A, v, 400); nq = ""
                if eps == 0:
                    nq = sensitivity_horizon_dd(A, v, kmax=120)[0]
                show(rows, N=N, eps=eps, open=a > 0, d=4**N, sector=A.shape[0], nstar=n, nstar_dd=nq)
    emit("sector", rows)
def syk_dd():
    rows = []
    for N, R in ((10, 20), (12, 20), (14, 5)):
        for q in (4, 2):
            for s in range(1, R+1):
                L, v, H = syk(N, q, s); K = distinct_eigenvalues(H)
                if N == 14: L, v = restrict_to_support(L, v)     # fermion-parity sector
                if N == 14 and q == 2:
                    n, _, r, _ = sensitivity_horizon_dd(L, v, kmax=K+8)
                else: r = bi_lanczos_dd(L, v, kmax=K+8); n = ""
                show(rows, N=N, q=q, seed=s, exactK=K, K_dd=r.K, stop=r.stop_reason, nstar_dd=n)
    emit("syk_dd", rows)
def cross():
    """TFIM against the Pauli-restricted chain as an independent reference."""
    rows = []
    for N, s in ((4, 2), (5, 2), (6, 3), (7, 3)):
        for a in (0.0, .01):
            A, w = tfim_sub(N, s, a, a); L, v = tfim_full(N, s, a, a)
            ref = bi_lanczos(A, w, kmax=min(A.shape[0], 400), reorth="full2", keep_basis=True)
            rd = bi_lanczos(L, v, kmax=min(150, 25*N+40), reorth="full2")
            n = sensitivity_horizon(L, v, kmax=rd.K, reorth="full2", reference=rd)[0]
            ne = forward_error_onset(rd, ref)[0]
            t = np.linspace(0, 20, 401); _, Pd, Kd = krylov_dynamics(rd, t); _, Pr, Kr = krylov_dynamics(ref, t)
            f = lambda x: float(t[1:][np.argmax(x[1:] > .01)]) if (x[1:] > .01).any() else None
            _, _, ts = norm_reliability(ref, t)
            show(rows, N=N, open=a > 0, nstar=n, nerr=ne, tK=reliability_time(rd, n, t)[0], t1pct_K=f(abs(Kd-Kr)/np.maximum(Kr, 1e-12)), t1pct_Knorm=f(abs(Kd/Pd-Kr/Pr)/np.maximum(Kr/Pr, 1e-12)), tstar_norm=ts, ref_K=ref.K, maxpair=f"{ref.info['pair_cond'].max():.1e}")
    emit("cross", rows)
if __name__ == "__main__":
    t0 = time.time(); {**globals(), "syk": syk_part}[sys.argv[1]](); print(f"done in {time.time()-t0:.0f} s")
