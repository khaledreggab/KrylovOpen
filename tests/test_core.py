"""
Tests of the double-precision core.  Run:  pytest tests/
Uses small systems (N = 3, 4) so it runs in seconds.
"""

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import expm_multiply

from krylovopen import (bi_lanczos, exact_krylov_dimension_hermitian,
                        hermitian_lanczos, krylov_dynamics, norm_reliability,
                        reliability_time, truncate,
                        sensitivity_horizon, structural_support, total_sz, xxz_hamiltonian,
                        xxz_jump_operators,
                        lindbladian, site_op, tfim_hamiltonian,
                        tfim_jump_operators, vec)

CHAOTIC = dict(g=-1.05, h=0.5)
INTEGRABLE = dict(g=1.0, h=0.0)


def _setup(N, alpha, gamma, g, h, site=2):
    H = tfim_hamiltonian(N, g, h)
    L = lindbladian(H, tfim_jump_operators(N, alpha, gamma))
    v0 = vec(site_op("z", site, N))
    return L, v0


def test_superoperator_matches_direct_action():
    """L_o acting on vec(X) equals vec of the operator expression of eq. (3.1)."""
    N, rng = 3, np.random.default_rng(0)
    H = tfim_hamiltonian(N, **CHAOTIC)
    Ls = tfim_jump_operators(N, 0.3, 0.2)
    L = lindbladian(H, Ls)
    D = 2**N
    X = rng.normal(size=(D, D)) + 1j * rng.normal(size=(D, D))
    Hd = H.toarray()
    direct = Hd @ X - X @ Hd
    for Lk in Ls:
        Lk = Lk.toarray()
        Ld = Lk.conj().T
        direct = direct - 1j * (Ld @ X @ Lk - 0.5 * (Ld @ Lk @ X + X @ Ld @ Lk))
    assert np.allclose(L @ X.ravel(), direct.ravel())


def test_identity_is_conserved():
    """Heisenberg-picture Lindbladian is unital: L_o[1] = 0."""
    L, _ = _setup(4, 0.1, 0.1, **CHAOTIC)
    assert np.linalg.norm(L @ np.eye(16, dtype=complex).ravel()) < 1e-12


def test_closed_system_reduces_to_lanczos():
    """alpha = gamma = 0 (chaotic): a_n = 0, b_n = c_n real, they equal the b_n
    of an independent Hermitian Lanczos (Appendix A of the paper), and K equals
    the exact Krylov dimension from the spectrum."""
    L, v0 = _setup(4, 0.0, 0.0, **CHAOTIC)
    for mode in ("full", "full2"):
        res = bi_lanczos(L, v0, reorth=mode)
        ref = hermitian_lanczos(L, v0)
        assert res.stop_reason == "exhausted"
        assert res.K == exact_krylov_dimension_hermitian(L, v0) == len(ref) + 1
        assert np.max(np.abs(res.a)) < 1e-10
        assert np.allclose(res.b, res.c, atol=1e-10)
        assert np.max(np.abs(res.c.imag)) < 1e-12
        assert np.allclose(res.c.real, ref, atol=1e-8)


def test_integrable_krylov_escape_is_detected():
    """Integrable TFIM (g=1, h=0), N=4, O = sz_2: the exact Krylov dimension is
    small (39), but finite-precision recursions -- even with full double
    re-orthogonalisation -- escape the invariant subspace and run far beyond
    it.  This documents a known pitfall (Eckseler et al., PRE 2025) that the
    published bi-Lanczos studies do not address; the library must flag it."""
    L, v0 = _setup(4, 0.0, 0.0, **INTEGRABLE)
    K_exact = exact_krylov_dimension_hermitian(L, v0)
    res = bi_lanczos(L, v0, reorth="full2")
    assert K_exact == 39
    assert res.K > 2 * K_exact   # escape happens: K is NOT trustworthy here


def test_biorthogonality_and_tridiagonal_form():
    """With full re-biorthogonalisation: Q^dag P = 1 and Q^dag L P = T."""
    L, v0 = _setup(3, 0.1, 0.05, **CHAOTIC)
    res = bi_lanczos(L, v0, reorth="full", keep_basis=True)
    P, Q = res.P, res.Q
    G = Q.conj() @ P.T
    assert np.max(np.abs(G - np.eye(res.K))) < 1e-8
    T_direct = Q.conj() @ (L @ P.T)
    assert np.max(np.abs(T_direct - res.tridiagonal().toarray())) < 1e-8


def test_paper_property_abs_b_equals_c():
    """Paper, Sec. 2.3: c_n real and |b_n| = |c_n| in the open case."""
    L, v0 = _setup(4, 0.05, 0.05, **CHAOTIC)
    res = bi_lanczos(L, v0, reorth="full")
    assert np.max(np.abs(res.c.imag)) < 1e-12
    assert np.allclose(np.abs(res.b), np.abs(res.c), rtol=1e-10)


def test_krylov_dynamics_matches_direct_evolution():
    """phi(t) from exp(iTt)e0 equals Q^dag exp(i L t) O(0) when the Krylov
    space is exhausted."""
    L, v0 = _setup(3, 0.1, 0.1, **INTEGRABLE)
    res = bi_lanczos(L, v0, reorth="full", keep_basis=True)
    assert res.stop_reason == "exhausted"
    times = np.linspace(0, 5, 11)
    phi, Pt, Kt = krylov_dynamics(res, times)
    for k, t in enumerate(times):
        Ot = expm_multiply(1j * t * L, v0)
        assert np.allclose(res.Q.conj() @ Ot, phi[k], atol=1e-8)
    assert abs(Pt[0] - 1) < 1e-12 and abs(Kt[0]) < 1e-12


def test_closed_probability_conserved():
    """Unitary evolution: sum_n |phi_n|^2 = 1 at all times."""
    L, v0 = _setup(4, 0.0, 0.0, **CHAOTIC)
    res = bi_lanczos(L, v0, reorth="full")
    _, Pt, _ = krylov_dynamics(res, np.linspace(0, 20, 41))
    assert np.max(np.abs(Pt - 1)) < 1e-8


def test_without_reorth_biorthogonality_is_lost():
    """Diagnostic used in the paper's motivation: the plain recursion loses
    bi-orthogonality, the re-biorthogonalised one does not."""
    L, v0 = _setup(4, 0.05, 0.05, **CHAOTIC)
    plain = bi_lanczos(L, v0, kmax=150, reorth="none", monitor=True)
    full = bi_lanczos(L, v0, kmax=150, reorth="full", monitor=True)
    assert plain.biorth_loss.max() > 1e3 * full.biorth_loss.max()


def test_escape_detector_counts_true_dimension():
    """Node-count detector stops near the exact Krylov dimension in the
    integrable case and never fires in the chaotic case."""
    L, v0 = _setup(5, 0.0, 0.0, **INTEGRABLE)
    res = bi_lanczos(L, v0, reorth="full2", escape_check=10)
    assert res.stop_reason == "escape"
    assert abs(res.K - exact_krylov_dimension_hermitian(L, v0)) <= 3
    for N in (4, 5):
        L, v0 = _setup(N, 0.0, 0.0, **CHAOTIC)
        res = bi_lanczos(L, v0, reorth="full2", escape_check=10)
        assert res.stop_reason == "exhausted"
        assert abs(res.K - exact_krylov_dimension_hermitian(L, v0)) <= 1


def test_sensitivity_horizon_separates_regimes():
    """Integrable: coefficients become undetermined well before the true K
    (N=5: n* ~ 30 < K_exact = 90), consistent with a_n (exactly zero in the
    closed system) becoming non-zero.  Chaotic: horizon only in the last few
    percent of the chain, where the Krylov space is being exhausted."""
    L, v0 = _setup(5, 0.0, 0.0, **INTEGRABLE)
    n_star, _, ref, _ = sensitivity_horizon(L, v0, kmax=200, reorth="full2")
    assert n_star is not None and n_star < 60
    first_nonzero_a = int(np.argmax(np.abs(ref.a) > 1e-8))
    assert abs(first_nonzero_a - n_star) < 20
    L, v0 = _setup(5, 0.0, 0.0, **CHAOTIC)
    n_star, _, ref, _ = sensitivity_horizon(L, v0, reorth="full2")
    assert n_star is None or n_star > 0.95 * ref.K


def test_krylov_probability_vs_physical_norm():
    """Closed chaotic: sum|phi_n|^2 equals the physical norm (t* = inf).
    Open: they separate at finite time (the literature's P(t) is not the
    Frobenius norm once the bi-orthogonal basis is ill-conditioned)."""
    t = np.linspace(0, 30, 61)
    L, v0 = _setup(4, 0.0, 0.0, **CHAOTIC)
    res = bi_lanczos(L, v0, reorth="full2", keep_basis=True)
    _, _, t_star = norm_reliability(res, t)
    assert t_star == np.inf
    L, v0 = _setup(4, 0.05, 0.05, **CHAOTIC)
    res = bi_lanczos(L, v0, reorth="full2", keep_basis=True)
    PK, Pphys, t_star = norm_reliability(res, t)
    assert np.isfinite(t_star) and abs(PK[0] - 1) < 1e-12 and abs(Pphys[0] - 1) < 1e-12


def test_xxz_model_symmetries():
    """XXZ: H Hermitian; H and every jump operator conserve total S^z;
    without the defect H is reflection symmetric; the initial operator
    S^z_i + S^z_{N-i+1} lies in the Delta S^z = 0 operator sector, so the
    Lindbladian keeps it there."""
    N = 5
    Sz = total_sz(N)
    for eps in (0.0, 0.5):
        H = xxz_hamiltonian(N, eps=eps)
        assert sp.linalg.norm(H - H.conj().T) < 1e-13
        assert sp.linalg.norm(H @ Sz - Sz @ H) < 1e-13
    for Lk in xxz_jump_operators(N, 0.1, 0.1):
        assert sp.linalg.norm(Lk @ Sz - Sz @ Lk) < 1e-13
    # reflection i -> N-i+1 as a permutation of basis states
    D = 2**N
    perm = [int(format(k, f"0{N}b")[::-1], 2) for k in range(D)]
    R = sp.csr_matrix((np.ones(D), (perm, range(D))), shape=(D, D))
    H0 = xxz_hamiltonian(N, eps=0.0)
    assert sp.linalg.norm(R @ H0 @ R.T - H0) < 1e-13
    # Krylov vectors stay in the Delta S^z = 0 sector
    L = lindbladian(H0, xxz_jump_operators(N, 0.05, 0.05))
    O = 0.5 * (site_op("z", 2, N) + site_op("z", N - 1, N))
    res = bi_lanczos(L, vec(O), kmax=30, reorth="full2", keep_basis=True)
    sz = np.diag(Sz.toarray()).real
    allowed = (sz[:, None] - sz[None, :]).ravel() == 0
    assert np.abs(res.P[:, ~allowed]).max() < 1e-12


def test_structural_support_is_symmetry_sector():
    """XXZ conserves total S^z, so round-off cannot leave the Delta S^z = 0
    operator sector: its size is C(2N, N).  TFIM has no such sector."""
    from math import comb
    N = 5
    L = lindbladian(xxz_hamiltonian(N, eps=0.5), xxz_jump_operators(N, 0.01, 0.01))
    v0 = vec(site_op("z", 2, N) + site_op("z", N - 1, N))
    assert structural_support(L, v0).sum() == comb(2 * N, N)
    L, v0 = _setup(N, 0.01, 0.01, **CHAOTIC)
    assert structural_support(L, v0).all()


def test_reliability_time():
    """Integrable closed TFIM, N=4: K(t) from the full double chain agrees with
    K(t) from the chain truncated at n* up to t_K (finite); a chain with no
    horizon has t_K = inf."""
    t = np.linspace(0, 30, 121)
    L, v0 = _setup(4, 0.0, 0.0, **INTEGRABLE)
    res = bi_lanczos(L, v0, reorth="full2", kmax=100)
    n_star, *_ = sensitivity_horizon(L, v0, kmax=100, reorth="full2", reference=res)
    tK, W = reliability_time(res, n_star, t)
    assert np.isfinite(tK) and tK > 0 and W[0] == 0
    _, _, K_full = krylov_dynamics(res, t)
    _, _, K_cut = krylov_dynamics(truncate(res, n_star), t)
    ok = t < tK
    assert np.all(np.abs(K_full[ok] - K_cut[ok]) <= 1e-2 * (1 + K_cut[ok]))
    L, v0 = _setup(4, 0.0, 0.0, **CHAOTIC)
    res = bi_lanczos(L, v0, reorth="full2")
    assert reliability_time(res, None, t)[0] == np.inf


if __name__ == "__main__":
    import sys
    tests = [v for k, v in dict(globals()).items() if k.startswith("test_")]
    failed = 0
    for t in tests:
        try:
            t()
            print(f"PASS  {t.__name__}")
        except AssertionError as e:
            failed += 1
            print(f"FAIL  {t.__name__}  {e}")
    print(f"\n{len(tests) - failed}/{len(tests)} tests passed")
    sys.exit(1 if failed else 0)
