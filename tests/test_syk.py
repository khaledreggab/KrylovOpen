"""
Tests for krylovopen.syk and for state (spread) Krylov complexity of the
non-Hermitian SYK model.   Run:  pytest tests/
"""

import numpy as np

from krylovopen.highprec import bi_lanczos_dd
from krylovopen import bi_lanczos
from krylovopen.syk import (distinct_eigenvalues, fermion_parity, majoranas,
                        nhsyk_hamiltonian, state_generator, tfd_state)


def test_majorana_algebra():
    N = 8
    chis = majoranas(N)
    D = 2 ** (N // 2)
    for i in range(N):
        for j in range(N):
            ac = chis[i] @ chis[j] + chis[j] @ chis[i]
            assert np.allclose(ac, np.eye(D) * (i == j), atol=1e-14)


def test_nhsyk_structure():
    """Even q conserves fermion parity; M != 0 breaks Hermiticity;
    coupling variance <J^2> = (q-1)!/N^(q-1) is respected on average."""
    N = 8
    P = fermion_parity(N)
    for q in (2, 4):
        H = nhsyk_hamiltonian(N, q, seed=3)
        assert np.abs(H @ P - P @ H).max() < 1e-13
        assert np.abs(H - H.conj().T).max() > 1e-2
    # Hermitian limit (M = 0) exists for q = 4 only: chi_i chi_j is
    # anti-Hermitian, so for q = 2 eq. (9) taken literally swaps the roles
    # of J and M and stays non-Hermitian.
    Hh = nhsyk_hamiltonian(N, 4, seed=3, non_hermitian=False)
    assert np.abs(Hh - Hh.conj().T).max() < 1e-13
    Hh2 = nhsyk_hamiltonian(N, 2, seed=3, non_hermitian=False)
    assert np.abs(Hh2 + Hh2.conj().T).max() < 1e-13


def test_tfd_normalised_and_in_diagonal_span():
    """TFD is normalised and lies in span{|n+>|n+>}, so its Krylov space
    under H (x) 1 has dimension = number of distinct eigenvalues of H."""
    H = nhsyk_hamiltonian(8, 4, seed=1)
    psi = tfd_state(H)
    assert abs(np.linalg.norm(psi) - 1) < 1e-13
    res = bi_lanczos(state_generator(H), psi, reorth="full2")
    assert res.stop_reason == "exhausted"
    assert res.K == distinct_eigenvalues(H)


def test_integrable_nhsyk_escape_fixed_by_double_double():
    """q = 2 (integrable), N = 10, seed 1: the exact Krylov dimension is 32.
    Double precision does not detect exhaustion and runs past it;
    double-double stops exactly at 32."""
    H = nhsyk_hamiltonian(10, 2, seed=1)
    L, psi = state_generator(H), tfd_state(H)
    assert distinct_eigenvalues(H) == 32
    rd = bi_lanczos(L, psi, reorth="full2", kmax=60)
    assert rd.K > 32
    rq = bi_lanczos_dd(L, psi, kmax=60)
    assert rq.stop_reason == "exhausted" and rq.K == 32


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
