"""Tests of the features added in version 0.2.0."""

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import expm_multiply

from krylovopen import (bi_lanczos, bi_lanczos_dd, exact_krylov_dimension_hermitian,
                        krylov_space_dimensions, lindbladian, normalized_complexity,
                        krylov_dynamics, operator_error_bound, pauli_subspace,
                        sensitivity_horizon, site_op, step_noise_horizon, string,
                        tfim_hamiltonian, tfim_jump_operators, tfim_terms, vec,
                        xxz_hamiltonian, xxz_jump_operators, xxz_terms)
from krylovopen.pauli import to_matrix


def _damped_qubit():
    L1 = np.sqrt(0.3) * site_op("+", 1, 1)          # |0><1|
    return lindbladian(sp.csr_matrix((2, 2), dtype=complex), [L1]), vec(site_op("z", 1, 1))


def test_left_exhaustion_is_not_reported_as_exhaustion():
    """Amplitude damping, O = Z: left space 1-dimensional, right space 2."""
    L, v0 = _damped_qubit()
    assert krylov_space_dimensions(L, v0) == (2, 1)
    assert bi_lanczos(L, v0).stop_reason == "left_exhausted"
    assert bi_lanczos_dd(L, v0).stop_reason == "left_exhausted"
    assert bi_lanczos(L.conj().T.tocsr(), v0).stop_reason == "right_exhausted"


def test_left_exhaustion_autocorrelation_exact_operator_not():
    L, v0 = _damped_qubit()
    res = bi_lanczos(L, v0, keep_basis=True)
    t = np.linspace(0, 3, 301)
    phi, _, _ = krylov_dynamics(res, t)
    exact = expm_multiply(1j * L, v0, start=0, stop=3, num=301)
    assert np.allclose(exact @ v0.conj(), phi[:, 0], atol=1e-10)
    err = np.linalg.norm(exact - phi @ res.P, axis=1)
    assert err[-1] > 0.5
    assert np.all(err <= operator_error_bound(L, res, t) * (1 + 1e-3) + 1e-12)


def test_serious_breakdown_still_reported():
    A = sp.csr_matrix(np.array([[0, 0, 1], [1, 0, 0], [0, 1, 0]], dtype=complex))
    assert bi_lanczos(A, np.array([1.0, 0, 0])).stop_reason == "serious_breakdown"


def _check_restriction(L, terms, O0, N):
    A, v0, S = pauli_subspace(*terms, O0)
    V = np.array([to_matrix(s, N).ravel() for s in S]).T / np.sqrt(2**N)
    assert np.allclose(V.conj().T @ V, np.eye(len(S)))
    assert np.allclose(L @ V, V @ A.toarray(), atol=1e-13)     # invariant subspace
    return A, v0, V


def test_pauli_subspace_tfim_and_xxz():
    N = 4
    L = lindbladian(tfim_hamiltonian(N, 1.0, 0.0), tfim_jump_operators(N, 0.03, 0.02))
    A, v0, V = _check_restriction(L, tfim_terms(N, 1.0, 0.0, 0.03, 0.02), {string({2: "z"}): 1.0}, N)
    assert A.shape[0] == 56                                    # C(8, 3)
    assert np.allclose(V @ v0, vec(site_op("z", 2, N)))
    L = lindbladian(tfim_hamiltonian(N, -1.05, 0.5), tfim_jump_operators(N, 0.03, 0.02))
    _check_restriction(L, tfim_terms(N, -1.05, 0.5, 0.03, 0.02), {string({2: "z"}): 1.0}, N)
    L = lindbladian(xxz_hamiltonian(N, eps=0.5), xxz_jump_operators(N, 0.03, 0.02))
    _check_restriction(L, xxz_terms(N, eps=0.5, alpha=0.03, gamma=0.02),
                       {string({2: "z"}): 1.0, string({3: "z"}): 1.0}, N)


def test_restriction_removes_escape():
    """Integrable TFIM, N = 4: double precision stops at the exact K = 39."""
    N = 4
    A, v0, _ = pauli_subspace(*tfim_terms(N, 1.0, 0.0, 0.0, 0.0), {string({2: "z"}): 1.0})
    res = bi_lanczos(A, v0, reorth="full2")
    assert res.K == 39 == exact_krylov_dimension_hermitian(A, v0)
    L = lindbladian(tfim_hamiltonian(N, 1.0, 0.0), [])
    dd = bi_lanczos_dd(L, vec(site_op("z", 2, N)), kmax=60)
    assert dd.K == 39 and np.allclose(res.c, dd.c, atol=1e-9)
    n, *_ = sensitivity_horizon(A, v0, reorth="full2")
    assert n is None


def test_operator_error_bound_and_step_noise():
    N = 4
    L = lindbladian(tfim_hamiltonian(N, 1.0, 0.0), tfim_jump_operators(N, 0.01, 0.01))
    v0 = vec(site_op("z", 2, N))
    res = bi_lanczos(L, v0, kmax=25, reorth="full2", keep_basis=True)
    t = np.linspace(0, 6, 601)
    phi, P, K = krylov_dynamics(res, t)
    exact = expm_multiply(1j * L, v0, start=0, stop=6, num=601)
    err = np.linalg.norm(exact - phi @ res.P, axis=1)
    b = operator_error_bound(L, res, t)
    assert np.all(err <= 1.001 * b + 1e-10) and err[-1] > 1e-8
    assert np.allclose(normalized_complexity(res, t), K / P)
    n, alln = step_noise_horizon(L, v0, kmax=60, reorth="full2")
    assert 25 <= n <= 45 and len(alln) == 3
