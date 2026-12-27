"""
syk -- non-Hermitian SYK (nHSYK) model and TFD state, for
state (spread) Krylov complexity with the same bi-Lanczos engine.

Following Baggioli, Huh, Jeong, Jiang, Kim, Pedraza, arXiv:2508.13956, eq. (9):
    H = sum_{i1<...<iq} (J_{i1..iq} + i M_{i1..iq}) chi_{i1} ... chi_{iq},
    {chi_i, chi_j} = delta_ij,   <J^2> = <M^2> = (q-1)! / N^{q-1}.
Initial state: the non-Hermitian TFD state, eq. (5), built from the right
eigenvectors |n+> of H (each normalised to 1):
    |TFD(beta)> ~ (e^{-beta H/4} (x) e^{-beta H^dag/4}) sum_n |n+>|n+>.
Eq. (9) is used literally (no i^{q/2} prefactor).  Since the product of q
Majoranas is Hermitian for q = 0, 1 mod 4 and anti-Hermitian for q = 2, 3
mod 4, for q = 2 the J term is anti-Hermitian and the iM term Hermitian;
the model is non-Hermitian either way.

The state evolves with H (x) 1, so its Krylov space lies in span{|n+>|n+>}
and the exact Krylov dimension equals the number of distinct eigenvalues of H.
"""

from __future__ import annotations

from itertools import combinations
from math import factorial

import numpy as np
import scipy.linalg as sla
import scipy.sparse as sp

_X = np.array([[0, 1], [1, 0]], dtype=complex)
_Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
_Z = np.array([[1, 0], [0, -1]], dtype=complex)
_I = np.eye(2, dtype=complex)


def majoranas(N: int) -> list[np.ndarray]:
    """N Majorana operators on N/2 qubits (Jordan-Wigner), chi^2 = 1/2."""
    if N % 2:
        raise ValueError("N must be even")
    n = N // 2
    chis = []
    for k in range(n):
        for P in (_X, _Y):
            m = np.ones((1, 1), dtype=complex)
            for j in range(n):
                m = np.kron(m, _Z if j < k else (P if j == k else _I))
            chis.append(m / np.sqrt(2))
    return chis


def nhsyk_hamiltonian(N: int, q: int, seed: int = 0,
                      non_hermitian: bool = True) -> np.ndarray:
    """Dense nHSYK Hamiltonian, eq. (9) of Baggioli et al. (2025)."""
    rng = np.random.default_rng(seed)
    chis = majoranas(N)
    sigma = np.sqrt(factorial(q - 1) / N ** (q - 1))
    D = 2 ** (N // 2)
    H = np.zeros((D, D), dtype=complex)
    for idx in combinations(range(N), q):
        coup = rng.normal(0, sigma) + (1j * rng.normal(0, sigma) if non_hermitian else 0)
        term = chis[idx[0]]
        for i in idx[1:]:
            term = term @ chis[i]
        H += coup * term
    return H


def fermion_parity(N: int) -> np.ndarray:
    P = np.ones((1, 1), dtype=complex)
    for _ in range(N // 2):
        P = np.kron(P, _Z)
    return P


def tfd_state(H: np.ndarray, beta: float = 0.0) -> np.ndarray:
    """Normalised non-Hermitian TFD state, eq. (5), as a vector of length D^2
    (row-major, first factor = copy 1)."""
    _, R = np.linalg.eig(H)
    R = R / np.linalg.norm(R, axis=0)
    psi = sum(np.kron(R[:, n], R[:, n]) for n in range(H.shape[0]))
    if beta:
        A = sla.expm(-beta * H / 4)
        B = sla.expm(-beta * H.conj().T / 4)
        psi = np.kron(A, B) @ psi
    return psi / np.linalg.norm(psi)


def state_generator(H: np.ndarray) -> sp.csr_matrix:
    """H (x) 1 on the doubled Hilbert space, as a sparse matrix."""
    D = H.shape[0]
    return sp.kron(sp.csr_matrix(H), sp.identity(D, format="csr"), format="csr")


def distinct_eigenvalues(H: np.ndarray, tol: float = 1e-9) -> int:
    """Exact Krylov dimension of the TFD under H (x) 1: number of distinct
    eigenvalues of H (clusters closer than tol merged)."""
    w = np.linalg.eigvals(H)
    reps: list[complex] = []
    for z in w[np.argsort(w.real)]:
        if not any(abs(z - r) < tol for r in reps[-64:]):
            reps.append(z)
    return len(reps)
