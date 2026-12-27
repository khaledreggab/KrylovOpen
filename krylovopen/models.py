"""Spin-chain operators and the benchmark models (open TFIM, XXZ)."""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp


_SX = sp.csr_matrix(np.array([[0, 1], [1, 0]], dtype=complex))
_SY = sp.csr_matrix(np.array([[0, -1j], [1j, 0]], dtype=complex))
_SZ = sp.csr_matrix(np.array([[1, 0], [0, -1]], dtype=complex))
_SP = sp.csr_matrix(np.array([[0, 1], [0, 0]], dtype=complex))  # (sx + i sy)/2
_SM = sp.csr_matrix(np.array([[0, 0], [1, 0]], dtype=complex))  # (sx - i sy)/2
_ID2 = sp.identity(2, dtype=complex, format="csr")
PAULI = {"x": _SX, "y": _SY, "z": _SZ, "+": _SP, "-": _SM}


def site_op(op: str | sp.spmatrix, site: int, N: int) -> sp.csr_matrix:
    """Single-site operator acting on `site` (1-based, as in the paper)."""
    o = PAULI[op] if isinstance(op, str) else sp.csr_matrix(op)
    out = sp.identity(1, dtype=complex, format="csr")
    for j in range(1, N + 1):
        out = sp.kron(out, o if j == site else _ID2, format="csr")
    return out


def tfim_hamiltonian(N: int, g: float, h: float) -> sp.csr_matrix:
    """H = - sum_j sz_j sz_{j+1} - g sum_j sx_j - h sum_j sz_j (open chain), eq. (3.3)."""
    D = 2**N
    H = sp.csr_matrix((D, D), dtype=complex)
    for j in range(1, N):
        H -= site_op("z", j, N) @ site_op("z", j + 1, N)
    for j in range(1, N + 1):
        H -= g * site_op("x", j, N) + h * site_op("z", j, N)
    return H.tocsr()


def tfim_jump_operators(N: int, alpha: float, gamma: float) -> list[sp.csr_matrix]:
    """Boundary amplitude damping (alpha) and bulk dephasing (gamma), eq. (3.4)."""
    Ls = []
    if alpha > 0:
        sa = np.sqrt(alpha)
        Ls += [sa * site_op("+", 1, N), sa * site_op("-", 1, N),
               sa * site_op("+", N, N), sa * site_op("-", N, N)]
    if gamma > 0:
        sg = np.sqrt(gamma)
        Ls += [sg * site_op("z", j, N) for j in range(1, N + 1)]
    return Ls


def xxz_hamiltonian(N: int, J: float = 1.0, Jzz: float = 0.5, eps: float = 0.0,
                    defect_site: int | None = None) -> sp.csr_matrix:
    """Open XXZ chain with an optional single-site defect, eqs. (B.1)-(B.2) of
    Bhattacharya et al. (2023), S^a = sigma^a / 2:
        H = sum_i J (S^x_i S^x_{i+1} + S^y_i S^y_{i+1}) + Jzz S^z_i S^z_{i+1}
            + eps * S^z_{defect_site}.
    eps = 0 is integrable (Bethe ansatz); eps = 0.5 is the paper's chaotic
    point.  The paper does not state J, Jzz: we take J = 1, Jzz = 0.5.
    Default defect_site = N // 2 (the paper: 'middle of the chain')."""
    D = 2**N
    H = sp.csr_matrix((D, D), dtype=complex)
    for i in range(1, N):
        H += (J / 4) * (site_op("x", i, N) @ site_op("x", i + 1, N)
                        + site_op("y", i, N) @ site_op("y", i + 1, N))
        H += (Jzz / 4) * (site_op("z", i, N) @ site_op("z", i + 1, N))
    if eps != 0.0:
        H += (eps / 2) * site_op("z", defect_site or N // 2, N)
    return H.tocsr()


def xxz_jump_operators(N: int, alpha: float, gamma: float) -> list[sp.csr_matrix]:
    """Symmetry-preserving jumps of eq. (B.5): boundary flip-flop operators
    L_1 = sqrt(alpha) (sx_1 sx_2 + sy_1 sy_2), L_N = same on (N-1, N),
    and bulk dephasing sqrt(gamma) sz_j.  All commute with total S^z."""
    Ls = []
    if alpha > 0:
        sa = np.sqrt(alpha)
        for i, k in ((1, 2), (N - 1, N)):
            Ls.append(sa * (site_op("x", i, N) @ site_op("x", k, N)
                            + site_op("y", i, N) @ site_op("y", k, N)))
    if gamma > 0:
        sg = np.sqrt(gamma)
        Ls += [sg * site_op("z", j, N) for j in range(1, N + 1)]
    return [L.tocsr() for L in Ls]


def total_sz(N: int) -> sp.csr_matrix:
    D = 2**N
    S = sp.csr_matrix((D, D), dtype=complex)
    for j in range(1, N + 1):
        S += 0.5 * site_op("z", j, N)
    return S.tocsr()

