"""Heisenberg-picture Lindbladian superoperator and operator vectorisation.

Conventions follow Bhattacharya, Nandy, Nath, Sahu, JHEP 12 (2023) 066
[arXiv:2303.04175]:

    L_o[O] = [H, O] - i * sum_k ( L_k^dag O L_k - 1/2 {L_k^dag L_k, O} )
    O(t)   = exp(i L_o t) O(0)
    inner product (A|B) = Tr(A^dag B) / Tr(1)

Operators are vectorised row-major (numpy C order), so that
    vec(A X B) = kron(A, B^T) vec(X).
With this choice the Frobenius inner product is the Euclidean one
(up to the constant 1/Tr(1), which drops out of all Lanczos coefficients),
and the adjoint superoperator L_o^dag is the conjugate transpose matrix."""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp


def lindbladian(H: sp.spmatrix, jumps: list[sp.spmatrix]) -> sp.csr_matrix:
    """Matrix of L_o[.] = [H,.] - i sum_k (L_k^dag . L_k - 1/2 {L_k^dag L_k, .})
    acting on row-major vectorised operators."""
    D = H.shape[0]
    I = sp.identity(D, dtype=complex, format="csr")
    H = sp.csr_matrix(H)
    L = sp.kron(H, I) - sp.kron(I, H.T)
    for Lk in jumps:
        Lk = sp.csr_matrix(Lk)
        Ld = Lk.conj().T
        LdL = Ld @ Lk
        diss = sp.kron(Ld, Lk.T) - 0.5 * (sp.kron(LdL, I) + sp.kron(I, LdL.T))
        L = L - 1j * diss
    return L.tocsr()


def vec(O: sp.spmatrix | np.ndarray) -> np.ndarray:
    """Row-major vectorisation, normalised so that (O|O) = 1."""
    v = np.asarray(O.todense() if sp.issparse(O) else O, dtype=complex).ravel()
    return v / np.linalg.norm(v)

