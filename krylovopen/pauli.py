"""Restriction of a Lindbladian to the invariant subspace of reachable Pauli strings.

A Pauli string on N spins is stored as two bit masks (x, z); the Hermitian
string is P(x, z) = i^{|x & z|} X^x Z^z, and the strings are orthonormal for
(A|B) = Tr(A^dag B)/Tr(1).  Starting from the strings of O(0), the closure
under the action of L_o is generated exactly (integer arithmetic on the masks),
and L_o is assembled directly on it.

The span V of these strings satisfies L_o V <= V, so all moments
(O| L_o^n |O), and therefore all bi-Lanczos coefficients, are those of the full
operator space.  Round-off, however, can no longer leave V.

The restriction helps when V is not much larger than the Krylov space, as for
the integrable TFIM.  It does not use symmetries that are not diagonal in the
Pauli basis: for the XXZ chain V contains strings with Delta S^z != 0, which the
matrix-unit basis of `lindbladian` keeps structurally at zero, so that basis is
the better choice there.
"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp

Terms = dict  # {(x, z): complex coefficient}


def _pc(v: int) -> int:
    return bin(v).count("1")


def multiply(a, b):
    """Product of two Hermitian strings: P_a P_b = i^k P_c.  Returns (c, k)."""
    x1, z1 = a
    x2, z2 = b
    x3, z3 = x1 ^ x2, z1 ^ z2
    k = (_pc(x1 & z1) + _pc(x2 & z2) - _pc(x3 & z3) + 2 * _pc(z1 & x2)) % 4
    return (x3, z3), k


_I4 = (1, 1j, -1, -1j)


def string(ops: dict) -> tuple:
    """Mask pair of a string given as {site (1-based): 'x' | 'y' | 'z'}."""
    x = z = 0
    for site, o in ops.items():
        bit = 1 << (site - 1)
        if o in "xy":
            x |= bit
        if o in "yz":
            z |= bit
    return x, z


def tfim_terms(N, g, h, alpha, gamma):
    """(H, jumps, ) of the dissipative TFIM as Pauli sums."""
    H = {string({j: "z", j + 1: "z"}): -1.0 for j in range(1, N)}
    for j in range(1, N + 1):
        if g:
            H[string({j: "x"})] = -g
        if h:
            H[string({j: "z"})] = -h
    jumps = []
    if alpha > 0:
        s = np.sqrt(alpha) / 2
        for j in (1, N):
            for sign in (1j, -1j):
                jumps.append({string({j: "x"}): s, string({j: "y"}): sign * s})
    if gamma > 0:
        jumps += [{string({j: "z"}): np.sqrt(gamma)} for j in range(1, N + 1)]
    return H, jumps


def xxz_terms(N, J=1.0, Jzz=0.5, eps=0.0, alpha=0.0, gamma=0.0, defect_site=None):
    """(H, jumps) of the dissipative XXZ chain as Pauli sums."""
    H = {}
    for j in range(1, N):
        H[string({j: "x", j + 1: "x"})] = J / 4
        H[string({j: "y", j + 1: "y"})] = J / 4
        H[string({j: "z", j + 1: "z"})] = Jzz / 4
    if eps:
        H[string({defect_site or N // 2: "z"})] = eps / 2
    jumps = []
    if alpha > 0:
        for i in (1, N - 1):
            jumps.append({string({i: "x", i + 1: "x"}): np.sqrt(alpha),
                          string({i: "y", i + 1: "y"}): np.sqrt(alpha)})
    if gamma > 0:
        jumps += [{string({j: "z"}): np.sqrt(gamma)} for j in range(1, N + 1)]
    return H, jumps


def _action(H: Terms, jumps: list):
    """L_o[P_s] as a function s -> {string: coefficient}."""
    pairs = []            # conj(l_a) l_b  P_a . P_b
    anti = {}             # sum_k L_k^dag L_k as a Pauli sum
    for Lk in jumps:
        for a, la in Lk.items():
            for b, lb in Lk.items():
                w = np.conj(la) * lb
                pairs.append((a, b, w))
                c, k = multiply(a, b)
                anti[c] = anti.get(c, 0) + w * _I4[k]
    anti = {c: w for c, w in anti.items() if abs(w) > 1e-15}

    def apply(s):
        out = {}
        for a, h in H.items():                              # [H, P_s]
            c, k = multiply(a, s)
            _, k2 = multiply(s, a)
            if k != k2:
                out[c] = out.get(c, 0) + h * (_I4[k] - _I4[k2])
        for a, b, w in pairs:                               # -i L^dag P_s L
            m, k = multiply(a, s)
            c, k2 = multiply(m, b)
            out[c] = out.get(c, 0) - 1j * w * _I4[(k + k2) % 4]
        for a, w in anti.items():                           # +i/2 {L^dag L, P_s}
            c, k = multiply(a, s)
            _, k2 = multiply(s, a)
            v = 0.5j * w * (_I4[k] + _I4[k2])
            if v:
                out[c] = out.get(c, 0) + v
        # exact cancellations between jump terms are left as round-off zeros
        scale = max((abs(v) for v in out.values()), default=0.0)
        return {c: v for c, v in out.items() if abs(v) > 1e-14 * max(scale, 1e-300)}

    return apply


def pauli_subspace(H: Terms, jumps: list, O0: Terms, max_dim: int = 2_000_000):
    """
    Closure of the strings of O0 under L_o, and L_o restricted to it.

    Returns (A, v0, strings): A sparse (m x m), v0 the normalised initial
    vector, strings the ordered list of (x, z) masks.  A and v0 can be passed
    to bi_lanczos, sensitivity_horizon, bi_lanczos_dd, ... unchanged.
    """
    apply = _action(H, jumps)
    strings = list(O0)
    index = {s: i for i, s in enumerate(strings)}
    rows, cols, vals = [], [], []
    j = 0
    while j < len(strings):
        for c, v in apply(strings[j]).items():
            i = index.get(c)
            if i is None:
                i = index[c] = len(strings)
                strings.append(c)
                if i >= max_dim:
                    raise MemoryError(f"closure exceeds max_dim = {max_dim}")
            rows.append(i)
            cols.append(j)
            vals.append(v)
        j += 1
    m = len(strings)
    A = sp.csr_matrix((np.array(vals, dtype=complex), (rows, cols)), shape=(m, m))
    v0 = np.zeros(m, dtype=complex)
    for s, w in O0.items():
        v0[index[s]] = w
    return A, v0 / np.linalg.norm(v0), strings


def to_matrix(s, N: int) -> np.ndarray:
    """Dense matrix of a string (tests and small examples)."""
    P = {(0, 0): np.eye(2), (1, 0): np.array([[0, 1], [1, 0]]),
         (1, 1): np.array([[0, -1j], [1j, 0]]), (0, 1): np.diag([1.0, -1.0])}
    out = np.ones((1, 1), dtype=complex)
    for j in range(N):
        out = np.kron(out, P[(s[0] >> j & 1, s[1] >> j & 1)])
    return out
