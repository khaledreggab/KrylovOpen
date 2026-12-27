"""Numerical-quality diagnostics for the N = 6 runs (not in the paper)."""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))  # run without installing
import numpy as np
from scipy.sparse.linalg import expm_multiply

from krylovopen import (bi_lanczos, exact_krylov_dimension_hermitian,
                        krylov_dynamics, lindbladian, site_op,
                        tfim_hamiltonian, tfim_jump_operators, vec)

N = 6
v0 = vec(site_op("z", 3, N))

# 1) closed integrable: exact Krylov dimension vs what the recursion gives
H = tfim_hamiltonian(N, 1.0, 0.0)
L = lindbladian(H, [])
print("closed integrable: exact K =", exact_krylov_dimension_hermitian(L, v0), flush=True)
H = tfim_hamiltonian(N, -1.05, 0.5)
L = lindbladian(H, [])
print("closed chaotic:    exact K =", exact_krylov_dimension_hermitian(L, v0), flush=True)

# 2) open chaotic: is the computed tridiagonal T faithful to L ?
H = tfim_hamiltonian(N, -1.05, 0.5)
L = lindbladian(H, tfim_jump_operators(N, 0.01, 0.01))
res = bi_lanczos(L, v0, reorth="full", keep_basis=True, verbose=1000)
P, Q, K = res.P, res.Q, res.K
print("open chaotic: K =", K, res.stop_reason, flush=True)
G = Q.conj() @ P.T
print("  max|Q^dag P - 1|      =", np.abs(G - np.eye(K)).max())
for m in (50, 200, 1000, K):
    Tm = (Q[:m].conj() @ (L @ P[:m].T))
    Td = res.tridiagonal().toarray()[:m, :m]
    print(f"  m={m:5d}: max|Q^dag L P - T| = {np.abs(Tm - Td).max():.2e}")
normp = np.linalg.norm(P, axis=1)
normq = np.linalg.norm(Q, axis=1)
print("  max |p_n||q_n| (condition of each pair) =", (normp * normq).max(),
      " at n =", int(np.argmax(normp * normq)))
times = np.array([0.0, 1.0, 5.0, 20.0, 50.0, 100.0])
phi, Pt, Kt = krylov_dynamics(res, times)
for k, t in enumerate(times):
    Ot = expm_multiply(1j * t * L, v0)
    exact = Q.conj() @ Ot
    print(f"  t={t:5.1f}: |phi_T - Q^dag O(t)| = {np.abs(phi[k]-exact).max():.2e}"
          f"   (O(t)|O(t)) = {np.vdot(Ot, Ot).real:.4e}   sum|phi|^2 = {Pt[k]:.4e}")
