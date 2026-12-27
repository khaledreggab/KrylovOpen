"""Quickstart: Krylov complexity of sigma^z_2 in the dissipative TFIM (N = 4),
with the reliability diagnostics that KrylovOpen adds."""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))  # run without installing
import numpy as np
from krylovopen import (bi_lanczos, krylov_dynamics, lindbladian,
                        sensitivity_horizon, sensitivity_horizon_dd, site_op,
                        tfim_hamiltonian, tfim_jump_operators, vec)

N = 4
H = tfim_hamiltonian(N, g=1.0, h=0.0)                    # integrable point
L = lindbladian(H, tfim_jump_operators(N, alpha=0.01, gamma=0.01))
O0 = vec(site_op("z", 2, N))

res = bi_lanczos(L, O0, kmax=120, reorth="full2", escape_check=10)
print(f"double precision : K = {res.K} ({res.stop_reason})")

n_star, _, _, _ = sensitivity_horizon(L, O0, kmax=120, reorth="full2")
print(f"reliability horizon n* (double)        = {n_star}")

n_star_dd, _, res_dd, _ = sensitivity_horizon_dd(L, O0, kmax=120)
print(f"reliability horizon n* (double-double) = {n_star_dd}")

t = np.linspace(0, 20, 5)
_, P, K = krylov_dynamics(res_dd, t)
for ti, Ki in zip(t, K):
    print(f"t = {ti:5.1f}   K(t) = {Ki:8.3f}")
