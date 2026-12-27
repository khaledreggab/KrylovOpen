"""Dissipative XXZ (Appendix B of Bhattacharya et al. 2023) at N = 6:
exact Krylov dimension (closed), reliability horizon n* in double and
double-double, integrable (eps = 0) vs chaotic (eps = 0.5).
Operator O = S^z_2 + S^z_5 (the paper's S^z_i + S^z_{N-i+1})."""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))  # run without installing
import time
import numpy as np
from krylovopen import (exact_krylov_dimension_hermitian, lindbladian,
                        sensitivity_horizon, site_op, vec, xxz_hamiltonian,
                        xxz_jump_operators)
from krylovopen.highprec import sensitivity_horizon_dd

N, KMAX_D, KMAX_DD = 6, 400, 130
v0 = vec(site_op("z", 2, N) + site_op("z", N - 1, N))
rows = []
for name, eps in (("integrable", 0.0), ("chaotic", 0.5)):
    for alpha, gamma in ((0.0, 0.0), (0.01, 0.01)):
        L = lindbladian(xxz_hamiltonian(N, eps=eps), xxz_jump_operators(N, alpha, gamma))
        Kex = exact_krylov_dimension_hermitian(L, v0) if alpha == 0 else None
        t = time.time()
        nd, _, rd, _ = sensitivity_horizon(L, v0, kmax=KMAX_D, reorth="full2")
        td = time.time() - t
        t = time.time()
        nq, _, rq, _ = sensitivity_horizon_dd(L, v0, kmax=KMAX_DD)
        tq = time.time() - t
        first_a = int(np.argmax(np.abs(rd.a) > 1e-8)) if (alpha == 0 and (np.abs(rd.a) > 1e-8).any()) else None
        print(f"{name:10s} a=g={alpha:<5} K_exact={Kex}  K_double={rd.K} ({rd.stop_reason})  "
              f"first|a|>1e-8 (double)={first_a}  n*_double={nd}  "
              f"K_dd={rq.K} ({rq.stop_reason})  n*_dd={nq}  [{td:.0f}s, {tq:.0f}s]", flush=True)
