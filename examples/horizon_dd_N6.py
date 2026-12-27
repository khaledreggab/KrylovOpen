"""Double vs double-double reliability horizon, integrable TFIM N=6,
alpha=gamma=0.01 (settings of Bhattacharya et al. 2023)."""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))  # run without installing
import time
import os
import numpy as np
from krylovopen import (lindbladian, sensitivity_horizon, site_op,
                        tfim_hamiltonian, tfim_jump_operators, vec)
from krylovopen.highprec import sensitivity_horizon_dd
os.makedirs("results", exist_ok=True)
N, KMAX = 6, 110
v0 = vec(site_op("z", 3, N))
L = lindbladian(tfim_hamiltonian(N, 1.0, 0.0), tfim_jump_operators(N, 0.01, 0.01))
t = time.time()
nd, dd_, _, _ = sensitivity_horizon(L, v0, kmax=KMAX, reorth="full2")
print(f"double       n* = {nd}   ({time.time()-t:.0f}s)", flush=True)
t = time.time()
nq, dq, rq, _ = sensitivity_horizon_dd(L, v0, kmax=KMAX, verbose=20)
print(f"double-double n* = {nq}   ({time.time()-t:.0f}s)", flush=True)
np.savez("results/horizon_dd_N6.npz", diff_double=dd_, diff_dd=dq, n_double=nd,
         n_dd=-1 if nq is None else nq)
