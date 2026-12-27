"""Wall time of the first 200 bi-Lanczos steps (double, two passes) and of
the first 100 steps in double-double, dissipative TFIM, for N = 4, 5, 6."""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))  # run without installing
import time
import numpy as np
from krylovopen import (bi_lanczos, bi_lanczos_dd, lindbladian, site_op,
                        tfim_hamiltonian, tfim_jump_operators, vec)

print(f"{'N':>2} {'d':>6} {'double 200 steps':>18} {'DD 100 steps':>14} {'basis memory, K=d':>20}")
for N in (4, 5, 6):
    L = lindbladian(tfim_hamiltonian(N, -1.05, 0.5), tfim_jump_operators(N, 0.01, 0.01))
    v0 = vec(site_op("z", 2, N))
    d = L.shape[0]
    t = time.perf_counter(); bi_lanczos(L, v0, kmax=200, reorth="full2"); td = time.perf_counter() - t
    t = time.perf_counter(); bi_lanczos_dd(L, v0, kmax=100); tq = time.perf_counter() - t
    mem = 2 * d * d * 16 / 1e9   # P and Q, complex128, full Krylov dimension
    print(f"{N:>2} {d:>6} {td:>16.2f} s {tq:>12.1f} s {mem:>17.3f} GB", flush=True)
