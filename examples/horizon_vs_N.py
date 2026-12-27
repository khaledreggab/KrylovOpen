"""Reliability horizon versus system size, integrable TFIM, O = sigma^z_{N//2}:
n* (double), actual error onset n_err (double vs double-double reference),
and n* of the double-double chain."""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))  # run without installing
import time
import numpy as np
from krylovopen import (bi_lanczos, forward_error_onset, lindbladian,
                        sensitivity_horizon, site_op, tfim_hamiltonian,
                        tfim_jump_operators, vec)
from krylovopen.highprec import sensitivity_horizon_dd

print(f"{'N':>2} {'case':>8} {'d':>6} {'n*_double':>9} {'n_err':>6} {'n*_DD':>6} {'time':>7}", flush=True)
for N in (4, 5, 6, 7):
    for name, (a, g) in (("closed", (0.0, 0.0)), ("open", (0.01, 0.01))):
        t0 = time.time()
        L = lindbladian(tfim_hamiltonian(N, 1.0, 0.0), tfim_jump_operators(N, a, g))
        v0 = vec(site_op("z", N // 2, N))
        kmax = 40 + 25 * N
        rd = bi_lanczos(L, v0, kmax=kmax, reorth="full2")
        nd, *_ = sensitivity_horizon(L, v0, kmax=kmax, reorth="full2", reference=rd)
        nq, _, rq, _ = sensitivity_horizon_dd(L, v0, kmax=kmax)
        ne, _ = forward_error_onset(rd, rq)
        print(f"{N:>2} {name:>8} {L.shape[0]:>6} {str(nd):>9} {str(ne):>6} {str(nq):>6} {time.time()-t0:>6.0f}s",
              flush=True)
