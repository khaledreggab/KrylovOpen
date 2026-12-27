"""nHSYK + TFD (beta = 0): exact Krylov dimension vs double and double-double
bi-Lanczos, integrable q = 2 vs chaotic q = 4."""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))  # run without installing
import sys, time
import numpy as np
from krylovopen.syk import distinct_eigenvalues, nhsyk_hamiltonian, state_generator, tfd_state
from krylovopen import bi_lanczos, sensitivity_horizon
from krylovopen.highprec import bi_lanczos_dd, sensitivity_horizon_dd

N = int(sys.argv[1]); seeds = range(1, int(sys.argv[2]) + 1)
for q in (2, 4):
    for seed in seeds:
        H = nhsyk_hamiltonian(N, q, seed=seed)
        L, psi = state_generator(H), tfd_state(H)
        Kex = distinct_eigenvalues(H)
        kmax = Kex + 40
        t = time.time()
        rd = bi_lanczos(L, psi, reorth="full2", kmax=kmax)
        nd, _, _, _ = sensitivity_horizon(L, psi, kmax=kmax, reorth="full2", reference=rd)
        td = time.time() - t; t = time.time()
        rq = bi_lanczos_dd(L, psi, kmax=kmax)
        nq, _, _, _ = sensitivity_horizon_dd(L, psi, kmax=kmax, reference=rq)
        tq = time.time() - t
        print(f"N={N} q={q} seed={seed} K_exact={Kex} | double K={rd.K} ({rd.stop_reason}) n*={nd} "
              f"| DD K={rq.K} ({rq.stop_reason}) n*={nq}  [{td:.0f}s, {tq:.0f}s]", flush=True)
