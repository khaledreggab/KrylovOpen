"""Reliability horizon n* (sensitivity test) versus the actual error of the
double-precision chain, measured against a double-double reference.
For each case: n*_double, onset of actual error n_err, and n*_DD (the range
over which the reference itself is reliable)."""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))  # run without installing
import sys
import numpy as np
from krylovopen import (bi_lanczos, forward_error_onset, lindbladian,
                        sensitivity_horizon, site_op, tfim_hamiltonian,
                        tfim_jump_operators, vec, xxz_hamiltonian,
                        xxz_jump_operators)
from krylovopen.highprec import bi_lanczos_dd, sensitivity_horizon_dd
from krylovopen.syk import nhsyk_hamiltonian, state_generator, tfd_state

def tfim(N, site, a, g, pars):
    return (lindbladian(tfim_hamiltonian(N, *pars), tfim_jump_operators(N, a, g)),
            vec(site_op("z", site, N)))

def xxz(N, a, g, eps):
    return (lindbladian(xxz_hamiltonian(N, eps=eps), xxz_jump_operators(N, a, g)),
            vec(site_op("z", 2, N) + site_op("z", N - 1, N)))

def syk(N, q, seed):
    H = nhsyk_hamiltonian(N, q, seed=seed)
    return state_generator(H), tfd_state(H)

CASES = [
    ("TFIM int N=4 closed",      lambda: tfim(4, 2, 0, 0, (1.0, 0.0)), 80),
    ("TFIM int N=4 open 0.01",   lambda: tfim(4, 2, .01, .01, (1.0, 0.0)), 80),
    ("TFIM int N=5 closed",      lambda: tfim(5, 2, 0, 0, (1.0, 0.0)), 100),
    ("TFIM int N=6 open 0.01",   lambda: tfim(6, 3, .01, .01, (1.0, 0.0)), 110),
    ("XXZ int N=6 closed",       lambda: xxz(6, 0, 0, 0.0), 110),
    ("XXZ int N=6 open 0.01",    lambda: xxz(6, .01, .01, 0.0), 110),
    ("SYK q=2 N=12 seed 1",      lambda: syk(12, 2, 1), 100),
    ("SYK q=2 N=12 seed 2",      lambda: syk(12, 2, 2), 100),
]
print(f"{'case':26s} {'n*_double':>9s} {'n_err':>6s} {'n*_DD':>6s}", flush=True)
for name, build, kmax in CASES:
    L, v0 = build()
    rd = bi_lanczos(L, v0, kmax=kmax, reorth="full2")
    nd, *_ = sensitivity_horizon(L, v0, kmax=kmax, reorth="full2", reference=rd)
    nq, _, rq, _ = sensitivity_horizon_dd(L, v0, kmax=kmax)
    ne, _ = forward_error_onset(rd, rq)
    print(f"{name:26s} {str(nd):>9s} {str(ne):>6s} {str(nq):>6s}", flush=True)
