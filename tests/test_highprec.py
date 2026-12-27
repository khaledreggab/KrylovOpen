"""
Tests for the double-double layer (krylovopen.ddarith) and bi_lanczos_dd (krylovopen.highprec).
Run:  pytest tests/
"""

from fractions import Fraction

import numpy as np

from krylovopen.ddarith import CDD, dd_add, dd_div, dd_mul, dd_sqrt, dd_sum
from krylovopen.highprec import bi_lanczos_dd, sensitivity_horizon_dd
from krylovopen import forward_error_onset
from krylovopen import (bi_lanczos, exact_krylov_dimension_hermitian,
                        sensitivity_horizon)
from test_core import CHAOTIC, INTEGRABLE, _setup


def _F(h, l):
    return Fraction(float(h)) + Fraction(float(l))


def test_dd_arithmetic_against_exact_rationals():
    """Every real DD operation is accurate to ~1e-31 relative (exact check
    with Python fractions)."""
    rng = np.random.default_rng(0)
    worst = 0.0
    for _ in range(200):
        a, b = rng.normal(size=2) * 10.0 ** rng.integers(-4, 4, size=2)
        al, bl = a * 1e-17, b * 1e-17
        A, B = _F(a, al), _F(b, bl)
        for (h, l), exact in ((dd_add(a, al, b, bl), A + B),
                             (dd_mul(a, al, b, bl), A * B),
                             (dd_div(a, al, b, bl), A / B)):
            worst = max(worst, abs(float((_F(h, l) - exact) / exact)))
        h, l = dd_sqrt(abs(a), abs(al))
        X = _F(abs(a), abs(al))
        worst = max(worst, abs(float((_F(h, l) ** 2 - X) / X)))
    x = rng.normal(size=1000)
    h, l = dd_sum(x, np.zeros_like(x))
    S = sum(Fraction(float(v)) for v in x)
    worst = max(worst, abs(float((_F(h, l) - S) / S)))
    assert worst < 1e-30


def test_dd_lanczos_matches_double_where_double_is_reliable():
    """Chaotic closed N=4: DD and double give the same chain (to ~1e-13),
    the same exact Krylov dimension, and a_n = 0 to ~1e-29."""
    L, v0 = _setup(4, 0.0, 0.0, **CHAOTIC)
    rd = bi_lanczos(L, v0, reorth="full2")
    rq = bi_lanczos_dd(L, v0)
    assert rq.K == rd.K == exact_krylov_dimension_hermitian(L, v0)
    assert rq.stop_reason == "exhausted"
    assert np.abs(rd.c - rq.c).max() < 1e-12
    assert np.abs(rq.a).max() < 1e-26


def test_dd_recovers_exact_krylov_dimension_where_double_escapes():
    """Integrable closed N=4: double precision escapes (a_n != 0 from n~34
    and never detects exhaustion); DD keeps a_n = 0 and stops exactly at the
    true dimension K = 39."""
    L, v0 = _setup(4, 0.0, 0.0, **INTEGRABLE)
    rd = bi_lanczos(L, v0, reorth="full2", kmax=120)
    assert rd.K == 120 and np.abs(rd.a).max() > 1.0
    rq = bi_lanczos_dd(L, v0, kmax=120)
    assert rq.stop_reason == "exhausted" and rq.K == 39
    assert np.abs(rq.a).max() < 1e-20


def test_dd_extends_reliability_horizon():
    """Integrable closed N=5 (true K = 90): the horizon n* moves from ~32
    in double to ~59 in DD."""
    L, v0 = _setup(5, 0.0, 0.0, **INTEGRABLE)
    nd, _, _, _ = sensitivity_horizon(L, v0, kmax=120, reorth="full2")
    nq, _, _, _ = sensitivity_horizon_dd(L, v0, kmax=120)
    assert nd is not None and nq is not None
    assert nq > nd + 20


def test_horizon_is_conservative_against_dd_reference():
    """The reliability horizon n* never exceeds the index at which the
    double-precision chain actually departs from a double-double reference
    (integrable TFIM, N = 4, open), and the chaotic chain shows no error."""
    L, v0 = _setup(4, 0.01, 0.01, **INTEGRABLE)
    rd = bi_lanczos(L, v0, reorth="full2", kmax=60)
    n_star, *_ = sensitivity_horizon(L, v0, kmax=60, reorth="full2", reference=rd)
    rq = bi_lanczos_dd(L, v0, kmax=60)
    n_err, _ = forward_error_onset(rd, rq)
    assert n_star is not None and n_err is not None and n_star <= n_err < 50
    L, v0 = _setup(4, 0.0, 0.0, **CHAOTIC)
    rd = bi_lanczos(L, v0, reorth="full2")
    rq = bi_lanczos_dd(L, v0)
    assert forward_error_onset(rd, rq)[0] is None


if __name__ == "__main__":
    import sys
    tests = [v for k, v in dict(globals()).items() if k.startswith("test_")]
    failed = 0
    for t in tests:
        try:
            t()
            print(f"PASS  {t.__name__}")
        except AssertionError as e:
            failed += 1
            print(f"FAIL  {t.__name__}  {e}")
    print(f"\n{len(tests) - failed}/{len(tests)} tests passed")
    sys.exit(1 if failed else 0)
