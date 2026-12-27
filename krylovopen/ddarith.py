"""
ddarith.py -- vectorised complex double-double arithmetic on numpy arrays.

A real double-double (DD) number is an unevaluated sum hi + lo of two float64
with |lo| <= ulp(hi)/2, giving ~106 bits (~32 decimal digits).  A complex DD
(class CDD) stores four float64 arrays: re_hi, re_lo, im_hi, im_lo.  All
operations broadcast like numpy arrays, so whole vectors are processed at once.

Algorithms: Dekker (1971), Knuth TwoSum, and the QD library of Hida, Li and
Bailey (2001).  No dependencies beyond numpy.
"""

from __future__ import annotations

import numpy as np

_SPLIT = 134217729.0  # 2^27 + 1


# --------------------------------------------------------------------- real DD

def two_sum(a, b):
    s = a + b
    bb = s - a
    return s, (a - (s - bb)) + (b - bb)


def quick_two_sum(a, b):
    s = a + b
    return s, b - (s - a)


def _split(a):
    c = _SPLIT * a
    hi = c - (c - a)
    return hi, a - hi


def two_prod(a, b):
    p = a * b
    ah, al = _split(a)
    bh, bl = _split(b)
    return p, ((ah * bh - p) + ah * bl + al * bh) + al * bl


def dd_add(ah, al, bh, bl):
    s, e = two_sum(ah, bh)
    t, f = two_sum(al, bl)
    e = e + t
    s, e = quick_two_sum(s, e)
    e = e + f
    return quick_two_sum(s, e)


def dd_neg(ah, al):
    return -ah, -al


def dd_mul(ah, al, bh, bl):
    p, e = two_prod(ah, bh)
    e = e + (ah * bl + al * bh)
    return quick_two_sum(p, e)


def dd_div(ah, al, bh, bl):
    q1 = ah / bh
    rh, rl = dd_add(ah, al, *dd_neg(*dd_mul(bh, bl, q1, 0.0 * q1)))
    q2 = rh / bh
    rh, rl = dd_add(rh, rl, *dd_neg(*dd_mul(bh, bl, q2, 0.0 * q2)))
    q3 = rh / bh
    qh, ql = quick_two_sum(q1, q2)
    return dd_add(qh, ql, q3, 0.0 * q3)


def dd_sqrt(ah, al):
    s = np.sqrt(ah)
    # one Newton step: s + (a - s^2) / (2 s)
    sh, sl = two_prod(s, s)
    rh, rl = dd_add(ah, al, -sh, -sl)
    with np.errstate(divide="ignore", invalid="ignore"):
        corr = np.where(s > 0, rh / (2.0 * np.where(s > 0, s, 1.0)), 0.0)
    return quick_two_sum(s, corr)


def dd_sum(h, l, axis=0):
    """Pairwise DD summation along `axis` (error ~ log2(n) * 2^-104)."""
    h = np.moveaxis(np.asarray(h), axis, 0)
    l = np.moveaxis(np.asarray(l), axis, 0)
    while h.shape[0] > 1:
        if h.shape[0] % 2:
            pad = np.zeros((1,) + h.shape[1:])
            h = np.concatenate([h, pad])
            l = np.concatenate([l, pad])
        h, l = dd_add(h[0::2], l[0::2], h[1::2], l[1::2])
    return h[0], l[0]


# ------------------------------------------------------------------ complex DD

class CDD:
    """Complex double-double array (re_hi, re_lo, im_hi, im_lo)."""

    __slots__ = ("rh", "rl", "ih", "il")

    def __init__(self, rh, rl, ih, il):
        self.rh, self.rl, self.ih, self.il = rh, rl, ih, il

    # construction / conversion
    @classmethod
    def from_complex(cls, z):
        z = np.asarray(z, dtype=complex)
        zero = np.zeros(z.shape)
        return cls(z.real.copy(), zero, z.imag.copy(), zero.copy())

    @classmethod
    def zeros(cls, shape):
        return cls(*(np.zeros(shape) for _ in range(4)))

    def to_complex(self):
        return (self.rh + self.rl) + 1j * (self.ih + self.il)

    @property
    def shape(self):
        return np.shape(self.rh)

    def __getitem__(self, idx):
        return CDD(self.rh[idx], self.rl[idx], self.ih[idx], self.il[idx])

    def __setitem__(self, idx, val: "CDD"):
        self.rh[idx], self.rl[idx] = val.rh, val.rl
        self.ih[idx], self.il[idx] = val.ih, val.il

    def copy(self):
        return CDD(*(np.array(x, copy=True) for x in (self.rh, self.rl, self.ih, self.il)))

    # arithmetic
    def __add__(self, o: "CDD"):
        return CDD(*dd_add(self.rh, self.rl, o.rh, o.rl), *dd_add(self.ih, self.il, o.ih, o.il))

    def __neg__(self):
        return CDD(-self.rh, -self.rl, -self.ih, -self.il)

    def __sub__(self, o: "CDD"):
        return self + (-o)

    def conj(self):
        return CDD(self.rh, self.rl, -self.ih, -self.il)

    def __mul__(self, o: "CDD"):
        acr = dd_mul(self.rh, self.rl, o.rh, o.rl)
        bdi = dd_mul(self.ih, self.il, o.ih, o.il)
        adi = dd_mul(self.rh, self.rl, o.ih, o.il)
        bcr = dd_mul(self.ih, self.il, o.rh, o.rl)
        return CDD(*dd_add(*acr, *dd_neg(*bdi)), *dd_add(*adi, *bcr))

    def abs2(self):
        """|z|^2 as a real DD pair."""
        return dd_add(*dd_mul(self.rh, self.rl, self.rh, self.rl),
                      *dd_mul(self.ih, self.il, self.ih, self.il))

    def div_real(self, h, l):
        return CDD(*dd_div(self.rh, self.rl, h, l), *dd_div(self.ih, self.il, h, l))

    def __truediv__(self, o: "CDD"):
        return (self * o.conj()).div_real(*o.abs2())

    def sum(self, axis=0):
        return CDD(*dd_sum(self.rh, self.rl, axis), *dd_sum(self.ih, self.il, axis))

    def vdot(self, o: "CDD"):
        """sum(conj(self) * o) for 1-d arrays."""
        return (self.conj() * o).sum(axis=0)

    def norm2(self):
        h, l = self.abs2()
        return dd_sum(h, l, 0)


# ------------------------------------------------------- sparse matvec (ELL)

class ELLMatrix:
    """Complex float64 sparse matrix in ELLPACK form for DD matvecs.
    Matrix entries are taken as exact doubles; only the vector is DD."""

    def __init__(self, A):
        A = A.tocsr()
        n = A.shape[0]
        nnz_row = np.diff(A.indptr)
        w = int(nnz_row.max()) if n else 0
        cols = np.zeros((n, w), dtype=np.int64)
        vals = np.zeros((n, w), dtype=complex)
        for i in range(n):
            s, e = A.indptr[i], A.indptr[i + 1]
            cols[i, : e - s] = A.indices[s:e]
            vals[i, : e - s] = A.data[s:e]
        self.cols, self.shape = cols, A.shape
        self.vr, self.vi = vals.real.copy(), vals.imag.copy()

    def matvec(self, x: CDD) -> CDD:
        n, w = self.cols.shape
        acc = CDD.zeros(n)
        for k in range(w):
            c = self.cols[:, k]
            xk = CDD(x.rh[c], x.rl[c], x.ih[c], x.il[c])
            ak = CDD(self.vr[:, k], np.zeros(n), self.vi[:, k], np.zeros(n))
            acc = acc + ak * xk
        return acc
