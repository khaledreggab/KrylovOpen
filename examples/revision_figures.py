"""Figures 7 and 8 of the paper (about 5 minutes).  Writes to figures/."""
import os as _os, sys as _sys
_here = _os.path.dirname(_os.path.abspath(__file__))
_sys.path[:0] = [_os.path.dirname(_here), _here]
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.sparse.linalg import expm_multiply
from krylovopen import *
from revision_tables import tfim_full, tfim_sub, xxz_full, xxz_sub

OUT = _os.path.join(_os.path.dirname(_here), "figures")
plt.rcParams.update({"font.size": 8, "axes.labelsize": 9, "axes.titlesize": 9, "legend.frameon": False,
                     "axes.spines.top": False, "axes.spines.right": False, "savefig.bbox": "tight"})
BLUE, ORANGE, GREEN, GREY = "#257de0", "#d9541e", "#00866b", "#6B6B6B"
floor = lambda y: np.maximum(y, 1e-17)

def change(fn, L, v, **k):
    _, d, r, _ = fn(L, v, **k)
    return floor(d / (1 + abs(r.a[:len(d)]) + abs(r.c[:len(d)])))

def save(fig, axes, name):
    for a, s in zip(axes, "ab"):
        a.set_title(f"({s})", loc="right", fontweight="bold")
    for ext in ("pdf", "png"):
        fig.savefig(f"{OUT}/{name}.{ext}", dpi=300)

def fig7():
    f, ax = plt.subplots(1, 2, figsize=(6.2, 2.9), layout="constrained", sharey=True)
    L, v = tfim_full(6, 3, .01, .01)
    ax[0].semilogy(change(sensitivity_horizon, L, v, kmax=200, reorth="full2"), color=ORANGE, label="matrix units, double")
    ax[0].semilogy(change(sensitivity_horizon_dd, L, v, kmax=130), color=GREY, ls="--", label="matrix units, double-double")
    ax[0].semilogy(change(sensitivity_horizon, *tfim_sub(6, 3, .01, .01), kmax=200, reorth="full2"), color=BLUE, ls="-.", label="Pauli strings, double")
    ax[1].semilogy(change(sensitivity_horizon, *restrict_to_support(*xxz_full(6, 0, 0, .5)), kmax=450, reorth="full2"), color=ORANGE, lw=1)
    ax[1].semilogy(change(sensitivity_horizon, *xxz_sub(6, 0, 0, .5), kmax=450, reorth="full2"), color=BLUE, lw=1, ls="-.")
    for a, t in zip(ax, ("TFIM, integrable, open", "XXZ, chaotic, closed")):
        a.axhline(1e-6, color="#444", ls=":", lw=1); a.set_xlabel("coefficient index $n$"); a.set_title(t, loc="left")
    ax[0].set_ylabel("relative change of $a_n$, $c_n$"); ax[0].set_ylim(3e-18, 1e4)
    f.legend(loc="outside lower center", ncols=3)
    save(f, ax, "fig7_representation")

def fig8():
    L, v = tfim_full(5, 2, .01, .01); A, w = tfim_sub(5, 2, .01, .01); t = np.linspace(0, 20, 2001)
    r = bi_lanczos(L, v, kmax=100, reorth="full2", keep_basis=True)
    phi, P, K = krylov_dynamics(r, t); _, P0, K0 = krylov_dynamics(bi_lanczos(A, w, reorth="full2"), t)
    err = np.linalg.norm(expm_multiply(1j * L, v, start=0, stop=20, num=2001) - phi @ r.P, axis=1)
    _, est = complexity_error(L, v, t, kmax=100, reorth="full2", reference=r)
    rel = lambda x, y: floor(abs(x - y)[1:] / np.maximum(y[1:], 1e-12))
    f, ax = plt.subplots(1, 2, figsize=(6.2, 2.7), layout="constrained")
    ax[0].semilogy(t[1:], floor(operator_error_bound(L, r, t)[1:]), color=GREY, ls="--", label="a posteriori bound")
    ax[0].semilogy(t[1:], floor(err[1:]), color=BLUE, label="actual error"); ax[0].set_ylabel("error of $O(t)$")
    ax[1].semilogy(t[1:], rel(K, K0), color=ORANGE, label="$K(t)$")
    ax[1].semilogy(t[1:], rel(K / P, K0 / P0), color=GREEN, ls="-.", label="$K(t)/P_K(t)$")
    ax[1].semilogy(t[1:], floor(est[1:]), color=GREY, ls="--", label="$K(t)$, noise estimate")
    ax[1].axhline(.01, color="#444", ls=":", lw=1); ax[1].set_ylabel("relative error")
    for a in ax:
        a.set_xlabel("time $t$"); a.set_xlim(0, 20); a.set_ylim(1e-17, 1e2); a.legend(loc="lower right")
    save(f, ax, "fig8_errors")

if __name__ == "__main__":
    fig7(); fig8()
