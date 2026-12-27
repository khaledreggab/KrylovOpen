"""
Reproduce the N = 6 open-TFIM results of
Bhattacharya, Nandy, Nath, Sahu, JHEP 12 (2023) 066 [arXiv:2303.04175]:

  Fig. 1  closed TFIM (alpha = gamma = 0): b_n and K(t)
  Fig. 2  open TFIM, alpha = gamma = 0.01: b_n (=|c_n|) and |a_n|
  Fig. 4a open TFIM, alpha = gamma = 0.01: K(t)

Initial operator sigma^z_3, N = 6; integrable (g=1, h=0), chaotic (g=-1.05, h=0.5).
Coefficients are cached in results/*.npz.   Usage:  python reproduce_bhattacharya2023.py
"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))  # run without installing

import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from krylovopen import (bi_lanczos, krylov_dynamics, lindbladian, site_op,
                        tfim_hamiltonian, tfim_jump_operators, vec)

N, SITE = 6, 3
REGIMES = {"integrable": dict(g=1.0, h=0.0), "chaotic": dict(g=-1.05, h=0.5)}
COLORS = {"integrable": "#c0392b", "chaotic": "#2c6fbb"}
OUT = "results"
os.makedirs(OUT, exist_ok=True)


def run(regime, alpha, gamma, reorth="full"):
    fn = f"{OUT}/N{N}_{regime}_a{alpha}_g{gamma}_{reorth}.npz"
    if os.path.exists(fn):
        d = np.load(fn)
        return {k: d[k] for k in d.files}
    H = tfim_hamiltonian(N, **REGIMES[regime])
    L = lindbladian(H, tfim_jump_operators(N, alpha, gamma))
    v0 = vec(site_op("z", SITE, N))
    print(f"[{regime}, alpha={alpha}, gamma={gamma}, {reorth}]  d = {L.shape[0]}", flush=True)
    res = bi_lanczos(L, v0, reorth=reorth, verbose=500)
    print(f"   K = {res.K}  ({res.stop_reason}),  {res.wall_time:.0f} s", flush=True)
    times = np.linspace(0, 100, 401)
    _, Pt, Kt = krylov_dynamics(res, times)
    out = dict(a=res.a, b=res.b, c=res.c, K=res.K, loss=res.biorth_loss,
               times=times, Pt=Pt, Kt=Kt, wall=res.wall_time)
    np.savez(fn, **out)
    return out


def main():
    closed = {r: run(r, 0.0, 0.0) for r in REGIMES}
    opened = {r: run(r, 0.01, 0.01) for r in REGIMES}

    fig, ax = plt.subplots(2, 3, figsize=(13, 7.5))
    # Fig. 1(a): closed b_n
    for r, d in closed.items():
        ax[0, 0].plot(np.arange(1, d["K"]), d["c"].real, ".", ms=1.5,
                      color=COLORS[r], label=f"{r} (K={int(d['K'])})")
    ax[0, 0].set(xlabel="n", ylabel="$b_n$", title="Closed TFIM (paper Fig. 1a)")
    ax[0, 0].legend(markerscale=6, fontsize=8)
    # Fig. 1(b): closed K(t)
    for r, d in closed.items():
        ax[0, 1].plot(d["times"], d["Kt"], color=COLORS[r], label=r)
        ax[0, 1].axhline(d["K"] / 2, ls="--", lw=0.8, color=COLORS[r])
    ax[0, 1].set(xlabel="t", ylabel="$K(t)$", title="Closed TFIM (paper Fig. 1b)")
    ax[0, 1].legend(fontsize=8)
    # loss of bi-orthogonality (diagnostic, not in the paper)
    for r, d in {**{f"closed {k}": v for k, v in closed.items()},
                 **{f"open {k}": v for k, v in opened.items()}}.items():
        ax[0, 2].semilogy(np.maximum(d["loss"], 1e-18), lw=0.6, label=r)
    ax[0, 2].set(xlabel="n", ylabel="residual overlap before correction",
                 title="Bi-orthogonality diagnostic")
    ax[0, 2].legend(fontsize=7)
    # Fig. 2(a,b): open b_n
    for r, d in opened.items():
        ax[1, 0].plot(np.arange(1, d["K"]), np.abs(d["c"]), ".", ms=1.5,
                      color=COLORS[r], label=f"{r} (K={int(d['K'])})")
    ax[1, 0].set(xlabel="n", ylabel="$|c_n| = |b_n|$",
                 title=r"Open TFIM, $\alpha=\gamma=0.01$ (paper Fig. 2a,b)")
    ax[1, 0].legend(markerscale=6, fontsize=8)
    # Fig. 2(c): |a_n|
    for r, d in opened.items():
        ax[1, 1].plot(np.abs(d["a"][:61]), "o-", ms=3, color=COLORS[r], label=r)
    ax[1, 1].set(xlabel="n", ylabel="$|a_n|$", title="Open TFIM (paper Fig. 2c)")
    ax[1, 1].legend(fontsize=8)
    # Fig. 4(a): open K(t)
    for r, d in opened.items():
        ax[1, 2].plot(d["times"], d["Kt"], color=COLORS[r], label=r)
    ax[1, 2].set(xlabel="t", ylabel="$K_o(t)$", title="Open TFIM (paper Fig. 4a)")
    ax[1, 2].legend(fontsize=8)
    fig.suptitle(f"Reproduction of Bhattacharya et al. (2023), N={N}, "
                 f"$O=\\sigma^z_{SITE}$, full re-biorthogonalisation", fontsize=11)
    fig.tight_layout()
    fig.savefig(f"{OUT}/reproduction_N{N}.png", dpi=150)
    print(f"saved {OUT}/reproduction_N{N}.png")

    print("\nSummary")
    for name, dd in (("closed", closed), ("open", opened)):
        for r, d in dd.items():
            print(f"  {name:6s} {r:10s} K={int(d['K']):5d}  max|a_n|={np.abs(d['a']).max():.3e}"
                  f"  K(t=100)={d['Kt'][-1]:8.1f}  P(t=100)={d['Pt'][-1]:.3e}  wall={float(d['wall']):.0f}s")


if __name__ == "__main__":
    sys.exit(main())
