"""
Figures for the KrylovOpen paper.  Usage:  python examples/paper_figures.py
Data are cached in figures/*.npz; delete a file to recompute it.

fig1  loss of bi-orthogonality: no / one / two re-biorthogonalisation passes
fig2  escape detector: spectral-node count vs step, integrable vs chaotic
fig3  coefficient sensitivity to round-off-sized perturbations, two deltas
fig4  reliability horizon, double vs double-double
fig5  Krylov probability sum|phi_n|^2 vs physical norm
fig6  K(t) from the double and double-double chains, reliability times
"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))  # run without installing

import os
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from krylovopen import (bi_lanczos, exact_krylov_dimension_hermitian,
                        krylov_dynamics, reliability_time, truncate,
                        lindbladian, norm_reliability, sensitivity_horizon,
                        sensitivity_horizon_dd, site_op, spectral_node_count,
                        tfim_hamiltonian, tfim_jump_operators, vec)

OUT = "figures"
os.makedirs(OUT, exist_ok=True)

# validated categorical slots (light surface), see README of the figures
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
INTEGRABLE, CHAOTIC = dict(g=1.0, h=0.0), dict(g=-1.05, h=0.5)

plt.rcParams.update({
    "font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9,
    "legend.fontsize": 8, "xtick.labelsize": 8, "ytick.labelsize": 8,
    "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
    "ytick.color": INK2, "text.color": INK, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.6, "axes.spines.top": False,
    "axes.spines.right": False, "lines.linewidth": 1.5, "legend.frameon": False,
    "savefig.bbox": "tight", "savefig.dpi": 300,
})


def setup(N, alpha, gamma, pars, site):
    L = lindbladian(tfim_hamiltonian(N, **pars), tfim_jump_operators(N, alpha, gamma))
    return L, vec(site_op("z", site, N))


def cached(name, fn):
    path = f"{OUT}/{name}.npz"
    if not os.path.exists(path):
        t = time.time()
        np.savez(path, **fn())
        print(f"  computed {name} in {time.time() - t:.0f}s", flush=True)
    d = np.load(path)
    return {k: d[k] for k in d.files}


def save(fig, name):
    fig.savefig(f"{OUT}/{name}.pdf")
    fig.savefig(f"{OUT}/{name}.png")
    plt.close(fig)
    print(f"saved {OUT}/{name}.pdf/.png", flush=True)


def panel_label(ax, s):
    ax.text(-0.14, 1.04, s, transform=ax.transAxes, fontweight="bold", va="bottom")


# ---------------------------------------------------------------- fig 1
def data_fig1():
    L, v0 = setup(5, 0.01, 0.01, CHAOTIC, 3)
    out = {}
    for mode in ("none", "full", "full2"):
        out[mode] = bi_lanczos(L, v0, kmax=300, reorth=mode, monitor=True).biorth_loss
    return out


def fig1():
    d = cached("fig1_biorth_loss", data_fig1)
    fig, ax = plt.subplots(figsize=(3.4, 2.5))
    for mode, col, ls, lab in (("none", ORANGE, "-", "no re-biorthogonalisation"),
                               ("full", BLUE, "-", "one pass"),
                               ("full2", AQUA, "--", "two passes")):
        y = np.maximum(d[mode][1:], 1e-17)
        ax.semilogy(np.arange(1, len(y) + 1), y, ls, color=col, label=lab)
    ax.set(xlabel="Krylov step $n$", ylabel="overlap of new residual\nwith previous basis",
           ylim=(1e-17, 10))
    ax.legend(loc="center right")
    ax.set_title("Chaotic TFIM, $N=5$, $\\alpha=\\gamma=0.01$", color=INK2)
    save(fig, "fig1_biorth_loss")


# ---------------------------------------------------------------- fig 2
def data_fig2():
    out = {}
    for name, pars in (("integrable", INTEGRABLE), ("chaotic", CHAOTIC)):
        L, v0 = setup(5, 0.0, 0.0, pars, 2)
        res = bi_lanczos(L, v0, kmax=260, reorth="full2")
        js = np.arange(5, res.K + 1, 5)
        nodes = [spectral_node_count(res.a[:j], res.b[: j - 1], res.c[: j - 1]) for j in js]
        out[name + "_j"], out[name + "_nodes"] = js, np.array(nodes)
        out[name + "_Kexact"] = exact_krylov_dimension_hermitian(L, v0)
    return out


def fig2():
    d = cached("fig2_escape_detector", data_fig2)
    fig, ax = plt.subplots(figsize=(3.4, 2.6))
    jmax = max(d["integrable_j"].max(), d["chaotic_j"].max())
    ax.plot([0, jmax], [0, jmax], ":", color=INK2, lw=1)
    ax.text(jmax * 0.30, jmax * 0.47, "count = $j$", color=INK2, rotation=40, fontsize=7)
    for name, col, ls in (("chaotic", BLUE, "-"), ("integrable", ORANGE, "-")):
        ax.plot(d[name + "_j"], d[name + "_nodes"], ls, color=col, marker="o", ms=3,
                label=f"{name} (exact $K$ = {int(d[name + '_Kexact'])})")
    Kint = int(d["integrable_Kexact"])
    ax.axhline(Kint, color=ORANGE, lw=0.8, ls="--")
    ax.text(jmax * 0.98, Kint - 14, f"exact $K$ = {Kint}", color=INK2, ha="right", fontsize=7)
    ax.set(xlabel="Krylov step $j$", ylabel="spectral nodes of $T_j$ with weight $>10^{-10}$",
           xlim=(0, jmax), ylim=(0, jmax))
    ax.legend(loc="upper left")
    ax.set_title("Closed TFIM, $N=5$, $O=\\sigma^z_2$, double precision", color=INK2)
    save(fig, "fig2_escape_detector")


# ---------------------------------------------------------------- fig 3
def data_fig3():
    out = {}
    for name, pars in (("integrable", INTEGRABLE), ("chaotic", CHAOTIC)):
        L, v0 = setup(6, 0.01, 0.01, pars, 3)
        ref = bi_lanczos(L, v0, kmax=200, reorth="full")
        for tag, delta in (("d14", 1e-14), ("d10", 1e-10)):
            ns, diff, _, _ = sensitivity_horizon(L, v0, kmax=200, reorth="full",
                                                 delta=delta, reference=ref)
            out[f"{name}_{tag}"] = diff
            out[f"{name}_{tag}_nstar"] = -1 if ns is None else ns
    return out


def fig3():
    d = cached("fig3_sensitivity", data_fig3)
    fig, axes = plt.subplots(1, 2, figsize=(6.8, 2.6), sharey=True)
    for ax, name, lab in zip(axes, ("integrable", "chaotic"), ("(a)", "(b)")):
        for tag, col, ls, dl in (("d14", BLUE, "-", "$\\delta=10^{-14}$"),
                                 ("d10", ORANGE, "--", "$\\delta=10^{-10}$")):
            y = np.maximum(d[f"{name}_{tag}"], 1e-18)
            ns = int(d[f"{name}_{tag}_nstar"])
            ax.semilogy(y, ls, color=col, lw=1.2,
                        label=f"{dl}: $n^*$ = {ns if ns >= 0 else 'none'}")
        ax.axhline(1e-6, color=INK2, lw=0.8, ls=":")
        ax.set(xlabel="$n$", title=f"{name} TFIM, $N=6$, $\\alpha=\\gamma=0.01$")
        ax.title.set_color(INK2)
        ax.legend(loc="lower right" if name == "integrable" else "upper right")
        panel_label(ax, lab)
    axes[0].set_ylabel("$|a_n-a_n'|+||c_n|-|c_n'||$")
    axes[0].text(195, 2e-6, "threshold", color=INK2, fontsize=7, ha="right")
    save(fig, "fig3_sensitivity")


# ---------------------------------------------------------------- fig 4
def data_fig4():
    L, v0 = setup(6, 0.01, 0.01, INTEGRABLE, 3)
    nd, dd_, _, _ = sensitivity_horizon(L, v0, kmax=120, reorth="full2")
    nq, dq, _, _ = sensitivity_horizon_dd(L, v0, kmax=120)
    return dict(double=dd_, dd=dq, n_double=-1 if nd is None else nd,
                n_dd=-1 if nq is None else nq)


def fig4():
    d = cached("fig4_horizon_double_vs_dd", data_fig4)
    fig, ax = plt.subplots(figsize=(3.4, 2.5))
    for key, col, ls, lab in (("double", BLUE, "-", "double (16 digits)"),
                              ("dd", ORANGE, "-", "double-double (32 digits)")):
        y = np.maximum(d[key], 1e-33)
        ax.semilogy(y, ls, color=col, label=lab)
        ns = int(d["n_" + key])
        if ns >= 0:
            ax.axvline(ns, color=col, lw=0.8, ls="--")
            ax.text(ns + 1.5, 1e-11, f"$n^*$ = {ns}", color=INK2, fontsize=7)
    ax.axhline(1e-6, color=INK2, lw=0.8, ls=":")
    ax.set(xlabel="$n$", ylabel="coefficient change under\nround-off-sized perturbation",
           ylim=(1e-33, 1e4))
    ax.legend(loc="center left", bbox_to_anchor=(0.0, 0.40))
    ax.set_title("Integrable TFIM, $N=6$, $\\alpha=\\gamma=0.01$", color=INK2)
    save(fig, "fig4_horizon_double_vs_dd")


# ---------------------------------------------------------------- fig 5
def data_fig5():
    L, v0 = setup(5, 0.01, 0.01, CHAOTIC, 3)
    res = bi_lanczos(L, v0, reorth="full2", keep_basis=True)
    t = np.linspace(0, 100, 201)
    PK, Pphys, tstar = norm_reliability(res, t)
    return dict(t=t, PK=PK, Pphys=Pphys, tstar=tstar,
                cond=res.info["pair_cond"].max(), K=res.K)


def fig5():
    d = cached("fig5_norm", data_fig5)
    fig, ax = plt.subplots(figsize=(3.4, 2.5))
    ax.semilogy(d["t"], d["Pphys"], "-", color=BLUE, label="physical norm $(O(t)|O(t))$")
    ax.semilogy(d["t"], d["PK"], "--", color=ORANGE, label="$\\sum_n |\\varphi_n(t)|^2$")
    ts = float(d["tstar"])
    if np.isfinite(ts):
        ax.axvline(ts, color=INK2, lw=0.8, ls=":")
        ax.text(ts + 2, 3e-2, f"$t^*$ = {ts:g}", color=INK2, fontsize=7)
    ax.set(xlabel="$t$", ylabel="norm", ylim=(2e-5, 3))
    ax.legend(loc="lower left")
    ax.set_title("Chaotic TFIM, $N=5$, $\\alpha=\\gamma=0.01$", color=INK2)
    save(fig, "fig5_norm")


# ---------------------------------------------------------------- fig 6
def data_fig6():
    t = np.linspace(0, 60, 241)
    out = {"t": t}
    for name, (a, g) in (("closed", (0.0, 0.0)), ("open", (0.01, 0.01))):
        L, v0 = setup(6, a, g, INTEGRABLE, 3)
        rd = bi_lanczos(L, v0, kmax=400, reorth="full2")
        nd, *_ = sensitivity_horizon(L, v0, kmax=400, reorth="full2", reference=rd)
        nq, _, rq, _ = sensitivity_horizon_dd(L, v0, kmax=120)
        nq = rq.K if nq is None else nq
        _, _, Kd = krylov_dynamics(rd, t)
        _, _, Kq = krylov_dynamics(truncate(rq, nq), t)
        tKd, _ = reliability_time(rd, nd, t)
        tKq, _ = reliability_time(rq, nq, t)
        out.update({f"{name}_Kd": Kd, f"{name}_Kq": Kq, f"{name}_nd": nd,
                    f"{name}_nq": nq, f"{name}_tKd": tKd, f"{name}_tKq": tKq})
        if a == 0:
            out["Kexact"] = exact_krylov_dimension_hermitian(L, v0)
    return out


def fig6():
    d = cached("fig6_complexity_reliability", data_fig6)
    t = d["t"]
    fig, axes = plt.subplots(1, 2, figsize=(6.8, 2.7), sharey=True)
    for ax, name, lab in zip(axes, ("closed", "open"), ("(a)", "(b)")):
        tKq = float(d[f"{name}_tKq"])
        Kd = np.where(np.isfinite(d[f"{name}_Kd"]), d[f"{name}_Kd"], np.nan)
        ax.semilogy(t, np.maximum(Kd, 1e-2), "-", color=BLUE,
                    label="double precision, 400 steps")
        mask = t <= tKq
        ax.semilogy(t[mask], np.maximum(d[f"{name}_Kq"][mask], 1e-2), "--",
                    color=ORANGE, label=f"double-double, first {int(d[name + '_nq'])}")
        for key, col in (("tKd", BLUE), ("tKq", ORANGE)):
            ax.axvline(float(d[f"{name}_{key}"]), color=col, lw=0.8, ls=":")
        ax.text(float(d[f"{name}_tKd"]) + 0.8, 3e-2,
                f"$t_K$ = {float(d[name + '_tKd']):g}", color=INK2, fontsize=7)
        ax.text(tKq + 0.8, 3e-1, f"$t_K$ = {tKq:g}", color=INK2, fontsize=7)
        if name == "closed":
            Kmax = int(d["Kexact"]) - 1
            ax.axhline(Kmax, color=INK2, lw=0.8, ls="--")
            ax.text(59, Kmax / 3.2, f"upper bound $K-1$ = {Kmax}", color=INK2,
                    fontsize=7, ha="right")
        ax.set(xlabel="$t$", ylim=(1e-2, 1e8),
               title=f"integrable TFIM, $N=6$, " + ("closed" if name == "closed"
                                                     else "$\\alpha=\\gamma=0.01$"))
        ax.title.set_color(INK2)
        ax.legend(loc="upper left")
        panel_label(ax, lab)
    axes[0].set_ylabel("Krylov complexity $K(t)$")
    save(fig, "fig6_complexity_reliability")


if __name__ == "__main__":
    for f in (fig1, fig2, fig3, fig4, fig5, fig6):
        f()
