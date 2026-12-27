"""Figure: sensitivity of Lanczos coefficients to round-off-sized changes of O(0),
N = 6, settings of Bhattacharya et al. (2023).  Two perturbation sizes per case:
linear scaling with delta = ill-conditioning, delta-independent O(1) = escape."""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))  # run without installing
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import os
import numpy as np
from krylovopen import (bi_lanczos, lindbladian, sensitivity_horizon, site_op,
                        tfim_hamiltonian, tfim_jump_operators, vec)

os.makedirs("results", exist_ok=True)
N, KMAX = 6, 300
v0 = vec(site_op("z", 3, N))
fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
for ax, (regime, (g, h)) in zip(axes, {"integrable": (1.0, 0.0),
                                      "chaotic": (-1.05, 0.5)}.items()):
    for (alpha, gamma), ls in (((0.0, 0.0), "-"), ((0.01, 0.01), "--")):
        L = lindbladian(tfim_hamiltonian(N, g, h), tfim_jump_operators(N, alpha, gamma))
        ref = bi_lanczos(L, v0, kmax=KMAX, reorth="full")
        for delta, col in ((1e-14, "#2c6fbb"), (1e-10, "#c0392b")):
            n_star, diff, _, _ = sensitivity_horizon(L, v0, kmax=KMAX, reorth="full",
                                                    delta=delta, reference=ref)
            ax.semilogy(np.maximum(diff, 1e-18), ls, color=col, lw=1,
                        label=fr"$\alpha=\gamma={alpha}$, $\delta={delta:g}$, $n^*={n_star}$")
            print(regime, alpha, delta, n_star, flush=True)
    ax.axhline(1e-6, color="k", lw=0.6, ls=":")
    ax.set(title=f"{regime} TFIM, N={N}", xlabel="n",
           ylabel=r"$|a_n-a'_n|+||c_n|-|c'_n||$")
    ax.legend(fontsize=7)
fig.tight_layout()
fig.savefig("results/sensitivity_N6.png", dpi=150)
print("saved results/sensitivity_N6.png")
