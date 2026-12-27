# KrylovOpen

**Reliability-aware bi-Lanczos for Krylov complexity in open and non-Hermitian quantum systems.**

Krylov complexity of Lindbladian (or non-Hermitian Hamiltonian) dynamics is computed with the bi-Lanczos algorithm. In finite precision this recursion loses bi-orthogonality, can *escape* the true Krylov space and keeps producing Lanczos coefficients that are no longer determined by the input, without any warning. KrylovOpen computes the coefficients **and tells you how many of them you can trust**.

## Features

- **bi-Lanczos** for any sparse non-Hermitian generator, with full two-sided re-biorthogonalisation of the residuals (one or two passes).
- **Escape detector**: counts the spectral nodes of the tridiagonal matrix carrying weight; stops when the count stalls.
- **Reliability horizon n\***: repeats the recursion from a round-off-sized perturbation of the initial vector (restricted to its symmetry sector) and reports the first coefficient that changes. Two perturbation sizes separate ill-conditioning from noise amplification.
- **Double-double arithmetic** (~32 significant digits) in pure NumPy, for a high-precision recursion that roughly doubles n\*.
- **Pauli-string restriction** (`pauli_subspace`): the exact invariant subspace reachable from O(0); removes the escape for the integrable TFIM.
- **Error measures**: a posteriori bound for O(t) (`operator_error_bound`), estimated error of K(t) (`complexity_error`), horizon under noise at every step (`step_noise_horizon`).
- **Norm check**: compares the Krylov probability Σ|φₙ|² with the physical norm of the evolved operator and reports the time t\* at which they separate.
- **Models**: dissipative transverse-field Ising (TFIM) and XXZ chains (operator complexity), non-Hermitian SYK with the TFD state (state complexity).

Dependencies: NumPy and SciPy only (Matplotlib for the example figures).

## Installation

From the archive submitted with the paper:

```bash
unzip KrylovOpen.zip
cd KrylovOpen
pip install -r requirements.txt   # NumPy, SciPy (+ Matplotlib, pytest)
pip install -e .                  # optional: the examples also run without installing
```

Requirements: Python >= 3.9, NumPy >= 1.22, SciPy >= 1.8. Tested with Python 3.13, NumPy 2.5.3 and SciPy 1.18.1 on Linux. No compiled code; runs on any platform with a Python interpreter.

## Quickstart

```python
import numpy as np
from krylovopen import (bi_lanczos, krylov_dynamics, lindbladian,
                        sensitivity_horizon, sensitivity_horizon_dd, site_op,
                        tfim_hamiltonian, tfim_jump_operators, vec)

N = 4
H = tfim_hamiltonian(N, g=1.0, h=0.0)                    # integrable point
L = lindbladian(H, tfim_jump_operators(N, alpha=0.01, gamma=0.01))
O0 = vec(site_op("z", 2, N))

res = bi_lanczos(L, O0, kmax=120, reorth="full2", escape_check=10)
n_star, *_ = sensitivity_horizon(L, O0, kmax=120, reorth="full2")
n_star_dd, _, res_dd, _ = sensitivity_horizon_dd(L, O0, kmax=120)

_, P, K = krylov_dynamics(res_dd, np.linspace(0, 20, 5))
```

Output of `python examples/quickstart.py`:

```text
double precision : K = 58 (escape)
reliability horizon n* (double)        = 30
reliability horizon n* (double-double) = 50
t =   0.0   K(t) =    0.000
t =   5.0   K(t) =   14.891
...
```

## Package layout

| Module | Content |
| --- | --- |
| `krylovopen.models` | spin operators, TFIM and XXZ Hamiltonians and jump operators |
| `krylovopen.syk` | non-Hermitian SYK Hamiltonian, Majoranas, TFD state |
| `krylovopen.lindblad` | Heisenberg-picture Lindbladian, row-major vectorisation |
| `krylovopen.bilanczos` | `bi_lanczos`, `hermitian_lanczos`, `spectral_node_count` |
| `krylovopen.highprec` | `bi_lanczos_dd`, `sensitivity_horizon_dd` |
| `krylovopen.ddarith` | complex double-double arithmetic, ELL sparse matvec |
| `krylovopen.pauli` | reachable Pauli strings, `pauli_subspace`, `tfim_terms`, `xxz_terms` |
| `krylovopen.dynamics` | Krylov wavefunction, probability, complexity, `reliability_time`, `truncate` |
| `krylovopen.diagnostics` | exact Krylov dimension, structural support, `sensitivity_horizon`, `forward_error_onset`, `norm_reliability` |

## Conventions

Following Bhattacharya, Nandy, Nath and Sahu, JHEP 12 (2023) 066:

- L_o[O] = [H, O] − i Σₖ (Lₖ† O Lₖ − ½{Lₖ†Lₖ, O}), with O(t) = exp(i L_o t) O(0);
- inner product (A|B) = Tr(A†B)/Tr(1); row-major vectorisation, vec(AXB) = (A ⊗ Bᵀ) vec(X);
- tridiagonal T = Q† L P with T[j, j] = aⱼ, T[j−1, j] = bⱼ, T[j+1, j] = cⱼ₊₁.

## Test run

```bash
pytest                          # 30 tests, about one minute
python examples/quickstart.py   # a few seconds
```

The reference outputs of both commands are in `test_run/` (`pytest_output.txt`, `quickstart_output.txt`); a correct installation reproduces the numbers of `quickstart_output.txt` exactly.

Every test compares against an exact or independent reference: the spectrum, an independent Hermitian Lanczos, direct matrix exponentiation, or exact rational arithmetic (Python `fractions`) for the double-double layer.

## Examples (`examples/`)

| Script | What it does | Run time |
| --- | --- | --- |
| `quickstart.py` | the snippet above | seconds |
| `horizon_figure.py` | coefficient sensitivity, TFIM N = 6 | ~4 min |
| `horizon_dd_N6.py` | n\* double vs double-double, TFIM N = 6 | ~1.5 min |
| `horizon_vs_N.py` | n\*, actual error and DD horizon for N = 4 to 7 | ~1 h (N = 7 dominates) |
| `validate_horizon.py` | n\* versus actual error, 8 cases | ~8 min |
| `xxz_study_N6.py` | dissipative XXZ, N = 6 | ~12 min |
| `syk_study.py N R` | non-Hermitian SYK, N Majoranas, R realisations | N = 12, R = 5: ~3 min |
| `reproduce_bhattacharya2023.py` | full chains, TFIM N = 6 | ~30 min |
| `paper_figures.py` | the six figures of the paper (PDF + PNG) into `figures/` | ~7 min (first run) |
| `revision_tables.py PART` | tables of the revision; the parts are listed in the script | seconds to ~2 h |
| `revision_figures.py` | figures 7 and 8 of the paper | ~5 min |
| `performance.py` | timing table of the paper | ~1 min |

## Citation

If you use KrylovOpen, please cite the accompanying paper:
K. Reggab, *KrylovOpen: a reliability-aware bi-Lanczos library for Krylov complexity in open quantum systems*, submitted to Computer Physics Communications.

## Licence

MIT, see `LICENSE`.

## Contact

Khalid Reggab, Department of Physics, University Ziane Achour, Djelfa, Algeria (khaledreggab@gmail.com).
