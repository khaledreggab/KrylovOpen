"""
KrylovOpen -- reliability-aware bi-Lanczos for Krylov complexity in open
(and other non-Hermitian) quantum systems.

Conventions follow Bhattacharya, Nandy, Nath, Sahu, JHEP 12 (2023) 066:
    L_o[O] = [H, O] - i sum_k (L_k^dag O L_k - 1/2 {L_k^dag L_k, O}),
    O(t) = exp(i L_o t) O(0),   (A|B) = Tr(A^dag B) / Tr(1).

Modules
-------
models       spin-chain operators, open TFIM and XXZ models
syk          non-Hermitian SYK model and TFD state (state complexity)
lindblad     Lindbladian superoperator, vectorisation
bilanczos    bi-Lanczos (double precision), escape detector
highprec     bi-Lanczos in double-double arithmetic (~32 digits)
ddarith      vectorised complex double-double arithmetic
pauli        exact restriction to the reachable Pauli strings
dynamics     Krylov wavefunction, probability, complexity
diagnostics  exact Krylov dimension, structural support, reliability
             horizon n*, Krylov probability vs physical norm
"""

from .bilanczos import (BiLanczosResult, bi_lanczos, classify_stop, hermitian_lanczos,
                        spectral_node_count)
from .diagnostics import (complexity_error, krylov_space_dimensions,
                          numerical_abscissa, operator_error_bound,
                          restrict_to_support,
                          step_noise_horizon, exact_krylov_dimension_hermitian, forward_error_onset,
                          norm_reliability,
                          sensitivity_horizon, structural_support)
from .dynamics import (krylov_dynamics, normalized_complexity, reliability_time,
                       truncate)
from .highprec import bi_lanczos_dd, sensitivity_horizon_dd
from .lindblad import lindbladian, vec
from .pauli import pauli_subspace, string, tfim_terms, xxz_terms
from .models import (site_op, tfim_hamiltonian, tfim_jump_operators, total_sz,
                     xxz_hamiltonian, xxz_jump_operators)

__version__ = "0.2.0"

__all__ = [
    "BiLanczosResult", "bi_lanczos", "bi_lanczos_dd", "hermitian_lanczos",
    "spectral_node_count", "exact_krylov_dimension_hermitian", "forward_error_onset",
    "norm_reliability", "sensitivity_horizon", "sensitivity_horizon_dd",
    "structural_support", "krylov_dynamics", "reliability_time", "truncate", "lindbladian", "vec", "site_op",
    "tfim_hamiltonian", "tfim_jump_operators", "total_sz", "xxz_hamiltonian",
    "xxz_jump_operators", "classify_stop", "complexity_error",
    "krylov_space_dimensions", "normalized_complexity", "numerical_abscissa",
    "operator_error_bound", "restrict_to_support", "step_noise_horizon", "pauli_subspace", "string",
    "tfim_terms", "xxz_terms",
]
