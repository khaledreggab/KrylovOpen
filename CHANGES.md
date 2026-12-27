# Changes

## 0.2.0 (revision)

- **Stopping reasons.** The right and left residuals are tested separately. New reasons `right_exhausted` and `left_exhausted`; `exhausted` now requires both to vanish. After `left_exhausted` the autocorrelation is exact but O(t) is not. In 0.1.0 either one was reported as `exhausted`. The recursion coefficients are unchanged.
- **`pauli_subspace`** (module `pauli`): exact restriction of a Lindbladian to the Pauli strings reachable from O(0), with `tfim_terms` and `xxz_terms`.
- **`operator_error_bound`**: a posteriori bound on the error of O(t), from the explicitly computed residual L P - P T and Duhamel's formula.
- **`step_noise_horizon`**, **`complexity_error`**: noise of round-off size injected at every step, giving a horizon and an estimated error of K(t). Estimates, not bounds.
- **`normalized_complexity`**: K(t)/P_K(t), eq. (2.16) of Bhattacharya et al. (2023).
- **`krylov_space_dimensions`**, **`numerical_abscissa`**, **`restrict_to_support`**.
- `examples/revision_tables.py` recomputes the tables of the revision; 6 new tests (30 in total).
- New stop reason `overflow`.

Known limits: `pauli_subspace` does not help for the XXZ chain, where it loses the structural S^z sector (see `pauli.py`); for ill-conditioned bases one-sided exhaustion can be hidden by round-off in double precision (three-spin chain with one-way boundary damping: missed in double, found at K = 63 in double-double). The escape detector can fail for strongly non-normal generators; use n* there.
