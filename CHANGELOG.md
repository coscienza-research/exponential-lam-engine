# Changelog

All notable changes to this project are listed here. Versions follow the
revisions of the accompanying paper, *Exponential Capacity in Multilayer
Hetero-Associative Neural Networks* (Agliari, Barra, Ladiana, Lepre).

## [0.2.0] – 2026-12-23

Aligned with the second revision of the manuscript.

### Added
- **Algorithm 1** of the paper: asynchronous zero-temperature dynamics with the
  exact field, in NumPy (`relax_async`) and batched in PyTorch
  (`iterate_async_batched`, `iterate_async_auto`, `exact_field_all`,
  `one_step_static_batched`, `one_step_static_auto`).
- **Proposition 1**, all five parts: Chebyshev bounds without Gaussian
  approximation (`chebyshev_flip_bound`, `chebyshev_overlap_bound`), the expected
  fraction of unstable stored configurations (`unstable_fraction_bound`), the
  Paley–Zygmund constant above the threshold (`PALEY_ZYGMUND_INSTABILITY`), the
  near-copy gap (`near_copy_gap`), and the whole-memory threshold
  (L/2) log 2 with its finite-N checks (`simultaneous_rate`,
  `expected_distance1_pairs`, `stored_fixed_points`, `distance1_pairs`).
- **Proposition 2(iii)**, L = 2: Chernoff bound with the exact binomial moment
  generating function for exact recovery of the whole target
  (`log_mgf_cue_L2`, `log_tail_cue_L2`, `exact_recovery_failure_bound_L2`,
  `P_max_exact_recovery_L2`).
- `examples/` with three scripts that reproduce figures of the README
  (`storage_capacity.py`, `simultaneous_stability.py`, `cue_retrieval.py`).
- Continuous integration (lint and tests on Python 3.10–3.12) and this changelog.

### Changed
- The stability capacity is stated as proved, α_c = ρ_L < L log 2 (previously a
  lower bound with a conjectured upper end).
- Packaging: the three modules are installable with `pip install .`; optional
  extras `torch`, `examples` and `dev`; ruff configuration in `pyproject.toml`.

## 2026-11-11 (no version change)

Aligned with the first revision of the manuscript (version number unchanged):
exact finite-N moments (`mu1_signal_finiteN`, `log_v_N`, `gamma_N_exact`),
cue-driven retrieval theory (`rho_cue`, `log_s_cue`, `log_v_cue`, `gamma_cue`,
`cue_envelope`), log-domain typical-noise solvers, and README, citation and
licence metadata.

## [0.1.0] – 2026-07-31

First public version, released with the arXiv preprint 2607.29554: NumPy and
PyTorch engines, saddle-point solver, Laplace prefactor and basin-of-attraction
theory.
