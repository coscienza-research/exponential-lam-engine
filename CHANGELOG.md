# Changelog

## 0.2.0 (2026-12-23)

- Asynchronous dynamics with the exact field (Algorithm 1): `relax_async`,
  `iterate_async_batched`, `iterate_async_auto`, `exact_field_all`.
- Proposition 1: `chebyshev_flip_bound`, `chebyshev_overlap_bound`,
  `unstable_fraction_bound`, `PALEY_ZYGMUND_INSTABILITY`, `near_copy_gap`,
  `simultaneous_rate`, `expected_distance1_pairs`, `stored_fixed_points`,
  `distance1_pairs`.
- Proposition 2 at L = 2, Chernoff bound with the exact moment generating
  function: `log_mgf_cue_L2`, `log_tail_cue_L2`,
  `exact_recovery_failure_bound_L2`, `P_max_exact_recovery_L2`.
- Exact finite-N moments and seed from the cue: `mu1_signal_finiteN`,
  `log_v_N`, `gamma_N_exact`, `rho_cue`, `log_s_cue`, `log_v_cue`, `gamma_cue`,
  `cue_envelope`.
- `examples/`, tests on GitHub Actions, installation with `pip install .`.

## 0.1.0 (2026-07-31)

First release, with the arXiv preprint.
