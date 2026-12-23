# exponential-lam-engine

[![tests](https://github.com/coscienza-research/exponential-lam-engine/actions/workflows/tests.yml/badge.svg)](https://github.com/coscienza-research/exponential-lam-engine/actions/workflows/tests.yml)
[![arXiv](https://img.shields.io/badge/arXiv-2607.29554-b31b1b.svg)](https://arxiv.org/abs/2607.29554)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

Code for the paper

E. Agliari, A. Barra, A. Ladiana, A. Lepre, *Exponential Capacity in Multilayer
Hetero-Associative Neural Networks*, [arXiv:2607.29554](https://arxiv.org/abs/2607.29554) (2026).

The network has $L \ge 2$ layers of $N$ binary neurons and stores $P$ tuples
$(\xi^{\mu,1}, \dots, \xi^{\mu,L})$, one pattern per layer, with energy

$$
\mathcal{H}(\sigma) = -N \sum_{\mu=1}^P \exp\Big[ N \sum_{1 \le a < b \le L} \big(m_\mu^a m_\mu^b - 1\big) \Big],
\qquad m_\mu^a = \frac{1}{N}\sum_{i=1}^N \xi_i^{\mu,a}\sigma_i^a .
$$

`lam_engine.py` implements the dynamics in NumPy and evaluates the theoretical
quantities of the paper. `lam_engine_torch.py` runs the dynamics on batches of
trials with PyTorch, on GPU or CPU, and uses NumPy when PyTorch is not installed.
`config.py` sets the device and the chunk size of the batched exact field.

## Installation

```bash
git clone https://github.com/coscienza-research/exponential-lam-engine.git
cd exponential-lam-engine
pip install -e .              # numpy, scipy
pip install -e ".[torch]"     # batched dynamics with PyTorch
pip install -e ".[examples]"  # matplotlib
pip install -e ".[dev]"       # pytest, pytest-cov, ruff
```

Python 3.10 or later.

## Usage

```python
import numpy as np
import lam_engine as lam

for L in (2, 3, 4):
    rho = lam.saddle_point(L)["rho_L"]
    print(L, rho, L * np.log(2) - rho, lam.simultaneous_rate(L))

# Proposition 1(i): reduced load at finite N and the bound on the one-step overlap
g = lam.gamma_N_exact(P=100, N=12, L=3)
print(lam.chebyshev_overlap_bound(g))

# Algorithm 1 from a corrupted stored tuple
rng = np.random.default_rng(0)
xi = rng.choice([-1, 1], size=(300, 3, 8)).astype(np.int8)
sigma0 = lam.initial_state(xi, mu0=0, r=0.6, rng=rng)
sigma, sweeps, converged = lam.relax_async(xi, sigma0, max_sweeps=50, rng=rng)
print(converged, lam.mattis_overlap(xi, sigma, mu0=0))
```

Retrieval from a cue, on a batch of trials:

```python
import numpy as np
import lam_engine_torch as lamt

rng = np.random.default_rng(0)
xi = rng.choice([-1, 1], size=(50, 3, 64)).astype(np.int8)
seeded = lamt.cue_seed_auto(xi, xi[:8].copy(), known_layers=[0])
final, sweeps, converged = lamt.iterate_async_auto(
    xi, seeded, n_steps=10, clamp_layers=[0], seed=0, return_info=True
)
```

## Correspondence with the paper

Functions are in `lam_engine` unless marked `lamt` (`lam_engine_torch`).

| Result | Functions |
|---|---|
| Energy and exact local field | `hamiltonian_energy`, `compute_local_field(mode="exact")` |
| Algorithm 1: asynchronous dynamics with the exact field and clamped layers | `relax_async`, `lamt.iterate_async_batched`, `lamt.iterate_async_auto` |
| Saddle point, rate $\rho_L$, prefactor $K_L$ | `saddle_point`, `K_L_prefactor` |
| Prop. 1(i): exact moments $s_N$, $v_N$ and Chebyshev bound | `mu1_signal_finiteN`, `log_v_N`, `gamma_N_exact`, `chebyshev_flip_bound`, `chebyshev_overlap_bound` |
| Prop. 1(ii): fraction of unstable stored configurations below $\rho_L$ | `unstable_fraction_bound` |
| Prop. 1(iii): counting bound $L\log 2$ | `counting_flip_lower_bound` |
| Prop. 1(iv): instability above $\rho_L$ | `PALEY_ZYGMUND_INSTABILITY`, `near_copy_gap` |
| Prop. 1(v): all stored configurations stable up to $\frac{L}{2}\log 2$ | `simultaneous_rate`, `expected_distance1_pairs`, `stored_fixed_points`, `distance1_pairs` |
| Prop. 2(i)–(ii): seed from the cue | `lamt.cue_seed_auto`, `rho_cue`, `log_s_cue`, `log_v_cue`, `gamma_cue`, `cue_envelope` |
| Prop. 2(iii): exact recovery at $L = 2$ | `log_mgf_cue_L2`, `log_tail_cue_L2`, `exact_recovery_failure_bound_L2`, `P_max_exact_recovery_L2` |
| Basins of attraction | `corrupted_saddle`, `Sigma_L`, `rc_annealed`, `rc_typical`, `rc_load`, `theory_basin_finiteN_typical` |
| Synchronous dynamics (Appendix G) | `one_step_parallel`, `lamt.iterate_parallel_auto`, `lamt.relax_parallel_auto` |

The experiments on the hidden-manifold model, VDJdb and CLINC150 are not in this
repository.

## Examples

Each script in `examples/` fixes its seed and writes one figure to `docs/figures/`.

`storage_capacity.py` (15 s). Left: one-step overlap at a stored tuple against
$P$, for $L = 2$; simulations, the profile $\mathrm{erf}(1/\sqrt{2\gamma})$ and the
bound $\max\{1-\gamma_N, 0\}$ of Proposition 1(i). Right: $L\log 2 - \rho_L$
against $L$.

![](docs/figures/storage_capacity.png)

`simultaneous_stability.py` (1 min). Fraction of random memories in which every
stored tuple is a fixed point, against the expected number
$E = P(P-1)LN\,2^{-LN}$ of pairs of tuples at Hamming distance one from each other
or from each other's negative. The line is $e^{-E}$. The script also writes
`examples/results/simultaneous_stability.csv`, with the numbers given in
Appendix B.6 of the paper.

<img src="docs/figures/simultaneous_stability.png" width="420">

`cue_retrieval.py` (5 s). Left: target overlap after the seed against the reduced
load $\gamma_N^{\mathrm{cue}}$, with the bound of Proposition 2(i). Right: probability
of exact recovery of the target at $L = 2$, $N = 128$, with the Chernoff bound of
Proposition 2(iii) and the Chebyshev bound.

![](docs/figures/cue_retrieval.png)

## Tests

```bash
pytest --cov=lam_engine --cov=lam_engine_torch
ruff check . && ruff format --check .
```

Tests that need PyTorch are skipped when it is not installed.

## Citation

```bibtex
@article{agliari2026exponential,
  title   = {Exponential Capacity in Multilayer Hetero-Associative Neural Networks},
  author  = {Agliari, Elena and Barra, Adriano and Ladiana, Andrea and Lepre, Andrea},
  journal = {arXiv preprint arXiv:2607.29554},
  year    = {2026},
  doi     = {10.48550/arXiv.2607.29554}
}
```

## License

MIT, see [LICENSE](LICENSE).
