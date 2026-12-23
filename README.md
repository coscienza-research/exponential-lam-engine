# Exponential LAM: Multilayer Hetero-Associative Engine

[![tests](https://github.com/coscienza-research/exponential-lam-engine/actions/workflows/tests.yml/badge.svg)](https://github.com/coscienza-research/exponential-lam-engine/actions/workflows/tests.yml)
[![arXiv](https://img.shields.io/badge/arXiv-2607.29554-b31b1b.svg)](https://arxiv.org/abs/2607.29554)
[![DOI](https://img.shields.io/badge/DOI-10.48550%2FarXiv.2607.29554-0077c2.svg)](https://doi.org/10.48550/arXiv.2607.29554)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-3776AB.svg?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch optional](https://img.shields.io/badge/PyTorch-optional-EE4C2C.svg?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Code style: ruff](https://img.shields.io/badge/code%20style-ruff-000000.svg)](https://github.com/astral-sh/ruff)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

Simulation engine and analytical solvers for the paper

> **Exponential Capacity in Multilayer Hetero-Associative Neural Networks**  
> Elena Agliari, Adriano Barra, Andrea Ladiana, Andrea Lepre  
> [arXiv:2607.29554](https://arxiv.org/abs/2607.29554) (2026)

The network stores $P$ associated tuples across $L \ge 2$ layers of $N$ binary
neurons with an exponential pairwise energy. This repository contains the dynamics
used in the paper (Algorithm 1, in NumPy and batched in PyTorch), the exact
finite-$N$ moments and bounds of Propositions 1 and 2, the saddle-point and
basin-of-attraction theory, and scripts that reproduce the figures below.

Version 0.2.0 matches the second revision of the manuscript (December 2026); see
the [changelog](CHANGELOG.md).

---

## Results at a glance

<p align="center">
  <img src="docs/figures/storage_capacity.png" width="820" alt="Left: one-step overlap at a stored tuple against the number of stored tuples for L = 2, N = 6 and 8, simulation, closed form and rigorous envelope. Right: the gap L log 2 minus rho_L on a log scale, 0.039 at L = 2 and 0.001 at L = 3.">
</p>

**Stability of a stored tuple.** Left: one-step overlap at a stored configuration
($L=2$) against the number $P$ of stored tuples; points are simulations with the
exact field, solid lines the closed form $\mathrm{erf}(1/\sqrt{2\gamma})$, dashed
lines the rigorous finite-$N$ envelope $\max\{1-\gamma_N, 0\}$ of Proposition 1(i).
Right: the exact stability rate $\rho_L$ is within $0.039$ of the counting limit
$L\log 2$ at $L=2$ and within $10^{-3}$ at $L=3$.
([`examples/storage_capacity.py`](examples/storage_capacity.py))

<p align="center">
  <img src="docs/figures/simultaneous_stability.png" width="420" alt="Fraction of memories in which every stored tuple is a fixed point, against the expected number of pairs at distance one, for L = 2 and L = 3 at several N; the points follow exp(-E).">
</p>

**All stored tuples at once.** Every stored configuration is a fixed point exactly
up to the load rate $\tfrac{L}{2}\log 2$ (Proposition 1(v)). The obstruction is a
pair of stored tuples that differ in a single bit: the field at that bit is the
same for both, so one of the two is not a fixed point. At small $N$ the fraction
of memories with every tuple stable follows $e^{-E}$, with
$E = P(P-1)LN\,2^{-LN}$ the expected number of such pairs; in at least 99.5% of
the simulated memories, "every tuple is stable" coincides with "no such pair".
([`examples/simultaneous_stability.py`](examples/simultaneous_stability.py))

<p align="center">
  <img src="docs/figures/cue_retrieval.png" width="820" alt="Left: target overlap after the cue-driven seed against the reduced load, for L = 3 and L = 2, with the erf profile and the rigorous bound. Right: probability of exact recovery of the whole target at L = 2, N = 128, against P, with Chernoff and Chebyshev bounds.">
</p>

**Retrieval from a cue.** Left: target overlap after the cue-driven seed against
the exact reduced load $\gamma_N^{\mathrm{cue}}$ (Proposition 2). Right: at $L=2$,
$N=128$, the Chernoff bound with the exact binomial moment generating function
certifies exact recovery of the whole target up to $P=16$ with probability at least
$1/2$; Chebyshev's inequality certifies $P=2$.
([`examples/cue_retrieval.py`](examples/cue_retrieval.py))

---

## From the paper to the code

| Statement in the paper | Functions |
|---|---|
| Energy and exact single-flip field | `hamiltonian_energy`, `compute_local_field(mode="exact")` |
| Algorithm 1: asynchronous dynamics, exact field, clamped cue layers | `relax_async`; batched: `iterate_async_auto`, `iterate_async_batched` |
| Saddle point $m^\ast=\tanh(2(L-1)m^\ast)$, rate $\rho_L$, prefactor $K_L$ | `saddle_point`, `K_L_prefactor` |
| Prop. 1(i): exact moments $s_N, v_N$; Chebyshev bound without Gaussian approximation | `mu1_signal_finiteN`, `log_v_N`, `gamma_N_exact`, `chebyshev_flip_bound`, `chebyshev_overlap_bound` |
| Prop. 1(ii): below $\rho_L$, all but a vanishing fraction of stored tuples are stable | `unstable_fraction_bound` |
| Prop. 1(iii): counting bound $L\log 2$ at every $N$ | `counting_flip_lower_bound` |
| Prop. 1(iv): above $\rho_L$ a given tuple fails with probability $\ge 3/32$; near-copies | `PALEY_ZYGMUND_INSTABILITY`, `near_copy_gap` |
| Prop. 1(v): all stored tuples stable exactly up to $\tfrac{L}{2}\log 2$ | `simultaneous_rate`, `expected_distance1_pairs`, `stored_fixed_points`, `distance1_pairs` |
| Prop. 2(i)–(ii): cue-driven seed, rate $\rho_{\mathrm{cue}}=\rho_{L-1}$ | `cue_seed_auto`, `rho_cue`, `log_s_cue`, `log_v_cue`, `gamma_cue`, `cue_envelope` |
| Prop. 2(iii): $L=2$, exact recovery for $P\log N/N\to 0$ | `log_mgf_cue_L2`, `log_tail_cue_L2`, `exact_recovery_failure_bound_L2`, `P_max_exact_recovery_L2` |
| Basins of attraction, thresholds $r_c$ | `corrupted_saddle`, `Sigma_L`, `rc_annealed`, `rc_typical`, `rc_load`, `theory_basin_finiteN_typical` |
| Synchronous variant (Appendix G) | `one_step_parallel`, `iterate_parallel_auto`, `relax_parallel_auto` |

All functions without a module prefix are in `lam_engine`; `cue_seed_auto`,
`iterate_async_*` and `*_parallel_auto` are in `lam_engine_torch`.

---

## Installation

```bash
git clone https://github.com/coscienza-research/exponential-lam-engine.git
cd exponential-lam-engine
pip install -e .                 # NumPy and SciPy only
pip install -e ".[torch]"        # batched engine on GPU or CPU
pip install -e ".[examples]"     # matplotlib, for examples/
pip install -e ".[dev]"          # pytest, pytest-cov, ruff
```

Python 3.10 or later. Without PyTorch, every function of `lam_engine_torch` falls
back to NumPy. `config.py` sets the device (`DEVICE = "cuda"`; it falls back to the
CPU when CUDA is not available) and the site chunk of the batched exact field.

---

## Quick start

### Stability capacity (Proposition 1)

```python
import numpy as np
import lam_engine as lam

for L in (2, 3, 4):
    rho = lam.saddle_point(L)["rho_L"]
    print(f"L={L}: rho_L = {rho:.6f}, L log 2 - rho_L = {L * np.log(2) - rho:.1e}, "
          f"all tuples at once up to {lam.simultaneous_rate(L):.4f}")

# Part (i): exact finite-N reduced load and the Chebyshev bound on the overlap
L, N = 3, 12
g = lam.gamma_N_exact(P=100, N=N, L=L)
print("one-step overlap >=", lam.chebyshev_overlap_bound(g))

# Part (iv): near-copies at overlap m* and the gap rho_L - L I_R(m*)
print(lam.near_copy_gap(L))

# Part (v): which stored tuples are fixed points, and pairs at distance one
rng = np.random.default_rng(0)
xi = rng.choice(np.array([-1, 1], dtype=np.int8), size=(200, 2, 10))
print(lam.stored_fixed_points(xi).all(), lam.distance1_pairs(xi),
      lam.expected_distance1_pairs(200, N=10, L=2))
```

### Retrieval from a cue (Proposition 2)

```python
import lam_engine as lam

print("rho_cue(3) =", lam.rho_cue(3))
g = lam.gamma_cue(L=2, N=64, P=10, r=1.0)
print("expected target overlap >=", lam.cue_envelope(g))
print("L = 2, N = 128: exact recovery certified up to P =",
      lam.P_max_exact_recovery_L2(N=128, r=1.0))
```

### Algorithm 1

```python
import numpy as np
import lam_engine as lam
import lam_engine_torch as lamt

# One trajectory, NumPy: from a corrupted stored tuple to a fixed point
P, L, N = 300, 3, 8
rng = np.random.default_rng(0)
xi = rng.choice([-1, 1], size=(P, L, N)).astype(np.int8)
sigma0 = lam.initial_state(xi, mu0=0, r=0.6, rng=rng)
sigma, sweeps, converged = lam.relax_async(xi, sigma0, max_sweeps=50, rng=rng)
print("fixed point:", converged, "overlap:", lam.mattis_overlap(xi, sigma, mu0=0))

# A batch of cues: seed layers 1 and 2 from layer 0, then relax with layer 0 clamped
P, L, N, B = 50, 3, 64, 8
xi = rng.choice([-1, 1], size=(P, L, N)).astype(np.int8)
seeded = lamt.cue_seed_auto(xi, xi[:B].copy(), known_layers=[0])
final, sweeps, converged = lamt.iterate_async_auto(
    xi, seeded, n_steps=10, clamp_layers=[0], seed=0, return_info=True
)
print("all converged:", bool(converged.all()), "sweeps:", sweeps)
```

### Basins at large N without underflow

```python
import lam_engine as lam

# At N = 128, L = 3 the noise variance (about e^-750) underflows in float64;
# these solvers work with its logarithm.
res = lam.theory_basin_finiteN_typical(3, 600, 128, r=[0.2, 0.5, 0.9], n_draws=16)
print("typical overlap:", res["mean"], " r_c:", round(lam.rc_load(3, 128, 600), 4))
```

---

## Examples

```bash
pip install -e ".[examples]"
python examples/storage_capacity.py        # about 15 s
python examples/simultaneous_stability.py  # about 1 min; also writes examples/results/*.csv
python examples/cue_retrieval.py           # about 5 s
```

Each script fixes its random seed and writes its figure to `docs/figures/`, so the
figures above can be regenerated exactly on one CPU core.
`simultaneous_stability.py` produces the numbers quoted in Appendix B.6 of the
paper.

---

## Model and theory

### Energy and dynamics

With per-layer Mattis overlaps $m_\mu^a = \frac{1}{N}\sum_{i} \xi_i^{\mu,a}\sigma_i^a$,

$$
\mathcal{H}(\sigma) = -N \sum_{\mu=1}^P \exp\Big[ N \sum_{1 \le a < b \le L} \big(m_\mu^a m_\mu^b - 1\big) \Big].
$$

Algorithm 1 updates one neuron at a time, $\sigma_i^a \leftarrow \mathrm{sign}(h_i^a)$,
with the exact field of this energy; every flip lowers the energy, so the dynamics
reaches a fixed point after finitely many flips. Keeping the overlaps in memory, an
update costs $\Theta(P)$ and a sweep of the $NL$ neurons $\Theta(NLP)$. Under cue
retrieval, a unique target requires a single-valued association; otherwise the
target layer returns the componentwise majority of the targets that share the cue.

### Stability (Proposition 1)

For i.i.d. Rademacher patterns let $\alpha = \lim \frac{1}{N}\log P$.

- **One stored tuple.** A given stored configuration is a fixed point with
  probability tending to one if $\alpha < \rho_L$, and fails with probability at
  least $3/32$ if $\alpha > \rho_L$; hence $\alpha_c = \rho_L < L\log 2$, where
  $\rho_L$ follows from the saddle point $m^\ast = \tanh(2(L-1)m^\ast)$
  ($\rho_2 = 1.346952$, $\rho_3 = 2.078433$).
  Below $\rho_L$, all but a vanishing fraction of the stored configurations are
  fixed points. The lower bound uses the exact finite-$N$ moments, Chebyshev's
  inequality and the symmetry of the noise, with no Gaussian approximation; the
  upper bound applies the Paley–Zygmund inequality to the near-copies of the stored
  tuple at overlap $m^\ast$, which are present at every rate above
  $L I_R(m^\ast)$, with $\rho_L - L I_R(m^\ast) = L(L-1)(1-m^{\ast 2}) > 0$.
- **All stored tuples at once.** All $P$ stored configurations are fixed points
  with probability tending to one if $\alpha < \frac{L}{2}\log 2$, and at least one
  is not if $\alpha > \frac{L}{2}\log 2$ (birthday bound on pairs at distance one;
  ties of the field are handled with Sperner's theorem).
- **Counting bound.** $L\log 2$ bounds the rate at every finite $N$.

Asymptotically the per-pattern noise second moment is $v_N \simeq K_L e^{-N\rho_L}$ with

$$
K_L = \frac{2}{\sqrt{\det \mathcal{H}_L^{\ast}}}\, \sinh^2\big((L-1)m^{\ast}\big) \cosh\big(2(L-1)m^{\ast}\big)^{L-1},
$$

$K_2 \approx 0.7216$, $K_3 \approx 0.9633$, $K_4 \approx 0.9950$, $K_L \to 1$.

### Retrieval from a cue (Proposition 2)

With $L-1$ layers given as the cue, the distinct cues number at most $2^{(L-1)N}$
and the seed is governed by $\rho_{\mathrm{cue}}(L) = \rho_{L-1}$.

- **$L \ge 3$:** the seed recovers the whole target with probability tending to one
  at every rate below $\rho_{L-1}$, within 3% ($L=3$) and 0.05% ($L=4$) of the
  counting limit $(L-1)\log 2$.
- **$L = 2$:** the seed is a Hebbian read-out. The expected target overlap tends to
  one for $P = o(N)$, and the whole target is recovered for $P\log N/N \to 0$.

### Basins of attraction

From an initial overlap $r<1$ the capacity exponent decreases but stays positive:
annealed $\varepsilon_L^{\mathrm{ann}}(r) = \rho_L - 2\Sigma_L(r)$, typical
$\varepsilon_L^{\mathrm{typ}}(r) = \rho_L - L(L-1)(1-r^2)$, and load-consistent
$L I_R(r_c) = \frac{1}{N}\log P$. At sub-capacity loads,
$P \ll e^{N L I_R(m^\ast)}$, finite-$N$ noise follows the typical-sample scale rather
than the annealed moment $v_N$; `log_noise_var_typ` and `basin_log` evaluate it in
the log domain.

### Structured data

The paper also evaluates retrieval on a hidden-manifold model, on TCR$\alpha/\beta$–epitope
triplets from VDJdb and on CLINC150 intents. Those pipelines depend on external
encoders and datasets and are not part of this repository; the analytical
finite-$N$ curves used there have no parameters fitted to the data.

---

## Repository layout

```text
exponential-lam-engine/
├── lam_engine.py              # NumPy engine (Algorithm 1), saddle point, Propositions 1–2
├── lam_engine_torch.py        # batched GPU/CPU engine: Algorithm 1, cue seed, synchronous variant
├── config.py                  # device (CUDA/CPU) and chunk size
├── test_lam.py                # unit tests: identities, bounds, NumPy/PyTorch parity
├── examples/                  # scripts that reproduce the figures in docs/figures/
├── docs/figures/
├── .github/workflows/tests.yml
├── CHANGELOG.md
├── CITATION.cff
├── LICENSE
└── pyproject.toml
```

## Tests

```bash
pytest --cov=lam_engine --cov=lam_engine_torch --cov-report=term-missing
ruff check . && ruff format --check .
```

The tests that need PyTorch are skipped when it is not installed. Continuous
integration runs both commands on Python 3.10, 3.11 and 3.12 with CPU PyTorch.

---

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

GitHub's "Cite this repository" button reads [`CITATION.cff`](CITATION.cff).

## License

[MIT](LICENSE).
