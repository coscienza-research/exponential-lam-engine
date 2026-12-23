"""Whole-memory stability: the birthday threshold of Proposition 1(v).

All stored configurations are fixed points simultaneously exactly up to the load
rate (L/2) log 2: above it, two stored tuples differ in a single bit, and since
the field at that bit is the same for both configurations, one of the two is
not a fixed point. This script draws random memories around the load at which
the expected number of such pairs, P (P - 1) L N 2^{-LN} (pairs at distance one
from each other or from each other's negative), equals one, and checks

  * that all stored configurations are fixed points exactly when no such pair
    exists (the exceptions are ties, a zero field at the differing bit);
  * that the fraction of fully stable memories is close to exp(-E[#pairs]).

These are the numbers quoted in Appendix B.6 of the paper.

Run:  python examples/simultaneous_stability.py     (about one minute)
Output: examples/results/simultaneous_stability.csv,
        docs/figures/simultaneous_stability.png
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from _style import LAYER_COLORS, THEORY, apply_style  # noqa: E402

import lam_engine as eng  # noqa: E402

#: (L, N) -> memories per load (a third of it, at least 40, for P >= 600)
PLAN = {(2, 6): 400, (2, 8): 300, (2, 10): 120, (3, 4): 400, (3, 5): 300, (3, 6): 120}
LOAD_FACTORS = np.array([0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0])


def run(seed: int = 20261223):
    rng = np.random.default_rng(seed)
    rows = []
    for (L, N), trials in PLAN.items():
        p_star = np.sqrt(2.0 ** (L * N) / (L * N))  # E[#pairs] = 1 near p_star
        grid = np.unique(np.round(p_star * LOAD_FACTORS).astype(int))
        for P in grid[grid >= 3]:
            T = trials if P < 600 else max(40, trials // 3)
            all_fixed = np.zeros(T, dtype=bool)
            no_pair = np.zeros(T, dtype=bool)
            for t in range(T):
                xi = rng.choice(np.array([-1, 1], dtype=np.int8), size=(P, L, N))
                all_fixed[t] = eng.stored_fixed_points(xi).all()
                no_pair[t] = eng.distance1_pairs(xi) == 0
            em = float(eng.expected_distance1_pairs(P, N, L))
            rows.append(
                {
                    "L": L,
                    "N": N,
                    "P": int(P),
                    "expected_pairs": em,
                    "p_all_fixed": float(all_fixed.mean()),
                    "p_no_pair": float(no_pair.mean()),
                    "exp_minus_expected_pairs": float(np.exp(-em)),
                    "same_outcome": float(np.mean(all_fixed == no_pair)),
                    "memories": T,
                }
            )
            r = rows[-1]
            print(
                f"L={L} N={N:>2} P={P:>4}  E[pairs]={em:5.2f}  "
                f"all fixed={r['p_all_fixed']:.3f}  no pair={r['p_no_pair']:.3f}  "
                f"exp(-E)={r['exp_minus_expected_pairs']:.3f}  "
                f"same={r['same_outcome']:.3f}  ({T})"
            )
    return rows


def make_figure(rows):
    import matplotlib.pyplot as plt

    apply_style()
    fig, ax = plt.subplots(figsize=(3.5, 2.7), layout="constrained")
    x = np.geomspace(0.03, 12, 200)
    ax.plot(x, np.exp(-x), color=THEORY, lw=1.2, zorder=1, label=r"$e^{-E}$")
    markers = {4: "s", 5: "D", 6: "o", 8: "^", 10: "v"}
    for L, N in PLAN:
        sub = [r for r in rows if r["L"] == L and r["N"] == N]
        em = np.array([r["expected_pairs"] for r in sub])
        p = np.array([r["p_all_fixed"] for r in sub])
        n = np.array([r["memories"] for r in sub])
        se = np.sqrt(np.clip(p * (1 - p), 1e-12, None) / n)
        ax.errorbar(
            em,
            p,
            yerr=se,
            fmt=markers[N],
            ms=3.5,
            mfc="white",
            mew=0.9,
            lw=0.7,
            capsize=0,
            color=LAYER_COLORS[L],
            label=f"L = {L}, N = {N}",
            zorder=2,
        )
    ax.set_xscale("log")
    ax.set_xlabel("Expected pairs at distance one, E")
    ax.set_ylabel("Fraction with every tuple stable")
    ax.set_title("Whole-memory stability (Proposition 1(v))")
    ax.set_ylim(-0.03, 1.03)
    fig.legend(loc="outside right center", fontsize=7)
    return fig


def main() -> None:
    rows = run()
    out_dir = ROOT / "examples" / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "simultaneous_stability.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    worst = max(abs(r["p_all_fixed"] - r["exp_minus_expected_pairs"]) for r in rows)
    print(f"min agreement with 'no pair': {min(r['same_outcome'] for r in rows):.3f}")
    print(f"max |fraction stable - exp(-E)|: {worst:.3f}")
    fig = make_figure(rows)
    fig.savefig(ROOT / "docs" / "figures" / "simultaneous_stability.png")
    print("saved docs/figures/simultaneous_stability.png")


if __name__ == "__main__":
    main()
