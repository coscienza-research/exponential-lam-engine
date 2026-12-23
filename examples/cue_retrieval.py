"""Retrieval of the target from the cue: the seed of Proposition 2.

(a) Target overlap after the cue-driven seed against the exact reduced load
    gamma_N^cue, for L = 3 (N = 6, 7) and L = 2 (N = 16, 64), with the profile
    erf(1/sqrt(2 gamma)) and the rigorous bound of Proposition 2(i).
(b) L = 2, N = 128: probability that the seed recovers the whole target, with
    the lower bounds certified by Chebyshev's inequality (part (i)) and by the
    Chernoff bound with the exact binomial moment generating function (part (iii)).

Run:  python examples/cue_retrieval.py     (about a minute)
Output: docs/figures/cue_retrieval.png
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from scipy.special import erf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from _style import LAYER_COLORS, REFERENCE, THEORY, apply_style  # noqa: E402

import lam_engine as eng  # noqa: E402
from lam_engine_torch import cue_seed_numpy  # noqa: E402


def seed_overlap(L: int, N: int, P: int, n_stored: int, rng) -> float:
    xi = rng.choice(np.array([-1, 1], dtype=np.int8), size=(P, L, N))
    idx = rng.choice(P, size=min(P, n_stored), replace=False)
    seeded = cue_seed_numpy(xi, xi[idx].copy(), known_layers=list(range(L - 1)))
    return float(np.mean(seeded[:, L - 1, :] * xi[idx, L - 1, :]))


def panel_a(rng):
    out = {}
    for L, N in ((3, 6), (3, 7), (2, 16), (2, 64)):
        gammas = np.geomspace(0.02, 20, 9)
        pts = []
        for g in gammas:
            P = eng.P_for_gamma_cue(g, N, L)
            n_stored = int(min(50, max(10, 2_000_000 // P)))
            vals = [seed_overlap(L, N, P, n_stored, rng) for _ in range(4)]
            pts.append((float(eng.gamma_cue(L, N, P)), float(np.mean(vals))))
        out[(L, N)] = np.array(pts)
        print(f"L={L} N={N}: " + ", ".join(f"({g:.3g}, {m:.3f})" for g, m in pts))
    return out


def panel_b(rng, N: int = 128, trials: int = 400):
    P_grid = np.array([2, 4, 8, 12, 16, 24, 32, 48, 64])
    rec = []
    for P in P_grid:
        ok = 0
        for _ in range(trials):
            xi = rng.choice(np.array([-1, 1], dtype=np.int8), size=(P, 2, N))
            seeded = cue_seed_numpy(xi, xi[:1].copy(), known_layers=[0])
            ok += int(np.array_equal(seeded[0, 1], xi[0, 1]))
        rec.append(ok / trials)
        print(f"N={N} P={P:>3}: exact recovery {ok / trials:.3f}")
    return P_grid, np.array(rec), trials


def make_figure(a, b):
    import matplotlib.pyplot as plt

    apply_style()
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(7.2, 2.7), layout="constrained")
    g = np.geomspace(0.01, 40, 300)
    ax.plot(g, erf(1 / np.sqrt(2 * g)), color=THEORY, lw=1.2, label="profile")
    ax.plot(
        g,
        np.maximum(eng.cue_envelope(g), 0.0),
        color=THEORY,
        lw=1.0,
        ls="--",
        label="rigorous bound",
    )
    markers = {6: "o", 7: "s", 16: "^", 64: "D"}
    for (L, N), arr in a.items():
        ax.plot(
            arr[:, 0],
            arr[:, 1],
            markers[N],
            ms=3.5,
            mfc="white",
            mew=0.9,
            color=LAYER_COLORS[L],
            label=f"L = {L}, N = {N}",
        )
    ax.set_xscale("log")
    ax.set_xlabel(r"Reduced load of the seed, $\gamma_N^{\mathrm{cue}}$")
    ax.set_ylabel("Target overlap after the seed")
    ax.set_title("Seed from an intact cue (Proposition 2)")
    ax.set_ylim(-0.05, 1.05)
    ax.legend(loc="lower left", fontsize=7)

    P_grid, rec, trials = b
    N = 128
    P_fine = np.arange(2, 65)
    cheb = [max(0.0, 1.0 - N * float(eng.gamma_cue(2, N, P)) / 2.0) for P in P_fine]
    chern = [1.0 - eng.exact_recovery_failure_bound_L2(N, int(P)) for P in P_fine]
    se = np.sqrt(rec * (1 - rec) / trials)
    bx.errorbar(
        P_grid,
        rec,
        yerr=se,
        fmt="o",
        ms=3.5,
        mfc="white",
        mew=0.9,
        lw=0.7,
        color=LAYER_COLORS[2],
        label="simulation",
    )
    bx.plot(P_fine, chern, color=THEORY, lw=1.2, label="Chernoff bound")
    bx.plot(P_fine, cheb, color=REFERENCE, lw=1.0, ls="--", label="Chebyshev bound")
    bx.set_xlabel("Stored pairs P")
    bx.set_ylabel("Whole target recovered by the seed")
    bx.set_title(f"Exact recovery at L = 2, N = {N}")
    bx.set_ylim(-0.03, 1.03)
    bx.legend(loc="upper right", fontsize=7)
    return fig


def main() -> None:
    rng = np.random.default_rng(7)
    a = panel_a(rng)
    b = panel_b(rng)
    fig = make_figure(a, b)
    fig.savefig(ROOT / "docs" / "figures" / "cue_retrieval.png")
    print("saved docs/figures/cue_retrieval.png")


if __name__ == "__main__":
    main()
