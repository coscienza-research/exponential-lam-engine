"""Stability of a stored configuration and the three rates of Proposition 1.

(a) One-step overlap at a stored configuration (L = 2) against the number of
    stored tuples, Monte Carlo against the closed form erf(1/sqrt(2 gamma)) and
    the rigorous finite-N envelope max{1 - gamma_N, 0} of Proposition 1(i).
(b) Distance of the exact stability rate rho_L (Proposition 1(ii) and (iv))
    from the counting limit L log 2 (part (iii)), against the number of layers.

Run:  python examples/storage_capacity.py      (about one minute on one CPU core)
Output: docs/figures/storage_capacity.png
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from _style import LAYER_COLORS, REFERENCE, THEORY, apply_style  # noqa: E402

import lam_engine as eng  # noqa: E402


def one_step_overlap(xi: np.ndarray, mu: int) -> float:
    """m^(1) at the stored configuration xi[mu] (exact field; ties count zero)."""
    H = eng.compute_local_field(xi, xi[mu], mode="exact")
    return float(np.mean(xi[mu] * np.sign(H)))


def simulate(L: int, N: int, P_grid, n_disorder: int, n_stored: int, rng):
    rows = []
    for P in P_grid:
        vals = []
        for _ in range(n_disorder):
            xi = rng.choice(np.array([-1, 1], dtype=np.int8), size=(P, L, N))
            mus = rng.choice(P, size=min(P, n_stored), replace=False)
            vals.append(np.mean([one_step_overlap(xi, int(m)) for m in mus]))
        rows.append((P, float(np.mean(vals)), float(np.std(vals))))
    return np.array(rows)


def make_figure(data: dict, L: int = 2):
    import matplotlib.pyplot as plt

    apply_style()
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(7.2, 2.7), layout="constrained")

    shades = {6: "#56B4E9", 8: LAYER_COLORS[2]}
    for N, arr in data.items():
        P_fine = np.unique(np.geomspace(2, arr[-1, 0] * 1.5, 300).astype(int))
        ax.plot(
            P_fine,
            eng.m1_theory_gamma(eng.gamma_eff(P_fine, N, L)),
            color=shades[N],
            lw=1.2,
        )
        env = eng.chebyshev_overlap_bound(eng.gamma_N_exact(P_fine, N, L))
        ax.plot(P_fine, env, color=shades[N], lw=1.0, ls="--")
        ax.errorbar(
            arr[:, 0],
            arr[:, 1],
            yerr=arr[:, 2],
            fmt="o",
            ms=3.5,
            color=shades[N],
            mfc="white",
            mew=1.0,
            capsize=0,
            lw=0.8,
        )
    ax.text(200, 0.45, "N = 6", ha="right", color=shades[6], fontsize=8)
    ax.text(3e4, 0.85, "N = 8", ha="left", color=shades[8], fontsize=8)
    ax.set_xscale("log")
    ax.set_xlabel("Stored tuples P")
    ax.set_ylabel("One-step overlap at a stored tuple")
    ax.set_title(f"Stability of one stored tuple (L = {L})")
    ax.plot([], [], color=REFERENCE, lw=1.2, label="closed form")
    ax.plot([], [], color=REFERENCE, lw=1.0, ls="--", label="rigorous envelope")
    ax.plot([], [], "o", color=REFERENCE, mfc="white", ms=3.5, label="simulation")
    ax.legend(loc="lower left")
    ax.set_ylim(-0.05, 1.05)
    ax.set_xlim(0.1, 1.5e6)

    Ls = np.arange(2, 9)
    rho = np.array([eng.saddle_point(int(k))["rho_L"] for k in Ls])
    gap = Ls * np.log(2.0) - rho
    bx.semilogy(Ls, gap, "o-", color=THEORY, ms=3.5, lw=1.2)
    for k in (0, 1):
        bx.annotate(
            f"{gap[k]:.2g}",
            (Ls[k], gap[k]),
            xytext=(6, 2),
            textcoords="offset points",
            fontsize=8,
        )
    bx.set_xlabel("Layers L")
    bx.set_ylabel(r"Counting limit minus rate, $L\log 2-\rho_L$")
    bx.set_title("The stability rate approaches the counting limit")
    bx.set_xticks(Ls)
    bx.margins(x=0.06)
    return fig


def main() -> None:
    rng = np.random.default_rng(20261223)
    L = 2
    data = {}
    for N, top in ((6, 3e4), (8, 4e5)):
        grid = np.unique(np.geomspace(10, top, 11).astype(int))
        data[N] = simulate(L, N, grid, n_disorder=3, n_stored=20, rng=rng)
        for P, m, s in data[N]:
            print(f"L={L} N={N} P={int(P):>7d}  m1 = {m:.3f} +- {s:.3f}")
    fig = make_figure(data, L)
    out = ROOT / "docs" / "figures" / "storage_capacity.png"
    fig.savefig(out)
    print("saved", out.relative_to(ROOT))


if __name__ == "__main__":
    main()
