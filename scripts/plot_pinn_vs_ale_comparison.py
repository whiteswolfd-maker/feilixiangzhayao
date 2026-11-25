#!/usr/bin/env python3
"""PINN prediction vs ALE vs Henrych/Kinney-Graham peak overpressure.

The PINN curve is the AirNet pressure at zeta=1 (the shock inner edge) on the
prediction time grid; the ALE curve is the frame maximum pressure from the
version-8 caches.  Both are scaled by the same TNT-equivalent mass.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from plot_blast_comparison import (  # noqa: E402
    AQUA, BLUE, GRID, ORANGE, SECONDARY, SURFACE, TEXT,
    AMBIENT_PA, ale_curve, henrych_mpa, kinney_graham_mpa,
)


def pred_curve(path: Path, w_tnt: float) -> tuple[np.ndarray, np.ndarray]:
    with np.load(path) as d:
        times = np.asarray(d["times"], dtype=float)
        pressure = np.asarray(d["pressure"], dtype=float)
        shock_r = np.asarray(d["shock_radius"], dtype=float)[:, 0]
        zeta = np.asarray(d["zeta"], dtype=float)
    if zeta[-1] != 1.0:
        raise SystemExit(f"{path}: last zeta is {zeta[-1]!r}, expected 1.0")
    dp = (pressure[:, -1] - AMBIENT_PA) / 1.0e6
    z = shock_r / w_tnt ** (1.0 / 3.0)
    keep = dp > 0.0
    return z[keep], dp[keep]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--r50-cache", type=Path,
                        default=Path("outputs/nonideal/cache/r50_pbxw115_q0p1.npz"))
    parser.add_argument("--r100-cache", type=Path,
                        default=Path("outputs/nonideal/cache/r100_pbxw115_q0p1.npz"))
    parser.add_argument("--r50-pred", type=Path,
                        default=Path("outputs/contact_air_pbxw115/pred_r50_pbxw115.npz"))
    parser.add_argument("--r100-pred", type=Path,
                        default=Path("outputs/contact_air_pbxw115/pred_r100_pbxw115.npz"))
    parser.add_argument("--out", type=Path,
                        default=Path("outputs/blast_comparison"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    cases = [
        ("R50 (trained)", args.r50_cache, args.r50_pred),
        ("R100 (zero-shot)", args.r100_cache, args.r100_pred),
    ]
    zz = np.logspace(np.log10(0.05), np.log10(1.5), 500)
    henry = henrych_mpa(zz)
    kg = kinney_graham_mpa(zz)

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9,
        "axes.edgecolor": SECONDARY,
        "axes.labelcolor": TEXT,
        "xtick.color": SECONDARY,
        "ytick.color": SECONDARY,
        "text.color": TEXT,
        "figure.facecolor": SURFACE,
        "axes.facecolor": SURFACE,
    })

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.8), dpi=160, sharey=True)
    for ax, (title, cache, pred) in zip(axes, cases):
        z_ale, dp_ale, w_tnt = ale_curve(cache)
        z_pred, dp_pred = pred_curve(pred, w_tnt)
        ax.loglog(
            z_pred, dp_pred, color=BLUE, lw=1.7, marker="o",
            markersize=3.4, markevery=max(1, len(z_pred) // 24),
            markeredgecolor=SURFACE, markeredgewidth=0.5,
            label="PINN prediction", zorder=4,
        )
        ax.loglog(
            z_ale, dp_ale, color=ORANGE, lw=1.7, marker="s",
            markersize=3.2, markevery=max(1, len(z_ale) // 24),
            markeredgecolor=SURFACE, markeredgewidth=0.5,
            label="ALE (LS-DYNA)", zorder=3,
        )
        ax.loglog(zz, henry, color=AQUA, lw=1.5, ls="--",
                  label="Henrych (TNT)", zorder=2)
        ax.loglog(zz, kg, color=SECONDARY, lw=1.4, ls="-.",
                  label="Kinney-Graham (TNT)", zorder=2)

        ax.text(1.28, henrych_mpa(np.asarray([1.28]))[0] * 1.06,
                "Henrych", color=TEXT, fontsize=7.5, ha="left", va="bottom")
        ax.text(1.28, kinney_graham_mpa(np.asarray([1.28]))[0] * 0.92,
                "Kinney-Graham", color=TEXT, fontsize=7.5, ha="left", va="top")

        ax.set_xlim(0.05, 1.55)
        ax.set_ylim(0.2, 100.0)
        ax.grid(True, which="major", color=GRID, lw=0.7)
        ax.grid(True, which="minor", color=GRID, lw=0.4, alpha=0.6)
        ax.set_title(f"{title}   (W_TNT = {w_tnt:.2f} kg)",
                     fontsize=10, loc="left", pad=6)
        ax.set_xlabel("Scaled distance  Z = R / W_TNT$^{1/3}$  (m/kg$^{1/3}$)")
        if title.startswith("R50"):
            ax.set_ylabel("Peak overpressure  $\\Delta p$  (MPa)")
        ax.legend(loc="upper right", frameon=False, fontsize=7.8)

    fig.suptitle(
        "PBXW-115 peak overpressure: PINN prediction vs ALE vs TNT empirical curves",
        fontsize=11, x=0.01, ha="left",
    )
    fig.text(
        0.01, 0.005,
        "PINN: AirNet pressure at zeta=1; ALE: frame maximum pressure. "
        "TNT-equivalent W from (E0+Q0_eff)/rho_PBXW vs E0/rho_TNT; Q0_eff=1 GPa.",
        fontsize=7.2, color=SECONDARY, ha="left", va="bottom",
    )
    fig.tight_layout(rect=(0.0, 0.03, 1.0, 0.92))
    png = args.out / "pbxw115_pinn_vs_ale_henrych_kg.png"
    pdf = args.out / "pbxw115_pinn_vs_ale_henrych_kg.pdf"
    fig.savefig(png, dpi=160, facecolor=SURFACE)
    fig.savefig(pdf, facecolor=SURFACE)
    print("wrote", png)
    print("wrote", pdf)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
