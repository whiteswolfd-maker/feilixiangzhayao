#!/usr/bin/env python3
"""Compare the PBXW-115 ALE R50/R100 peak overpressure with Henrych and
Kinney-Graham (KG; interpreted from the user's "KB") TNT free-air curves.

The ALE curve is the maximum absolute pressure in each valid shock frame
(the shock-front value) from the version-8 contact-air caches.  The TNT
equivalent mass is derived from the effective detonation energy:

    W_TNT = W_PBXW * (E0 + Q0_eff)/rho_PBXW / (E0_TNT/rho_TNT)

with Q0_eff = 1 GPa (the production ALE value), E0 = 6 GPa for both.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

AMBIENT_PA = 101320.0
RHO_PBXW = 1792.0
RHO_TNT = 1630.0
E0 = 6.0e9
Q0_EFF = 1.0e9

# Validated reference palette (dataviz skill reference instance).
BLUE = "#2a78d6"
ORANGE = "#eb6834"
AQUA = "#1baf7a"
SURFACE = "#fcfcfb"
TEXT = "#0b0b0b"
SECONDARY = "#52514e"
GRID = "#e4e3de"


def henrych_mpa(z: np.ndarray) -> np.ndarray:
    """Henrych (1979) free-air peak overpressure, MPa, Z in m/kg^(1/3)."""
    z = np.asarray(z, dtype=float)
    out = np.full_like(z, np.nan)
    m1 = (z >= 0.05) & (z <= 0.3)
    out[m1] = (
        1.40717 / z[m1]
        + 0.55397 / z[m1] ** 2
        - 0.03572 / z[m1] ** 3
        + 0.000625 / z[m1] ** 4
    )
    m2 = (z > 0.3) & (z <= 1.0)
    out[m2] = (
        0.61938 / z[m2]
        - 0.03262 / z[m2] ** 2
        + 0.21324 / z[m2] ** 3
    )
    m3 = (z > 1.0) & (z <= 10.0)
    out[m3] = (
        0.0662 / z[m3]
        + 0.405 / z[m3] ** 2
        + 0.3288 / z[m3] ** 3
    )
    return out


def kinney_graham_mpa(z: np.ndarray) -> np.ndarray:
    """Kinney & Graham (1985) free-air peak overpressure, MPa."""
    z = np.asarray(z, dtype=float)
    ratio = 808.0 * (1.0 + (z / 4.5) ** 2) / np.sqrt(
        (1.0 + (z / 0.048) ** 2)
        * (1.0 + (z / 0.32) ** 2)
        * (1.0 + (z / 1.35) ** 2)
    )
    return ratio * (AMBIENT_PA / 1.0e6)


def ale_curve(cache: Path) -> tuple[np.ndarray, np.ndarray, float]:
    with np.load(cache) as d:
        obs_p = np.asarray(d["obs_pressure"], dtype=float)
        obs_f = np.asarray(d["obs_frame"], dtype=np.int64)
        shock_r = np.asarray(d["shock_radius"], dtype=float)
        shock_ok = np.asarray(d["shock_valid"]).astype(bool)
        valid_p = (
            np.asarray(d["valid_pressure"]).astype(bool)
            if "valid_pressure" in d.files
            else np.ones_like(obs_p, dtype=bool)
        )
        meta = None
        if "metadata" in d.files:
            import json
            meta = json.loads(str(d["metadata"]))
    rows: list[tuple[float, float]] = []
    for frame in np.flatnonzero(shock_ok):
        mask = (obs_f == frame) & valid_p
        if not np.any(mask):
            continue
        peak = float(np.max(obs_p[mask])) - AMBIENT_PA
        if peak > 0.0:
            rows.append((float(shock_r[frame]), peak))
    rows_array = np.asarray(sorted(rows), dtype=float)
    r0 = float(meta["case"]["charge_radius_m"])
    mass = 4.0 / 3.0 * np.pi * r0 ** 3 * RHO_PBXW
    w_tnt = mass * ((E0 + Q0_EFF) / RHO_PBXW) / (E0 / RHO_TNT)
    z = rows_array[:, 0] / w_tnt ** (1.0 / 3.0)
    dp = rows_array[:, 1] / 1.0e6
    return z, dp, w_tnt


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--r50", type=Path,
        default=Path("outputs/nonideal/cache/r50_pbxw115_q0p1.npz"),
    )
    parser.add_argument(
        "--r100", type=Path,
        default=Path("outputs/nonideal/cache/r100_pbxw115_q0p1.npz"),
    )
    parser.add_argument(
        "--out", type=Path,
        default=Path("outputs/blast_comparison"),
    )
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    cases = [
        ("R50", args.r50),
        ("R100", args.r100),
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

    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.6), dpi=160, sharey=True)
    for ax, (label, cache) in zip(axes, cases):
        z_ale, dp_ale, w_tnt = ale_curve(cache)
        ax.loglog(
            z_ale, dp_ale, color=BLUE, lw=1.6, marker="o",
            markersize=3.2, markevery=max(1, len(z_ale) // 25),
            markeredgecolor=SURFACE, markeredgewidth=0.5,
            label="ALE (LS-DYNA, PBXW-115)", zorder=3,
        )
        ax.loglog(zz, henry, color=ORANGE, lw=1.6, ls="--",
                  label="Henrych (TNT)", zorder=2)
        ax.loglog(zz, kg, color=AQUA, lw=1.6, ls="-.",
                  label="Kinney-Graham (TNT)", zorder=2)

        # Direct labels at the right end (aqua needs visible labels).
        ax.text(1.28, henrych_mpa(np.asarray([1.28]))[0] * 1.08,
                "Henrych", color=TEXT, fontsize=8, ha="left", va="bottom")
        ax.text(1.28, kinney_graham_mpa(np.asarray([1.28]))[0] * 1.08,
                "Kinney-Graham", color=TEXT, fontsize=8, ha="left", va="bottom")
        i_end = int(np.argmax(z_ale))
        ax.text(z_ale[i_end] * 0.96, dp_ale[i_end] * 0.82,
                "ALE", color=TEXT, fontsize=8, ha="right", va="top")

        ax.set_xlim(0.05, 1.55)
        ax.set_ylim(0.2, 100.0)
        ax.grid(True, which="major", color=GRID, lw=0.7)
        ax.grid(True, which="minor", color=GRID, lw=0.4, alpha=0.6)
        ax.set_title(
            f"{label}  (W_TNT = {w_tnt:.2f} kg)", fontsize=10, color=TEXT,
            loc="left", pad=6,
        )
        ax.set_xlabel("Scaled distance  Z = R / W_TNT$^{1/3}$  (m/kg$^{1/3}$)")
        if label == "R50":
            ax.set_ylabel("Peak overpressure  $\\Delta p$  (MPa)")
        ax.legend(loc="upper right", frameon=False, fontsize=8)

    fig.suptitle(
        "PBXW-115 R50/R100 ALE peak overpressure vs Henrych and Kinney-Graham",
        fontsize=11, color=TEXT, x=0.01, ha="left",
    )
    fig.text(
        0.01, 0.005,
        "ALE: LS-DYNA ALE1D, effective Q0 = 1 GPa.  W_TNT from "
        "(E0+Q0_eff)/rho_PBXW vs E0/rho_TNT; not a fit.",
        fontsize=7.5, color=SECONDARY, ha="left", va="bottom",
    )
    fig.tight_layout(rect=(0.0, 0.03, 1.0, 0.93))
    png = args.out / "pbxw115_overpressure_R50_R100_vs_henrych_kg.png"
    pdf = args.out / "pbxw115_overpressure_R50_R100_vs_henrych_kg.pdf"
    fig.savefig(png, dpi=160, facecolor=SURFACE)
    fig.savefig(pdf, facecolor=SURFACE)
    print("wrote", png)
    print("wrote", pdf)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
