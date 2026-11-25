#!/usr/bin/env python3
"""PBXW-115 PINN/ALE peak overpressure vs Henrych and Kinney-Graham.

Mirrors the ideal-explosive figure set:
  * peak_overpressure_vs_Z.png  (top: ALE/PINN/empirical; bottom: relative gaps)
  * peak_overpressure_vs_Z.csv  (the table read by plot_empirical_deviations.py)

Run plot_empirical_deviations.py afterwards for the absolute-error and
relative-deviation figure sets.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

AMBIENT = 101320.0
RHO_PBXW = 1792.0
RHO_TNT = 1630.0
E0 = 6.0e9
Q0_EFF = 1.0e9


def henrych_dp_pa(z: np.ndarray) -> np.ndarray:
    z = np.asarray(z, dtype=np.float64)
    out = np.full_like(z, np.nan)
    m1 = (z >= 0.05) & (z <= 0.3)
    m2 = (z > 0.3) & (z <= 1.0)
    m3 = (z > 1.0) & (z <= 10.0)
    out[m1] = (1.40717 / z[m1] + 0.55397 / z[m1] ** 2
               - 0.03572 / z[m1] ** 3 + 0.000625 / z[m1] ** 4)
    out[m2] = (0.61938 / z[m2] - 0.03262 / z[m2] ** 2
               + 0.21324 / z[m2] ** 3)
    out[m3] = (0.0662 / z[m3] + 0.405 / z[m3] ** 2
               + 0.3288 / z[m3] ** 3)
    return out * 1.0e6


def kinney_graham_dp_pa(z: np.ndarray, p0: float = AMBIENT) -> np.ndarray:
    z = np.asarray(z, dtype=np.float64)
    numerator = 808.0 * (1.0 + (z / 4.5) ** 2)
    denominator = (
        np.sqrt(1.0 + (z / 0.048) ** 2)
        * np.sqrt(1.0 + (z / 0.32) ** 2)
        * np.sqrt(1.0 + (z / 1.35) ** 2)
    )
    return p0 * numerator / denominator


def _relative(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    with np.errstate(divide="ignore", invalid="ignore"):
        return (a - b) / b * 100.0


def load_case(cache: Path, pred: Path):
    with np.load(cache) as d:
        meta = json.loads(str(d["metadata"]))
        t = np.asarray(d["shock_times"], dtype=float)
        rs = np.asarray(d["shock_radius"], dtype=float)
        shock_ok = np.asarray(d["shock_valid"]).astype(bool)
        obs_p = np.asarray(d["obs_pressure"], dtype=float)
        obs_f = np.asarray(d["obs_frame"], dtype=np.int64)
        valid_p = (
            np.asarray(d["valid_pressure"]).astype(bool)
            if "valid_pressure" in d.files
            else np.ones_like(obs_p, dtype=bool)
        )
    with np.load(pred) as d:
        pred_t = np.asarray(d["times"], dtype=float)
        pred_p = np.asarray(d["pressure"], dtype=float)[:, -1]
        zeta = np.asarray(d["zeta"], dtype=float)
    if zeta[-1] != 1.0:
        raise SystemExit(f"{pred}: last zeta is {zeta[-1]!r}, expected 1.0")
    r0 = float(meta["case"]["charge_radius_m"])
    t0 = float(meta["case"]["t0"])
    mass = 4.0 / 3.0 * np.pi * r0 ** 3 * RHO_PBXW
    w_tnt = mass * ((E0 + Q0_EFF) / RHO_PBXW) / (E0 / RHO_TNT)
    w13 = w_tnt ** (1.0 / 3.0)

    peak = np.full(t.shape, -np.inf)
    use = valid_p & np.isfinite(obs_p)
    np.maximum.at(peak, obs_f[use], obs_p[use])
    frame_ok = shock_ok & (t >= t0) & np.isfinite(peak) & (rs > 0.0)
    frame_times = t[frame_ok]
    rs_data = rs[frame_ok]
    dp_data = peak[frame_ok] - AMBIENT
    p_model = np.interp(frame_times, pred_t, pred_p)
    dp_model = p_model - AMBIENT
    good = np.isfinite(dp_model) & np.isfinite(dp_data)
    frame_times = frame_times[good]
    rs_data = rs_data[good]
    dp_data = dp_data[good]
    dp_model = dp_model[good]
    z = rs_data / w13
    dp_h = henrych_dp_pa(z)
    dp_k = kinney_graham_dp_pa(z)
    order = np.argsort(z)
    return {
        "time_s": frame_times[order],
        "R_s_m": rs_data[order],
        "Z": z[order],
        "dp_data": dp_data[order],
        "dp_model": dp_model[order],
        "dp_h": dp_h[order],
        "dp_k": dp_k[order],
        "w_tnt": w_tnt,
    }


def write_csv(path: Path, data: dict[str, np.ndarray]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow([
            "time_s", "R_s_m", "Z_m_kg13",
            "dp_data_Pa", "dp_model_Pa",
            "dp_Henrych_Pa", "dp_KinneyGraham_Pa",
            "model_minus_data_Pa",
            "data_minus_Henrych_Pa", "data_minus_KG_Pa",
            "model_minus_Henrych_Pa", "model_minus_KG_Pa",
        ])
        for row in zip(
            data["time_s"], data["R_s_m"], data["Z"],
            data["dp_data"], data["dp_model"], data["dp_h"], data["dp_k"],
            data["dp_model"] - data["dp_data"],
            data["dp_data"] - data["dp_h"], data["dp_data"] - data["dp_k"],
            data["dp_model"] - data["dp_h"], data["dp_model"] - data["dp_k"],
        ):
            writer.writerow([f"{value:.12g}" for value in row])


def plot_main(path: Path, data: dict[str, np.ndarray], label: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": [
            "Microsoft YaHei", "SimHei", "DengXian", "DejaVu Sans",
        ],
        "axes.unicode_minus": False,
        "font.size": 11,
        "axes.labelsize": 12,
        "axes.titlesize": 12,
        "legend.fontsize": 9,
        "xtick.labelsize": 10,
        "ytick.labelsize": 10,
        "axes.grid": True,
        "grid.alpha": 0.35,
        "grid.linestyle": "--",
    })

    z = data["Z"]
    dp_data = data["dp_data"]
    dp_model = data["dp_model"]
    dp_h = data["dp_h"]
    dp_k = data["dp_k"]
    w_tnt = data["w_tnt"]

    fig, (ax, ax2) = plt.subplots(
        2, 1, figsize=(7.4, 8.0), sharex=True,
        gridspec_kw={"height_ratios": [2.1, 1.0]},
    )
    marker_step = max(1, z.size // 28)
    ax.loglog(z, dp_data / 1.0e6, color="black", marker="o", markersize=3.2,
              markerfacecolor="none", markevery=marker_step, linewidth=1.2,
              label="ALE 数据（激波后峰值）")
    ax.loglog(z, dp_model / 1.0e6, color="#d62728", linewidth=2.2,
              label="PINN 模型")
    mask_h = np.isfinite(dp_h)
    ax.loglog(z[mask_h], dp_h[mask_h] / 1.0e6, color="#1f77b4",
              linestyle="--", linewidth=1.8, label="Henrych（1979）")
    ax.loglog(z, dp_k / 1.0e6, color="#2ca02c", linestyle="-.",
              linewidth=1.8, label="Kinney–Graham（1985）")
    ax.set_ylabel(r"峰值超压 $\Delta p$ (MPa)")
    ax.set_xlabel(r"比例距离 $Z = R_s/W^{1/3}$ (m·kg$^{-1/3}$)")
    ax.set_xlim(max(0.08, z.min() * 0.92), z.max() * 1.08)
    ax.legend(loc="best", frameon=True, framealpha=0.95)
    ax.text(
        0.03, 0.05,
        f"$W={w_tnt:.3f}$ kg TNT\n自由空气爆炸\n"
        f"$Z={z.min():.2f}$–${z.max():.2f}$",
        transform=ax.transAxes, fontsize=8.5, va="bottom",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.85,
                  edgecolor="0.7"),
    )

    rel_model_data = _relative(dp_model, dp_data)
    rel_data_h = _relative(dp_data, dp_h)
    rel_data_k = _relative(dp_data, dp_k)
    ax2.axhline(0.0, color="0.4", linewidth=0.9)
    ax2.plot(z, rel_model_data, color="#d62728", linewidth=1.8,
             label="PINN − ALE 数据")
    ax2.plot(z, rel_data_h, color="#1f77b4", linestyle="--", linewidth=1.4,
             label="ALE 数据 − Henrych")
    ax2.plot(z, rel_data_k, color="#2ca02c", linestyle="-.", linewidth=1.4,
             label="ALE 数据 − Kinney–Graham")
    ax2.set_xscale("log")
    ax2.set_xlabel(r"比例距离 $Z$ (m·kg$^{-1/3}$)")
    ax2.set_ylabel("相对偏差 (%)")
    ax2.legend(loc="best", ncol=1, frameon=True)
    finite = np.concatenate([
        rel_model_data[np.isfinite(rel_model_data)],
        rel_data_h[np.isfinite(rel_data_h)],
        rel_data_k[np.isfinite(rel_data_k)],
    ])
    if finite.size:
        lo, hi = np.percentile(finite, [2.0, 98.0])
        pad = max(2.0, 0.15 * max(abs(lo), abs(hi)))
        ax2.set_ylim(min(lo - pad, -5.0), max(hi + pad, 5.0))
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)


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
    parser.add_argument("--out-root", type=Path,
                        default=Path("outputs/empirical_comparison_pbxw115"))
    args = parser.parse_args()

    cases = [
        ("R50", args.r50_cache, args.r50_pred, "r50"),
        ("R100 零样本", args.r100_cache, args.r100_pred, "r100_zero_shot"),
    ]
    for label, cache, pred, slug in cases:
        data = load_case(cache, pred)
        out_dir = Path(f"{args.out_root}_{slug}")
        csv_path = out_dir / "peak_overpressure_vs_Z.csv"
        write_csv(csv_path, data)
        png_path = out_dir / "peak_overpressure_vs_Z.png"
        plot_main(png_path, data, label)
        print(f"{label}: W_TNT={data['w_tnt']:.4f} kg, n={data['Z'].size}, "
              f"Z={data['Z'].min():.3f}..{data['Z'].max():.3f}")
        print("  wrote", csv_path)
        print("  wrote", png_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
