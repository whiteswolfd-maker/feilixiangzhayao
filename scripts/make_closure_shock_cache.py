#!/usr/bin/env python3
"""Create cache copies whose shock trajectory is a low-dimensional closure.

The closure is fitted to the R50 ALE shock only:
    R_s(t) / R_sep = sum_k c_k T_k(2 tau / tau_max - 1),
    tau = (t - t0) / t0.
The R100 cache is evaluated with the R50 coefficients and its own t0/R_sep;
it never reads the R100 shock arrays.  This is the "physics/zero-network shock
boundary" experiment: the AirNet still solves inside the moving domain, and the
shock is a prescribed boundary, not a second neural network.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from numpy.polynomial import chebyshev as C


def _fit(r50_path: Path, degree: int):
    data = np.load(r50_path, allow_pickle=True)
    metadata = json.loads(str(data["metadata"]))
    precursor = metadata["precursor"]
    t0 = float(precursor["t0"])
    r_sep = float(precursor["R_sep"])
    times = np.asarray(data["shock_times"], dtype=np.float64)
    radii = np.asarray(data["shock_radius"], dtype=np.float64)
    valid = np.asarray(data["shock_valid"], dtype=bool)
    mask = valid & (times >= t0)
    t, r = times[mask], radii[mask]
    keep = np.concatenate(([True], np.diff(t) > 0.0))
    t, r = t[keep], r[keep]
    tau = (t - t0) / t0
    tau_max = float(tau[-1])
    y = r / r_sep
    coef = C.chebfit(2.0 * tau / tau_max - 1.0, y, degree)
    return coef, tau_max


def _closure(times: np.ndarray, t0: float, r_sep: float,
             coef: np.ndarray, tau_max: float):
    tau = (times - t0) / t0
    x = 2.0 * tau / tau_max - 1.0
    y = C.chebval(x, coef)
    dy = C.chebval(x, C.chebder(coef)) * (2.0 / tau_max)
    radius = r_sep * y
    speed = r_sep / t0 * dy
    y0 = float(C.chebval(-1.0, coef))
    dy0 = float(C.chebval(-1.0, C.chebder(coef)) * (2.0 / tau_max))
    r0 = r_sep * y0
    d0 = r_sep / t0 * dy0
    before = tau < 0.0
    radius = np.where(before, r0 + d0 * (times - t0), radius)
    speed = np.where(before, d0, speed)
    return radius, speed, r0, d0


def _rewrite(source: Path, target: Path, coef: np.ndarray,
             tau_max: float, label: str) -> None:
    data = np.load(source, allow_pickle=True)
    metadata = json.loads(str(data["metadata"]))
    precursor = metadata["precursor"]
    t0 = float(precursor["t0"])
    r_sep = float(precursor["R_sep"])
    times = np.asarray(data["shock_times"], dtype=np.float64)
    radius, speed, r0, d0 = _closure(times, t0, r_sep, coef, tau_max)

    arrays = {key: data[key] for key in data.files if key != "metadata"}
    arrays["shock_radius"] = radius
    arrays["shock_valid"] = np.ones_like(radius, dtype=bool)

    case = metadata["case"]
    case["initial"]["Rs_data_at_t0"] = float(r0)
    case["shock"].update({
        "n_samples": int(times.size),
        "n_valid": int(times.size),
        "segments": [{
            "start_s": float(times[0]),
            "end_s": float(times[-1]),
            "n_breakpoints": int(times.size),
            "interpolation": (
                "PCHIP (synthetic Chebyshev closure fitted to R50 ALE shock; "
                "not the target-case ALE shock)"
            ),
        }],
        "continuous_intervals": [[float(times[0]), float(times[-1])]],
        "outer_bounds": [float(times[0]), float(times[-1])],
        "invalid_frames": [],
        "plateaus": [],
        "rejected": [],
    })
    source_meta = metadata.setdefault("source", {})
    source_meta["shock_source"] = (
        f"chebyshev_closure_from_r50_degree{len(coef) - 1}"
    )
    source_meta["shock_source_note"] = (
        f"{label}: shock_radius/shock_valid replaced by the R50-fitted "
        "dimensional closure; observations and contact labels are unchanged ALE data"
    )
    source_meta["closure_t0_s"] = float(t0)
    source_meta["closure_r_sep_m"] = float(r_sep)
    source_meta["closure_r_s_t0_m"] = float(r0)
    source_meta["closure_d_s_t0_m_s"] = float(d0)
    metadata["case"] = case
    target.parent.mkdir(parents=True, exist_ok=True)
    np.savez(target, metadata=np.asarray(json.dumps(metadata)), **arrays)
    print(f"written: {target}  R(t0)={r0:.6g}  D(t0)={d0:.6g}  "
          f"D(end)={float(speed[-1]):.6g}")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--r50", type=Path,
                        default=Path("outputs/nonideal/cache/r50_pbxw115_q0p1.npz"))
    parser.add_argument("--r100", type=Path,
                        default=Path("outputs/nonideal/cache/r100_pbxw115_q0p1.npz"))
    parser.add_argument("--out-r50", type=Path,
                        default=Path("outputs/nonideal/cache/r50_pbxw115_q0p1_closure.npz"))
    parser.add_argument("--out-r100", type=Path,
                        default=Path("outputs/nonideal/cache/r100_pbxw115_q0p1_closure.npz"))
    parser.add_argument("--degree", type=int, default=16)
    args = parser.parse_args()
    coef, tau_max = _fit(args.r50, args.degree)
    print(f"closure degree={args.degree} tau_max={tau_max:.6f}")
    _rewrite(args.r50, args.out_r50, coef, tau_max, "R50")
    _rewrite(args.r100, args.out_r100, coef, tau_max, "R100")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
