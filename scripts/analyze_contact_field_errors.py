"""Contact-interval and local-field error report for one prediction.

The CLI ``evaluate`` reports pooled field RMSE divided by the separation-state
scales (``rho_a_sep``, ``p_a_sep``).  Those scales are much larger than the
late-time air values, so the headline can hide large local errors.  This
script adds the local-relative view and the contact error relative to ``R_s``;
it reads the prediction plus the cached observations and contact interval and
never trains or modifies anything.

Usage:
  PYTHONPATH=src python scripts/analyze_contact_field_errors.py \
    --cache outputs/nonideal/cache/r100_pbxw115_q0p1.npz \
    --prediction outputs/contact_air_pbxw115/pred_r100_pbxw115.npz \
    --label "original R100"
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy.interpolate import PchipInterpolator, RegularGridInterpolator


def _masked_local_rmse(pred: np.ndarray, target: np.ndarray) -> float:
    floor = 1.0e-12
    return float(np.sqrt(np.mean((pred / np.maximum(target, floor) - 1.0) ** 2)))


def analyze(cache_path: str, prediction_path: str, label: str) -> dict:
    with np.load(cache_path, allow_pickle=True) as cache:
        metadata = json.loads(str(cache["metadata"].item()))
        case = metadata["case"]
        contact_times = np.asarray(cache["contact_times"], dtype=float)
        contact_low = np.asarray(cache["contact_low"], dtype=float)
        contact_up = np.asarray(cache["contact_up"], dtype=float)
        contact_valid = np.asarray(cache["contact_valid"], bool)
        shock_times = np.asarray(cache["shock_times"], dtype=float)
        shock_radius = np.asarray(cache["shock_radius"], dtype=float)
        shock_valid = np.asarray(cache["shock_valid"], bool)
        obs_time = np.asarray(cache["obs_time"], dtype=float)
        obs_radius = np.asarray(cache["obs_radius"], dtype=float)
        target = {
            "rho": np.asarray(cache["obs_density"], dtype=float),
            "u": np.asarray(cache["obs_velocity"], dtype=float),
            "p": np.asarray(cache["obs_pressure"], dtype=float),
        }
        valid = {
            "rho": np.asarray(cache["valid_density"], bool),
            "u": np.asarray(cache["valid_velocity"], bool),
            "p": np.asarray(cache["valid_pressure"], bool),
        }
    with np.load(prediction_path, allow_pickle=True) as pred:
        prediction_case_id = (
            str(pred["case_id"]) if "case_id" in pred.files else None
        )
        times = np.asarray(pred["times"], dtype=float)
        zeta = np.asarray(pred["zeta"], dtype=float)
        rc = np.asarray(pred["contact_radius"], dtype=float)[:, 0]
        rs = np.asarray(pred["shock_radius"], dtype=float)[:, 0]
        fields = {
            "rho": np.asarray(pred["density"], dtype=float),
            "u": np.asarray(pred["velocity"], dtype=float),
            "p": np.asarray(pred["pressure"], dtype=float),
        }

    if prediction_case_id is not None and prediction_case_id != case["case_id"]:
        raise ValueError(
            f"prediction is for {prediction_case_id!r}, cache is {case['case_id']!r}"
        )
    # The official evaluate CLI uses the case's PCHIP shock trajectory at the
    # observation times, not a linear interpolation of the sampled prediction
    # grid.  The difference matters at the shock boundary: the linear grid
    # rejects points whose exact zeta is 1.0, and those points dominate the
    # shock-region squared error.
    shock_ok = shock_valid & np.isfinite(shock_times) & np.isfinite(shock_radius)
    shock = PchipInterpolator(
        shock_times[shock_ok], shock_radius[shock_ok], extrapolate=False
    )
    tau = (contact_times - times[0]) / (times[-1] - times[0])
    contact_use = (
        contact_valid
        & (contact_times >= times[0])
        & (contact_times <= times[-1])
        & np.isfinite(contact_low)
        & np.isfinite(contact_up)
    )
    rc_at_contact = np.interp(contact_times[contact_use], times, rc)
    rs_at_contact = np.asarray(shock(contact_times[contact_use]), dtype=float)
    low = contact_low[contact_use]
    up = contact_up[contact_use]
    widths = up - low
    positive = widths > 0.0
    cell = (
        float(np.median(widths[positive]))
        if np.any(positive)
        else float(case["charge_radius_m"]) / 500.0
    )
    distance = np.maximum(low - rc_at_contact, 0.0) + np.maximum(
        rc_at_contact - up, 0.0
    )
    covered = distance == 0.0
    contact = {
        "n_frames": int(contact_use.sum()),
        "mean_cells": float(np.mean(distance / cell)),
        "rmse_cells": float(np.sqrt(np.mean((distance / cell) ** 2))),
        "max_cells": float(np.max(distance / cell)),
        "coverage": float(np.mean(covered)),
        "signed_offset_cells": float(
            np.mean((rc_at_contact - 0.5 * (low + up)) / cell)
        ),
        "mean_abs_mm": float(np.mean(distance) * 1.0e3),
        # Frame-equal relative error: mean(distance / R_s), not
        # mean(distance) / mean(R_s).  The two differ by ~65% on R100 because
        # the early frames have smaller R_s and larger relative error.
        "mean_relative_Rs": float(np.mean(distance / rs_at_contact)),
        "mean_distance_over_mean_Rs": float(
            np.mean(distance) / np.mean(rs_at_contact)
        ),
        "cell_relative_Rs": float(cell / np.mean(rs_at_contact)),
    }

    interpolators = {
        name: RegularGridInterpolator(
            (times, zeta), fields[name], bounds_error=False, fill_value=np.nan
        )
        for name in fields
    }
    rc_obs = np.interp(obs_time, times, rc)
    rs_obs = np.asarray(shock(obs_time), dtype=float)
    zeta_obs = (obs_radius - rc_obs) / (rs_obs - rc_obs)
    base = (
        (obs_time >= times[0])
        & (obs_time <= times[-1])
        & np.isfinite(zeta_obs)
        & (zeta_obs >= 0.0)
        & (zeta_obs <= 1.0)
    )
    points = np.column_stack([obs_time, np.clip(zeta_obs, 0.0, 1.0)])
    time_fraction = (obs_time - times[0]) / (times[-1] - times[0])
    air: dict[str, dict] = {}
    for name, interp in interpolators.items():
        predicted = np.asarray(interp(points), dtype=float)
        use = (
            base
            & valid[name]
            & np.isfinite(predicted)
            & np.isfinite(target[name])
        )
        z = zeta_obs[use]
        tfrac = time_fraction[use]
        p = predicted[use]
        c = target[name][use]

        def region(mask: np.ndarray) -> dict:
            if not np.any(mask):
                return {"n": 0}
            return {
                "n": int(mask.sum()),
                "local_rel_rmse": _masked_local_rmse(p[mask], c[mask]),
            }

        air[name] = {
            "n": int(use.sum()),
            "local_rel_rmse": _masked_local_rmse(p, c),
            "near_contact_0p15": region(z < 0.15),
            "mid_0p15_0p9": region((z >= 0.15) & (z < 0.9)),
            "shock_0p9_1": region(z >= 0.9),
            "final_2pct_time": region(tfrac >= 0.98),
        }

    return {
        "label": label,
        "case_id": case["case_id"],
        "prediction": str(prediction_path),
        "contact": contact,
        "air_local": air,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", required=True)
    parser.add_argument("--prediction", required=True)
    parser.add_argument("--label", default="")
    args = parser.parse_args()
    report = analyze(args.cache, args.prediction, args.label or Path(args.cache).stem)
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
