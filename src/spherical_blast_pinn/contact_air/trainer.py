"""Alternating ContactNet/AirNet training.

One loop has two independent updates:

1. AirNet update with ``L_a``: ContactNet geometry is evaluated once and
   detached; AirNet fields and their ``t``/``zeta`` derivatives stay live.
2. ContactNet update with ``L_c``: AirNet fields and derivatives are evaluated
   **functionally** with frozen parameter values, while the ContactNet
   geometry and the predicted contact position stay differentiable.  The
   physical residual is not wrapped in ``no_grad``/``detach``.

Two Adam optimizers exist for the whole run.  After each backward pass the
trainer verifies that the non-target network has **no** gradient and that its
parameters did not move.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import random
import tempfile
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch

from .data import CaseData
from .losses import (
    LossError,
    TermResult,
    air_data_loss,
    air_ic_loss,
    combine_air,
    combine_contact,
    contact_data_loss,
    contact_ic_loss,
    contact_point_loss,
    contact_point_rmse,
    contact_violation_cells_rmse,
    contact_violation_rmse,
    data_coordinates,
    interface_loss,
    masked_rmse,
    pde_loss,
    right_loss,
    schedule_weights,
)
from .mapping import build_geometry
from .models import (
    AirNet,
    ContactFields,
    ContactNet,
    MillerClosure,
    air_fields_with_derivatives,
    closure_from_precursor,
    scales_from_precursor,
)
from .sampling import CaseBatch, sample_case_batch, split_counts


class TrainingError(RuntimeError):
    """Training cannot start or an isolation check failed."""


def _detach_contact(fields: ContactFields) -> ContactFields:
    return ContactFields(
        radius=fields.radius.detach(), speed=fields.speed.detach(),
        sigmoid=fields.sigmoid.detach(), raw=fields.raw.detach(),
        pressure=fields.pressure.detach(),
        relative_volume=fields.relative_volume.detach(),
    )


def _full(value: float, like: torch.Tensor) -> torch.Tensor:
    return torch.full_like(like, float(value))


def _theta_coverage(case: CaseData, times: torch.Tensor) -> dict[str, Any]:
    """Similarity-stage coverage of a sampled time set (reported only)."""
    values = times.detach().cpu().numpy().reshape(-1)
    if values.size == 0:
        return {"n": 0, "theta_min": None, "theta_max": None,
                "theta_median": None}
    theta = (values.astype(np.float64) - float(case.t0)) / float(case.time_scale)
    return {
        "n": int(theta.size),
        "theta_min": float(np.min(theta)),
        "theta_max": float(np.max(theta)),
        "theta_median": float(np.median(theta)),
    }


def _summarise(results: Sequence[TermResult], like: torch.Tensor) -> TermResult:
    if not results:
        return TermResult(total=torch.zeros((), dtype=like.dtype, device=like.device))
    total = sum(result.total for result in results) / float(len(results))
    counts: dict[str, int] = {}
    parts: dict[str, float] = {}
    for result in results:
        for name, value in result.counts.items():
            counts[name] = counts.get(name, 0) + int(value)
        for name, value in result.parts.items():
            parts[name] = parts.get(name, 0.0) + float(value)
    for name in parts:
        parts[name] /= float(len(results))
    return TermResult(total=total, counts=counts, parts=parts)


@dataclass
class TrainConfig:
    n_pde: int = 512
    n_ic: int = 128
    n_right: int = 128
    n_data: int = 128
    n_contact: int = 128
    loops: int = 2000
    learning_rate: float = 1.0e-4
    n_schedule: int = 2000
    log_every: int = 50
    checkpoint_every: int = 100
    validate_every: int = 100
    seed: int = 0
    gradient_clip: float = 0.0
    validation_holdout_fraction: float = 0.3
    validation_data_points: int = 256
    validation_contact_points: int = 256
    contact_data_weight: float = 1.0
    contact_normalization: str = "separation_radius"
    contact_loss_shape: str = "quadratic"
    contact_loss_beta: float = 1.0
    contact_smooth_l1_delta: float = 1.0
    contact_target: str = "interval"
    contact_point_scale: str = "separation_radius"
    #: Extra ContactNet-only optimizer steps per environmental loop.  In the
    #: joint/alternating stages the ContactNet objective is independent of the
    #: AirNet parameters, so spending more inner steps on it is a pure
    #: optimization change: no extra AirNet update, no extra sampling and no
    #: extra random number draws.  ``1`` is the historical behaviour.
    contact_inner_steps: int = 1
    #: Optional separate initial Adam learning rate for ContactNet.  ``None``
    #: means "same as learning_rate".  The CLI
    #: ``--contact-learning-rate`` still overrides it after a resume.
    contact_learning_rate: float | None = None
    #: Optional one-time ContactNet initialisation before loop 1.
    #: ``interval_lower`` fits the polynomial skip to the interval LOWER
    #: bound (a label; the midpoint is never used) in the configured feature
    #: space and zeroes the MLP output head.  It is a warm start, not a loss
    #: term: every subsequent step still minimises the interval hinge.
    contact_warm_start: str = "none"
    training_mode: str = "alternating"
    pressure_data_loss: str = "linear"
    pressure_boundary_loss: str = "linear"
    #: Density data-loss shape.  ``log`` compares log(rho) and therefore weights
    #: the low-density late-time air like a relative error instead of the
    #: separation-scale linear residual, which is dominated by the early field.
    density_data_loss: str = "linear"
    #: Optional closure-pressure multiplicative correction, stored as
    #: ``((x, factor), ...)`` with ``x=log(R_s/R0)/log(30)``.  It is a closure
    #: calibration (the uniform-release pressure is not the contact pressure),
    #: never a per-case label fit; an empty value leaves the historical closure.
    closure_pressure_correction: tuple[tuple[float, float], ...] | None = None
    #: Denominator scale of the correction's x coordinate,
    #: ``x=log(R_s/R0)/log(scale)``.  It is explicit so a future config with a
    #: different shock-progress normalisation cannot silently reuse the table
    #: on a different coordinate.
    closure_correction_shock_progress_max: float = 30.0
    #: Weight of the inverse-RH shock-boundary consistency term.  ``0`` keeps
    #: the historical loss; the forward RH term is always present.
    shock_consistency_weight: float = 0.0
    #: Loop at which the consistency term is switched on (warm-up schedule).
    shock_consistency_start_loop: int = 0
    physics_terms: str = "full"

    def __post_init__(self) -> None:
        for name in ("n_pde", "n_ic", "n_right", "n_data", "n_contact"):
            if int(getattr(self, name)) < 0:
                raise TrainingError(f"{name} must be non-negative")
        if self.loops < 0:
            raise TrainingError("loops must be non-negative")
        if self.learning_rate <= 0.0:
            raise TrainingError("learning_rate must be positive")
        if self.n_schedule <= 0:
            raise TrainingError("n_schedule must be positive")
        for name in (
            "pressure_data_loss", "pressure_boundary_loss", "density_data_loss",
        ):
            value = str(getattr(self, name))
            if value not in ("linear", "log"):
                raise TrainingError(f"{name} must be 'linear' or 'log', got {value!r}")
        if self.closure_pressure_correction is not None:
            table: list[tuple[float, float]] = []
            for entry in self.closure_pressure_correction:
                try:
                    x_value, factor = entry
                except (TypeError, ValueError) as exc:
                    raise TrainingError(
                        "closure_pressure_correction entries must be (x, factor) pairs"
                    ) from exc
                x_value = float(x_value)
                factor = float(factor)
                if not (math.isfinite(x_value) and math.isfinite(factor)):
                    raise TrainingError(
                        "closure_pressure_correction values must be finite"
                    )
                if factor <= 0.0:
                    raise TrainingError(
                        "closure_pressure_correction factors must be positive"
                    )
                table.append((x_value, factor))
            if len(table) < 2:
                raise TrainingError(
                    "closure_pressure_correction needs at least two knots"
                )
            if any(b[0] <= a[0] for a, b in zip(table, table[1:])):
                raise TrainingError(
                    "closure_pressure_correction x knots must be strictly increasing"
                )
            object.__setattr__(
                self, "closure_pressure_correction", tuple(table)
            )
        correction_scale = float(self.closure_correction_shock_progress_max)
        if not math.isfinite(correction_scale) or correction_scale <= 1.0:
            raise TrainingError(
                "closure_correction_shock_progress_max must be finite and > 1"
            )
        if not math.isfinite(float(self.shock_consistency_weight)) or float(
            self.shock_consistency_weight
        ) < 0.0:
            raise TrainingError(
                "shock_consistency_weight must be finite and non-negative"
            )
        if int(self.shock_consistency_start_loop) < 0:
            raise TrainingError("shock_consistency_start_loop must be non-negative")
        if not math.isfinite(float(self.validation_holdout_fraction)) or not (
            0.0 <= float(self.validation_holdout_fraction) < 1.0
        ):
            raise TrainingError("validation_holdout_fraction must lie in [0, 1)")
        for name in ("validation_data_points", "validation_contact_points"):
            if int(getattr(self, name)) < 0:
                raise TrainingError(f"{name} must be non-negative")
        if not math.isfinite(float(self.contact_data_weight)) or float(
            self.contact_data_weight
        ) < 0.0:
            raise TrainingError("contact_data_weight must be finite and non-negative")
        if self.contact_normalization not in (
            "separation_radius", "interval_width", "charge_radius"
        ):
            raise TrainingError(
                "contact_normalization must be 'separation_radius', "
                "'interval_width' or 'charge_radius'"
            )
        if self.contact_loss_shape not in ("quadratic", "smooth_l1"):
            raise TrainingError(
                "contact_loss_shape must be 'quadratic' or 'smooth_l1'"
            )
        if not math.isfinite(float(self.contact_loss_beta)) or float(
            self.contact_loss_beta
        ) <= 0.0:
            raise TrainingError("contact_loss_beta must be finite and positive")
        if not math.isfinite(float(self.contact_smooth_l1_delta)) or float(
            self.contact_smooth_l1_delta
        ) <= 0.0:
            raise TrainingError(
                "contact_smooth_l1_delta must be finite and positive"
            )
        if self.contact_target not in ("interval", "point"):
            raise TrainingError(
                "contact_target must be 'interval' or 'point'"
            )
        if self.contact_point_scale not in ("separation_radius", "cell_width"):
            raise TrainingError(
                "contact_point_scale must be 'separation_radius' or 'cell_width'"
            )
        if int(self.contact_inner_steps) < 1:
            raise TrainingError("contact_inner_steps must be a positive integer")
        if self.contact_learning_rate is not None:
            rate = float(self.contact_learning_rate)
            if not math.isfinite(rate) or rate <= 0.0:
                raise TrainingError(
                    "contact_learning_rate must be a finite positive number "
                    "when it is set"
                )
        if self.contact_warm_start not in ("none", "interval_lower"):
            raise TrainingError(
                "contact_warm_start must be 'none' or 'interval_lower'"
            )
        if self.training_mode not in ("alternating", "joint"):
            raise TrainingError(
                "training_mode must be 'alternating' or 'joint'"
            )
        if self.pressure_data_loss not in ("linear", "log"):
            raise TrainingError(
                "pressure_data_loss must be 'linear' or 'log'"
            )
        if self.physics_terms not in ("full", "data_only"):
            raise TrainingError(
                "physics_terms must be 'full' or 'data_only'"
            )
        if self.physics_terms == "data_only" and self.training_mode != "joint":
            raise TrainingError(
                "physics_terms='data_only' is implemented only for "
                "training_mode='joint'"
            )
        if self.contact_target == "point" and self.training_mode != "alternating":
            raise TrainingError(
                "contact_target='point' is implemented only for "
                "training_mode='alternating'; the joint contact term uses the "
                "interval labels"
            )


def describe_matches(saved: Mapping[str, Any] | None, current: Mapping[str, Any]) -> bool:
    """Compare checkpoint model metadata against the current network.

    Checkpoints written before the optional time-input scaling have no
    ``time_reference_s`` key inside an otherwise present description; for them
    the reference was the physical second, so an absent key means 1.0.  A
    checkpoint that carries the key is compared exactly, so a 0.01 checkpoint
    cannot resume a 1.0 network (or vice versa).

    Checkpoints written before the similarity mode also lack its metadata.
    They are interpreted only as legacy: an absent mode means ``legacy``, an
    absent origin rule means ``zero``, and an absent scale rule means
    ``time_reference_s``.  The divisor default is 64.0, matching the current
    minimum experiment.  A mode or divisor mismatch is rejected, not silently
    reinterpreted.

    A completely missing description block is not treated as legacy metadata:
    it means the checkpoint cannot be verified at all, so it is rejected.

    Only behavior-relevant keys participate.  Purely descriptive entries that a
    later version added to ``describe()`` (for example ``r0_geometry_role``)
    must not make an older checkpoint unreadable: the saved dict simply does
    not contain them.
    """
    if saved is None:
        return False
    defaults = {
        "time_reference_s": 1.0,
        "time_input": "legacy",
        "time_origin_rule": "zero",
        "time_scale_rule": "time_reference_s",
        "similarity_input_divisor": 64.0,
        "r0_input_gate": "none",
        "r0_gate_rule": "none",
        "r0_input_mode": "raw",
        "include_r0_feature": True,
        "scale_basis": "linear",
        "include_r0": True,
        "time_features": "linear",
        "chebyshev_degree": 0,
        "shock_progress_max": 30.0,
    }
    comparison_keys = frozenset(defaults) | {
        "name", "inputs", "outputs", "geometry", "contact_output",
        "width", "depth", "parameters",
    }

    def normalize(payload: Mapping[str, Any]) -> dict[str, Any]:
        return {
            key: payload[key] if key in payload else defaults.get(key, "<absent>")
            for key in comparison_keys
        }

    return normalize(saved) == normalize(current)


def seed_everything(seed: int) -> None:
    """Seed every RNG used by network initialisation and sampling.

    This must run **before** ContactNet/AirNet are constructed.  Seeding only
    inside the trainer is too late: the initial weights are already drawn from
    torch's default generator, so two processes with the same configured seed
    can start from different parameters and make tuning comparisons noisy.
    """
    torch.manual_seed(int(seed))
    np.random.seed(int(seed) % 2**32)
    random.seed(int(seed))


@dataclass
class ValidationSample:
    case_id: str
    batch: CaseBatch


@dataclass
class TrainingHistory:
    loops: list[dict[str, Any]] = field(default_factory=list)
    best_score: float = float("inf")
    best_loop: int | None = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "loops": self.loops,
            "best_score": None if not math.isfinite(self.best_score) else self.best_score,
            "best_loop": self.best_loop,
        }


class AlternatingTrainer:
    def __init__(
        self,
        *,
        cases: Sequence[CaseData],
        contact_net: ContactNet,
        air_net: AirNet,
        config: TrainConfig,
        output_dir: Path | str,
        external_validation_cases: Sequence[CaseData] = (),
    ) -> None:
        if not cases:
            raise TrainingError("at least one training case is required")
        for case in cases:
            # Generic leakage guard driven by the explicit role.  There is no
            # fixed-radius rule: whichever case is configured as test is
            # excluded, and a training case cannot share frames with a
            # validation subset of the same case.
            if case.role == "test":
                raise TrainingError(
                    f"case {case.case_id!r} is role=test; it must never enter training"
                )
            if case.role == "validation":
                raise TrainingError(
                    f"case {case.case_id!r} is role=validation; only train cases "
                    "belong in the training list"
                )
        ids = [case.case_id for case in cases]
        if len(set(ids)) != len(ids):
            raise TrainingError(f"duplicate case_id in training cases: {ids}")
        external = list(external_validation_cases)
        for case in external:
            if case.role != "validation":
                raise TrainingError(
                    f"case {case.case_id!r} is role={case.role!r}; an external "
                    "validation case must be configured with role: validation"
                )
        external_ids = [case.case_id for case in external]
        if len(set(external_ids)) != len(external_ids):
            raise TrainingError(
                f"duplicate case_id in external validation cases: {external_ids}"
            )
        overlap = set(external_ids) & set(ids)
        if overlap:
            raise TrainingError(
                "a case cannot be both training and external validation: "
                f"{sorted(overlap)}"
            )
        train_cases: list[CaseData] = []
        validation_cases: list[CaseData] = []
        fraction = float(config.validation_holdout_fraction)
        if fraction == 0.0:
            train_cases = list(cases)
        else:
            for case in cases:
                frames = np.asarray([
                    index for index in case.contact.indices()
                    if case.t0 <= float(case.contact.times[index]) <= case.t_end
                    and case.shock.has_slope(float(case.contact.times[index]))
                ], dtype=np.int64)
                if frames.size < 2:
                    raise TrainingError(
                        f"case {case.case_id!r} has {frames.size} usable contact "
                        "frame(s); an independent validation split needs at least "
                        "two. Set validation.holdout_fraction: 0 explicitly to "
                        "train without validation."
                    )
                n_validation = max(1, int(round(fraction * frames.size)))
                n_validation = min(n_validation, frames.size - 1)
                validation_frames = frames[-n_validation:]
                training_frames = frames[:-n_validation]
                if training_frames.size == 0:
                    raise TrainingError(
                        f"case {case.case_id!r}: the frame split left no training frames"
                    )
                train_cases.append(case.subset_frames(training_frames, role="train"))
                validation_cases.append(
                    case.subset_frames(validation_frames, role="validation")
                )
        if not train_cases:
            raise TrainingError("the frame split left no training frames")
        # External validation cases (for example a disjoint radius band) are
        # used only for scoring and best-model selection.  They are never
        # sampled for training and never share an id with a training case.
        validation_cases.extend(external)
        self.cases = train_cases
        self.validation_cases = validation_cases
        self.contact_net = contact_net
        self.air_net = air_net
        self.config = config
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        contact_learning_rate = (
            float(config.learning_rate)
            if config.contact_learning_rate is None
            else float(config.contact_learning_rate)
        )
        self.opt_contact = torch.optim.Adam(
            self.contact_net.parameters(), lr=contact_learning_rate
        )
        self.opt_air = torch.optim.Adam(
            self.air_net.parameters(), lr=float(config.learning_rate)
        )
        self.generator = torch.Generator().manual_seed(int(config.seed))
        seed_everything(config.seed)
        self.loop = 0
        self.stage_state = "alternating"
        self.history = TrainingHistory()
        self.warm_start_report: dict[str, Any] | None = None
        self._validation = self._build_validation()
        like = torch.zeros(1, 1, dtype=torch.float64)
        scored_cases = list(self.cases) + list(self.validation_cases)
        self._closures = {
            case.case_id: closure_from_precursor(case.precursor, like=like)
            for case in scored_cases
        }
        self._scales = {
            case.case_id: scales_from_precursor(case.precursor, like=like)
            for case in scored_cases
        }
        if config.closure_pressure_correction is not None:
            non_miller = [
                case_id for case_id, closure in self._closures.items()
                if not isinstance(closure, MillerClosure)
            ]
            if non_miller:
                raise TrainingError(
                    "closure_pressure_correction is only defined for the Miller "
                    f"closure; these cases are not Miller: {sorted(non_miller)}"
                )
        self._closure_correction_x: torch.Tensor | None = None
        self._closure_correction_f: torch.Tensor | None = None
        if config.closure_pressure_correction is not None:
            knots = torch.tensor(
                config.closure_pressure_correction, dtype=torch.float64
            )
            self._closure_correction_x = knots[:, 0].contiguous()
            self._closure_correction_f = knots[:, 1].contiguous()

    # -- batches ---------------------------------------------------------
    def _batches(
        self,
        generator=None,
        *,
        pde_time_range: tuple[float, float] | None = None,
        contact_time_range: tuple[float, float] | None = None,
    ) -> list[tuple[CaseData, CaseBatch]]:
        """Official per-case budget split and sampling order.

        The optional time ranges exist only for the read-only stratified
        diagnostic; training calls this method without them, so its sampling
        distribution and RNG sequence are unchanged.
        """
        cfg = self.config
        n = len(self.cases)
        counts = {
            "pde": split_counts(cfg.n_pde, n),
            "ic": split_counts(cfg.n_ic, n),
            "right": split_counts(cfg.n_right, n),
            "data": split_counts(cfg.n_data, n),
            "contact": split_counts(cfg.n_contact, n),
        }
        result = []
        for index, case in enumerate(self.cases):
            result.append((
                case,
                sample_case_batch(
                    case,
                    n_pde=counts["pde"][index], n_ic=counts["ic"][index],
                    n_right=counts["right"][index], n_data=counts["data"][index],
                    n_contact=counts["contact"][index],
                    generator=self.generator if generator is None else generator,
                    pde_time_range=pde_time_range,
                    contact_time_range=contact_time_range,
                ),
            ))
        return result

    def _build_validation(self) -> list[ValidationSample]:
        generator = torch.Generator().manual_seed(int(self.config.seed) + 20261110)
        samples: list[ValidationSample] = []
        for case in self.validation_cases:
            batch = sample_case_batch(
                case, n_pde=0, n_ic=0, n_right=0,
                n_data=int(self.config.validation_data_points),
                n_contact=int(self.config.validation_contact_points),
                generator=generator,
            )
            samples.append(ValidationSample(case_id=case.case_id, batch=batch))
        return samples

    def _contact_inputs(self, case: CaseData, t: torch.Tensor):
        t_flat = t.reshape(-1)
        r0 = _full(case.charge_radius_m, t_flat).reshape(-1, 1)
        rs, ds = case.shock_tensors(t_flat)
        return r0, rs.reshape(-1, 1), ds.reshape(-1, 1)

    def _shock_consistency_weight(self) -> float:
        """Weight of the inverse-RH boundary term at the current loop."""
        if self.loop < int(self.config.shock_consistency_start_loop):
            return 0.0
        return float(self.config.shock_consistency_weight)

    def warm_start_contact_poly(self) -> dict[str, Any]:
        """Fit ContactNet's polynomial skip once, before the first loop.

        The target is the interval **lower** bound (a label; the midpoint is
        never formed).  This is only an initialisation: every training step
        still minimises the interval hinge, and the warm start consumes no
        random numbers.  It is intended for the gauge-free
        ``separation_ratio`` + ``shock_progress`` form, where the polynomial
        is the natural precision carrier.
        """
        if self.config.contact_warm_start == "none":
            return {}
        if self.loop != 0:
            return {}
        net = self.contact_net
        if (
            getattr(net, "contact_output", None) != "separation_ratio"
            or getattr(net, "time_features", None) != "shock_progress"
            or getattr(net, "poly", None) is None
        ):
            raise TrainingError(
                "contact_warm_start='interval_lower' requires "
                "contact_output='separation_ratio', "
                "time_features='shock_progress' and a polynomial skip"
            )
        pieces: list[tuple[torch.Tensor, torch.Tensor, np.ndarray, np.ndarray, float, float]] = []
        for case in self.cases:
            indices = case.contact.indices()
            if indices.size == 0:
                continue
            times = np.asarray(case.contact.times[indices], dtype=np.float64)
            keep = (times >= float(case.t0)) & (times <= float(case.t_end))
            keep &= np.asarray(
                [case.shock.has_slope(float(value)) for value in times], dtype=bool
            )
            indices = indices[keep]
            times = times[keep]
            if times.size == 0:
                continue
            radii = np.asarray(case.shock.position(times), dtype=np.float64)
            r0 = float(case.charge_radius_m)
            progress = np.log(radii / r0) / math.log(float(net.shock_progress_max))
            x = 2.0 * torch.as_tensor(progress, dtype=torch.float64).reshape(-1, 1) - 1.0
            features = net._chebyshev_terms(x)
            r_sep = float(case.precursor["R_sep"])
            if getattr(net, "include_r0_feature", False):
                # Keep the warm-start design identical to the model's feature
                # order.  'linear' appends one R0 column; 'tensor' appends the
                # tensor product R0 * T_k(x), which lets the scale difference
                # vary with x.  With several training radii the scale columns
                # are identifiable; with one radius they are collinear with
                # the bias and the ridge fit leaves them at zero.
                r0_feature = (
                    r0 / r_sep
                    if getattr(net, "r0_input_mode", "raw") == "separation_radius"
                    else r0
                )
                if getattr(net, "scale_basis", "linear") == "tensor":
                    features = torch.cat(
                        [features, features * float(r0_feature)], dim=1
                    )
                else:
                    features = torch.cat(
                        [
                            features,
                            torch.full(
                                (features.shape[0], 1), float(r0_feature),
                                dtype=features.dtype, device=features.device,
                            ),
                        ],
                        dim=1,
                    )
            low = np.asarray(case.contact.low[indices], dtype=np.float64)
            up = np.asarray(case.contact.up[indices], dtype=np.float64)
            widths = up - low
            positive = widths[widths > 0.0]
            cell = float(np.median(positive)) if positive.size else r0 / 500.0
            target = torch.as_tensor(
                np.log(low / r_sep), dtype=torch.float64
            ).reshape(-1)
            pieces.append((features, target, low, up, cell, r_sep))
        if not pieces:
            raise TrainingError(
                "contact_warm_start has no usable contact labels in [t0, t_end]"
            )
        design = torch.cat(
            [
                torch.cat([features, torch.ones(features.shape[0], 1, dtype=features.dtype)], dim=1)
                for features, _target, _low, _up, _cell, _rsep in pieces
            ],
            dim=0,
        )
        target = torch.cat([target for _f, target, _l, _u, _c, _r in pieces], dim=0)
        ridge = 1.0e-8
        gram = design.T @ design + ridge * torch.eye(
            design.shape[1], dtype=design.dtype
        )
        coefficients = torch.linalg.solve(gram, design.T @ target)
        with torch.no_grad():
            net.poly.weight.copy_(coefficients[:-1].reshape(1, -1))
            net.poly.bias.copy_(coefficients[-1].reshape(1))
            # Keep the warm start exactly polynomial; the MLP output head is
            # zeroed so it starts from a smooth base and can learn a residual.
            linears = [m for m in net.net if isinstance(m, torch.nn.Linear)]
            if linears:
                linears[-1].weight.zero_()
                linears[-1].bias.zero_()
        raw = design @ coefficients
        offset = 0
        violations: list[np.ndarray] = []
        for _features, _target, low, up, cell, r_sep in pieces:
            count = low.size
            radius = r_sep * np.exp(raw[offset: offset + count].detach().numpy())
            violation = np.maximum(low - radius, 0.0) + np.maximum(radius - up, 0.0)
            violations.append(violation / cell)
            offset += count
        values = np.concatenate(violations)
        report = {
            "method": "interval_lower",
            "n_labels": int(values.size),
            "mean_violation_cells": float(np.mean(values)),
            "rmse_violation_cells": float(np.sqrt(np.mean(values ** 2))),
            "max_violation_cells": float(np.max(values)),
        }
        print(
            "ContactNet warm start (interval lower bound): "
            f"{values.size} labels, mean {report['mean_violation_cells']:.3f} cell, "
            f"RMSE {report['rmse_violation_cells']:.3f} cell"
        )
        self.warm_start_report = report
        return report

    def _miller_pressure(
        self, case: CaseData, times: torch.Tensor, *, create_graph: bool
    ) -> torch.Tensor | None:
        """p_c(t) from the Miller afterburn closure along the predicted R_c.

        The state (E, lambda) is integrated on a fixed 256-point grid in
        [t0, t_end] and linearly interpolated to the requested times.  The
        grid is rebuilt every call, so the pressure follows the current
        ContactNet; ``create_graph=False`` detaches it for the AirNet stage.
        """
        closure = self._closures[case.case_id]
        if not isinstance(closure, MillerClosure) or times.numel() == 0:
            return None
        t_flat = times.reshape(-1)
        n_grid = 256
        t_grid = torch.linspace(
            float(case.t0), float(case.t_end), n_grid,
            dtype=t_flat.dtype, device=t_flat.device,
        )
        r0g, rsg, dsg = self._contact_inputs(case, t_grid)
        c_grid = self.contact_net(
            t_grid.reshape(-1, 1), r0g, rsg, dsg, closure,
            time_input=case.time_input, create_graph=create_graph,
        )
        V = c_grid.relative_volume.reshape(-1)
        dVdt = 3.0 * V * c_grid.speed.reshape(-1) / torch.clamp(
            c_grid.radius.reshape(-1), min=1.0e-30
        )
        if not create_graph:
            V = V.detach()
            dVdt = dVdt.detach()
        p_grid = closure.pressure_profile(t_grid, V, dVdt)
        if self._closure_correction_x is not None:
            # The uniform-release Miller pressure is not the contact pressure;
            # its ratio to the measured contact pressure is a function of the
            # shock progress, not of the charge radius (verified on R50/R100:
            # the R50/R100 ratio agrees to 1-3% for x<0.8).  The table is
            # calibrated on the R50 training case only and applied unchanged to
            # every case.  It is a closure calibration, not a label-fit.
            x_grid = torch.log(
                torch.clamp(rsg.reshape(-1), min=1.0e-30)
                / torch.clamp(r0g.reshape(-1), min=1.0e-30)
            ) / math.log(float(self.config.closure_correction_shock_progress_max))
            xs = self._closure_correction_x.to(x_grid)
            fs = self._closure_correction_f.to(x_grid)
            x_clamped = torch.clamp(x_grid, float(xs[0]), float(xs[-1]))
            index = torch.searchsorted(xs, x_clamped.detach(), right=True)
            index = torch.clamp(index, 1, int(xs.numel()) - 1)
            left = xs[index - 1]
            right = xs[index]
            weight = (x_clamped - left) / (right - left)
            factor = fs[index - 1] + weight * (fs[index] - fs[index - 1])
            p_grid = p_grid * factor
        t_clamped = torch.clamp(t_flat, min=t_grid[0], max=t_grid[-1])
        index = torch.searchsorted(t_grid, t_clamped, right=True)
        index = torch.clamp(index, 1, n_grid - 1)
        left = t_grid[index - 1]
        right = t_grid[index]
        weight = (t_clamped - left) / (right - left)
        return p_grid[index - 1] + weight * (p_grid[index] - p_grid[index - 1])

    # -- gradient isolation ---------------------------------------------
    def _parameter_snapshot(self, net: torch.nn.Module) -> list[torch.Tensor]:
        return [parameter.detach().clone() for parameter in net.parameters()]

    def _restore_if_changed(self, net: torch.nn.Module, snapshot: list[torch.Tensor], name: str) -> None:
        for parameter, before in zip(net.parameters(), snapshot):
            if not torch.equal(parameter.detach(), before):
                raise TrainingError(
                    f"gradient isolation failed: {name} parameters changed in the wrong stage"
                )

    def _check_target_gradients(
        self, target: torch.nn.Module, other: torch.nn.Module, *, stage: str
    ) -> None:
        target_grads = [p.grad for p in target.parameters()]
        other_grads = [p.grad for p in other.parameters()]
        generated = [g for g in target_grads if g is not None]
        if not generated:
            raise TrainingError(f"{stage}: target network has no gradient at all")
        non_finite = [name for (name, _), g in zip(target.named_parameters(), target_grads)
                      if g is not None and not bool(torch.isfinite(g).all())]
        if non_finite:
            raise TrainingError(
                f"{stage}: non-finite gradients in the target network at {non_finite[:5]}"
            )
        if not any(bool(g.abs().sum() > 0) for g in generated):
            raise TrainingError(f"{stage}: target network has no usable gradient")
        leaked = [name for (name, _), g in zip(other.named_parameters(), other_grads)
                  if g is not None]
        if leaked:
            raise TrainingError(
                f"{stage}: gradients leaked into the non-target network at {leaked[:3]}"
            )

    def _clip(self) -> None:
        if self.config.gradient_clip > 0.0:
            torch.nn.utils.clip_grad_norm_(
                self.contact_net.parameters(), float(self.config.gradient_clip)
            )
            torch.nn.utils.clip_grad_norm_(
                self.air_net.parameters(), float(self.config.gradient_clip)
            )

    # -- one alternating loop -------------------------------------------
    def _air_update(self, batches) -> tuple[TermResult, float, float]:
        """AirNet stage, exactly as used by :meth:`step`."""
        lambda_pde, lambda_data = schedule_weights(
            self.loop, self.config.n_schedule
        )
        self.opt_contact.zero_grad(set_to_none=True)
        self.opt_air.zero_grad(set_to_none=True)
        contact_before = self._parameter_snapshot(self.contact_net)
        air_results: list[TermResult] = []
        for case, batch in batches:
            closure = self._closures[case.case_id]
            scales = self._scales[case.case_id]
            r0, rs, ds = self._contact_inputs(case, batch.t_pde)
            c_fields = self.contact_net(
                batch.t_pde.reshape(-1, 1), r0, rs, ds, closure,
                time_input=case.time_input, create_graph=False,
            )
            c_fields = _detach_contact(c_fields)
            p_c = self._miller_pressure(case, batch.t_pde, create_graph=False)
            if p_c is not None:
                c_fields = replace(c_fields, pressure=p_c.reshape(-1, 1))
            geometry = build_geometry(
                c_fields.radius, c_fields.speed, rs, ds, batch.zeta_pde.reshape(-1, 1)
            )
            fields, derivatives = air_fields_with_derivatives(
                self.air_net, batch.zeta_pde, batch.t_pde, r0, scales,
                create_graph=True, time_input=case.time_input,
            )
            pde = pde_loss(
                fields=fields, derivatives=derivatives, geometry=geometry, case=case
            )
            ic = air_ic_loss(self.air_net, batch, case, scales)
            if batch.t_pde.numel():
                air0 = self.air_net(
                    torch.zeros_like(batch.t_pde).reshape(-1, 1),
                    batch.t_pde.reshape(-1, 1), r0.reshape(-1, 1), scales,
                    time_input=case.time_input,
                )
                interface = interface_loss(
                    air_at_contact=air0, contact=c_fields, case=case,
                    pressure_loss=self.config.pressure_boundary_loss,
                )
            else:
                interface = TermResult(total=torch.zeros((), dtype=torch.float64))
            right = right_loss(
                net=self.air_net, batch=batch, case=case, scales=scales,
                pressure_loss=self.config.pressure_boundary_loss,
                consistency_weight=self._shock_consistency_weight(),
            )
            if batch.t_data.numel():
                r0d, rsd, dsd = self._contact_inputs(case, batch.t_data)
                c_data = self.contact_net(
                    batch.t_data.reshape(-1, 1), r0d, rsd, dsd, closure,
                    time_input=case.time_input, create_graph=False,
                )
                c_data = _detach_contact(c_data)
            else:
                c_data = None
            data = (
                air_data_loss(
                    self.air_net, batch, case, scales, c_data,
                    pressure_loss=self.config.pressure_data_loss,
                    density_loss=self.config.density_data_loss,
                )
                if c_data is not None else
                TermResult(total=torch.zeros((), dtype=torch.float64))
            )
            air_results.append(combine_air(
                pde=pde, ic=ic, interface=interface, right=right, data=data,
                lambda_pde=lambda_pde, lambda_data=lambda_data,
            ))
        air_total = _summarise(air_results, batches[0][1].t_ic)
        if not bool(torch.isfinite(air_total.total)):
            raise TrainingError("AirNet loss is not finite")
        air_total.total.backward()
        self._check_target_gradients(self.air_net, self.contact_net, stage="air")
        self._clip()
        self.opt_air.step()
        self._restore_if_changed(self.contact_net, contact_before, "ContactNet")
        return air_total, lambda_pde, lambda_data

    def contact_stage_terms(
        self, case: CaseData, batch: CaseBatch,
    ) -> dict[str, TermResult]:
        """The four ContactNet-stage terms for one case batch.

        This is the single implementation shared by training and the read-only
        diagnostics.  The PDE term uses a functional AirNet with frozen
        parameters; all input derivatives and the contact geometry stay live.
        """
        closure = self._closures[case.case_id]
        scales = self._scales[case.case_id]
        r0, rs, ds = self._contact_inputs(case, batch.t_pde)
        c_fields = self.contact_net(
            batch.t_pde.reshape(-1, 1), r0, rs, ds, closure,
            time_input=case.time_input, create_graph=True,
        )
        p_c = self._miller_pressure(case, batch.t_pde, create_graph=True)
        if p_c is not None:
            c_fields = replace(c_fields, pressure=p_c.reshape(-1, 1))
        geometry = build_geometry(
            c_fields.radius, c_fields.speed, rs, ds, batch.zeta_pde.reshape(-1, 1)
        )
        # Frozen AirNet parameters, live zeta/t derivatives and live geometry.
        a_fields, a_derivs = air_fields_with_derivatives(
            self.air_net, batch.zeta_pde, batch.t_pde, r0, scales,
            create_graph=True, functional=True, time_input=case.time_input,
        )
        pde = pde_loss(
            fields=a_fields, derivatives=a_derivs, geometry=geometry, case=case
        )
        t0 = torch.full_like(batch.t_pde, float(case.t0))
        r00, rs0, ds0 = self._contact_inputs(case, t0)
        c0 = self.contact_net(
            t0.reshape(-1, 1), r00, rs0, ds0, closure,
            time_input=case.time_input, create_graph=True,
        )
        ic = contact_ic_loss(c0, case)
        if batch.t_pde.numel():
            air0 = self.air_net.forward_functional(
                torch.zeros_like(batch.t_pde).reshape(-1, 1),
                batch.t_pde.reshape(-1, 1), r0.reshape(-1, 1), scales,
                detach_parameters=True, time_input=case.time_input,
            )
            interface = interface_loss(
                air_at_contact=air0, contact=c_fields, case=case,
                pressure_loss=self.config.pressure_boundary_loss,
            )
        else:
            interface = TermResult(total=torch.zeros((), dtype=torch.float64))
        if batch.t_contact.numel():
            # L_c's data term is the contact-interval supervision, evaluated
            # at the label times.  Air observations belong to L_a only.
            r0c, rsc, dsc = self._contact_inputs(case, batch.t_contact)
            c_contact = self.contact_net(
                batch.t_contact.reshape(-1, 1), r0c, rsc, dsc, closure,
                time_input=case.time_input, create_graph=True,
            )
            if self.config.contact_target == "point":
                data = contact_point_loss(
                    c_contact, batch, case,
                    scale=self.config.contact_point_scale,
                )
            else:
                data = contact_data_loss(
                    c_contact, batch, case,
                    normalization=self.config.contact_normalization,
                    loss_shape=self.config.contact_loss_shape,
                    beta=self.config.contact_loss_beta,
                    delta=self.config.contact_smooth_l1_delta,
                )
        else:
            data = TermResult(
                total=torch.zeros((), dtype=torch.float64),
                counts={"contact_data": 0},
            )
        return {
            "pde": pde, "contact_ic": ic,
            "interface": interface, "contact_data": data,
        }

    def contact_update(
        self, batches, *, lambda_pde: float, lambda_data: float,
        objective: str = "full", return_terms: bool = False,
    ) -> TermResult | tuple[TermResult, list[dict]]:
        """ContactNet stage, exactly as used by :meth:`step`.

        ``objective="contact_data_only"`` is an explicit diagnostic ablation:
        the backward target is only
        ``lambda_data * contact_data_weight * L_contact_data``.  The PDE, IC
        and interface terms are still evaluated and returned for logging, but
        they are not part of the backward graph.  The default ``"full"`` path
        is unchanged.
        """
        if objective not in ("full", "contact_data_only"):
            raise TrainingError(f"unknown ContactNet objective {objective!r}")
        self.opt_contact.zero_grad(set_to_none=True)
        self.opt_air.zero_grad(set_to_none=True)
        air_before = self._parameter_snapshot(self.air_net)
        contact_results: list[TermResult] = []
        terms_by_case: list[dict[str, Any]] = []
        for case, batch in batches:
            terms = self.contact_stage_terms(case, batch)
            terms_by_case.append({"case_id": case.case_id, "terms": terms})
            if objective == "contact_data_only":
                zero = TermResult(total=torch.zeros((), dtype=torch.float64))
                contact_results.append(combine_contact(
                    pde=zero, ic=zero, interface=zero,
                    data=terms["contact_data"],
                    lambda_pde=lambda_pde, lambda_data=lambda_data,
                    contact_data_weight=self.config.contact_data_weight,
                ))
            else:
                contact_results.append(combine_contact(
                    pde=terms["pde"], ic=terms["contact_ic"],
                    interface=terms["interface"], data=terms["contact_data"],
                    lambda_pde=lambda_pde, lambda_data=lambda_data,
                    contact_data_weight=self.config.contact_data_weight,
                ))
        contact_total = _summarise(contact_results, batches[0][1].t_ic)
        if not bool(torch.isfinite(contact_total.total)):
            raise TrainingError("ContactNet loss is not finite")
        contact_total.total.backward()
        self._check_target_gradients(self.contact_net, self.air_net, stage="contact")
        self._clip()
        self.opt_contact.step()
        self._restore_if_changed(self.air_net, air_before, "AirNet")
        if return_terms:
            return contact_total, terms_by_case
        return contact_total

    def effective_learning_rates(self) -> dict[str, float]:
        """Return the optimizers' actual learning rates, not config values."""
        return {
            "contact": float(self.opt_contact.param_groups[0]["lr"]),
            "air": float(self.opt_air.param_groups[0]["lr"]),
        }

    def set_contact_learning_rate(self, rate: float) -> None:
        """Override only ContactNet's Adam learning rate.

        Intended to be called after :meth:`load`, because loading restores the
        optimizer state (including its old learning rate).  Network parameters,
        Adam moments/step, AirNet learning rate and RNG state are untouched.
        """
        value = float(rate)
        if not math.isfinite(value) or value <= 0.0:
            raise TrainingError(
                f"contact learning rate must be a finite positive number, got {rate!r}"
            )
        for group in self.opt_contact.param_groups:
            group["lr"] = value

    def _joint_terms(
        self, case: CaseData, batch: CaseBatch, *, lambda_pde: float,
        lambda_data: float,
    ) -> tuple[TermResult, TermResult]:
        """Flow and interface terms for one joint backward.

        The flow term uses a detached ContactNet geometry: the interface
        network is supervised by the contact-interval data only, while the
        flow network sees the current interface position and speed as fixed
        boundary data.  Both terms share one graph and one backward pass.
        """
        closure = self._closures[case.case_id]
        scales = self._scales[case.case_id]
        zero = TermResult(total=torch.zeros((), dtype=torch.float64))

        if batch.t_data.numel():
            r0d, rsd, dsd = self._contact_inputs(case, batch.t_data)
            c_data = self.contact_net(
                batch.t_data.reshape(-1, 1), r0d, rsd, dsd, closure,
                time_input=case.time_input, create_graph=False,
            )
            data = air_data_loss(
                self.air_net, batch, case, scales, _detach_contact(c_data),
                pressure_loss=self.config.pressure_data_loss,
                density_loss=self.config.density_data_loss,
            )
        else:
            data = zero

        if self.config.physics_terms == "data_only":
            # Controlled ablation: the same AirNet/ContactNet, the same data
            # coordinates and the same contact supervision, but no PDE,
            # interface or shock-RH term.  The data weight is fixed at 1.0
            # because there is no PDE-data schedule to balance.
            flow = combine_air(
                pde=zero, ic=zero, interface=zero, right=zero, data=data,
                lambda_pde=0.0, lambda_data=1.0,
            )
        else:
            r0, rs, ds = self._contact_inputs(case, batch.t_pde)
            c_fields = self.contact_net(
                batch.t_pde.reshape(-1, 1), r0, rs, ds, closure,
                time_input=case.time_input, create_graph=False,
            )
            c_fields = _detach_contact(c_fields)
            p_c = self._miller_pressure(case, batch.t_pde, create_graph=False)
            if p_c is not None:
                c_fields = replace(c_fields, pressure=p_c.reshape(-1, 1))
            geometry = build_geometry(
                c_fields.radius, c_fields.speed, rs, ds, batch.zeta_pde.reshape(-1, 1)
            )
            fields, derivatives = air_fields_with_derivatives(
                self.air_net, batch.zeta_pde, batch.t_pde, r0, scales,
                create_graph=True, time_input=case.time_input,
            )
            pde = pde_loss(
                fields=fields, derivatives=derivatives, geometry=geometry, case=case
            )
            if batch.t_pde.numel():
                air0 = self.air_net(
                    torch.zeros_like(batch.t_pde).reshape(-1, 1),
                    batch.t_pde.reshape(-1, 1), r0.reshape(-1, 1), scales,
                    time_input=case.time_input,
                )
                interface = interface_loss(
                    air_at_contact=air0, contact=c_fields, case=case,
                    pressure_loss=self.config.pressure_boundary_loss,
                )
            else:
                interface = zero
            right = right_loss(
                net=self.air_net, batch=batch, case=case, scales=scales,
                pressure_loss=self.config.pressure_boundary_loss,
                consistency_weight=self._shock_consistency_weight(),
            )
            flow = combine_air(
                pde=pde, ic=zero, interface=interface, right=right, data=data,
                lambda_pde=lambda_pde, lambda_data=lambda_data,
            )

        contact = self._contact_term(case, batch)
        return flow, contact

    def _contact_term(self, case: CaseData, batch: CaseBatch) -> TermResult:
        """ContactNet's interval-supervision term for one case batch.

        This is the only term that carries a ContactNet gradient in joint
        mode.  It is factored out so the extra ContactNet inner steps can be
        evaluated without rebuilding the (much more expensive) flow graph.
        """
        if not batch.t_contact.numel():
            return TermResult(
                total=torch.zeros((), dtype=torch.float64),
                counts={"contact_data": 0},
            )
        closure = self._closures[case.case_id]
        r0c, rsc, dsc = self._contact_inputs(case, batch.t_contact)
        c_contact = self.contact_net(
            batch.t_contact.reshape(-1, 1), r0c, rsc, dsc, closure,
            time_input=case.time_input, create_graph=True,
        )
        contact_data = contact_data_loss(
            c_contact, batch, case,
            normalization=self.config.contact_normalization,
            loss_shape=self.config.contact_loss_shape,
            beta=self.config.contact_loss_beta,
            delta=self.config.contact_smooth_l1_delta,
        )
        return TermResult(
            total=float(self.config.contact_data_weight) * contact_data.total,
            counts=dict(contact_data.counts),
            parts=dict(contact_data.parts),
        )

    def _contact_only_total(self, batches) -> TermResult:
        """Mean ContactNet interval loss over the loop's case batches.

        Only ContactNet parameters are involved; the AirNet is never evaluated
        and no random number is consumed, so extra inner steps do not change
        the sampling distribution or the loop's RNG state.
        """
        results = [self._contact_term(case, batch) for case, batch in batches]
        return _summarise(results, batches[0][1].t_ic)

    def _contact_inner_updates(self, batches, first: TermResult) -> TermResult:
        """Run the extra ContactNet-only steps after the loop's first update.

        ``first`` is the contact term that was already backpropagated in the
        loop's shared backward.  With ``contact_inner_steps=1`` this is a
        no-op (the historical behaviour).  Each extra step keeps the AirNet
        frozen and verifies that no AirNet gradient or parameter movement
        occurred, exactly like the ordinary contact stage.
        """
        extra = int(self.config.contact_inner_steps) - 1
        if extra <= 0:
            return first
        current = first
        air_before = self._parameter_snapshot(self.air_net)
        for _ in range(extra):
            self.opt_contact.zero_grad(set_to_none=True)
            self.opt_air.zero_grad(set_to_none=True)
            current = self._contact_only_total(batches)
            if not bool(torch.isfinite(current.total)):
                raise TrainingError("ContactNet inner-step loss is not finite")
            current.total.backward()
            self._check_target_gradients(
                self.contact_net, self.air_net, stage="contact-inner"
            )
            self._clip()
            self.opt_contact.step()
            self._restore_if_changed(self.air_net, air_before, "AirNet")
        return current

    def joint_step(self) -> dict[str, Any]:
        """One simultaneous flow + interface update.

        A single total loss is differentiated once.  AirNet receives gradients
        from the flow term; ContactNet receives gradients from the contact
        interval term.  The two existing Adam optimizers are stepped together,
        preserving checkpoint compatibility with the alternating trainer.
        """
        batches = self._batches()
        lambda_pde, lambda_data = schedule_weights(
            self.loop, self.config.n_schedule
        )
        effective_pde, effective_data = (
            (0.0, 1.0) if self.config.physics_terms == "data_only"
            else (lambda_pde, lambda_data)
        )
        self.opt_contact.zero_grad(set_to_none=True)
        self.opt_air.zero_grad(set_to_none=True)
        flow_results: list[TermResult] = []
        contact_results: list[TermResult] = []
        for case, batch in batches:
            flow, contact = self._joint_terms(
                case, batch, lambda_pde=lambda_pde, lambda_data=lambda_data
            )
            flow_results.append(flow)
            contact_results.append(contact)
        flow_total = _summarise(flow_results, batches[0][1].t_ic)
        contact_total = _summarise(contact_results, batches[0][1].t_ic)
        total = flow_total.total + contact_total.total
        if not bool(torch.isfinite(total)):
            raise TrainingError("joint loss is not finite")
        total.backward()
        for net, name in ((self.air_net, "AirNet"), (self.contact_net, "ContactNet")):
            grads = [p.grad for p in net.parameters() if p.grad is not None]
            if not grads:
                raise TrainingError(f"joint: {name} has no gradient")
            if not all(bool(torch.isfinite(g).all()) for g in grads):
                raise TrainingError(f"joint: non-finite {name} gradient")
        self._clip()
        self.opt_air.step()
        self.opt_contact.step()
        # ContactNet receives exactly one gradient from the shared backward;
        # the extra inner steps are ContactNet-only refinements on the same
        # already-sampled contact labels (no new RNG, no AirNet evaluation).
        contact_total = self._contact_inner_updates(batches, contact_total)
        self.loop += 1
        self.stage_state = "joint"
        record = {
            "loop": self.loop,
            "training_mode": "joint",
            "contact_inner_steps": int(self.config.contact_inner_steps),
            "physics_terms": self.config.physics_terms,
            "phase_weighting": "uniform",
            "contact_normalization": self.config.contact_normalization,
            "contact_loss_shape": self.config.contact_loss_shape,
            "contact_loss_beta": float(self.config.contact_loss_beta),
            "contact_smooth_l1_delta": float(
                self.config.contact_smooth_l1_delta
            ),
            "contact_target": self.config.contact_target,
            "contact_point_scale": self.config.contact_point_scale,
            "lambda_pde": effective_pde,
            "lambda_data": effective_data,
            "contact_learning_rate": float(
                self.opt_contact.param_groups[0]["lr"]
            ),
            "air_learning_rate": float(self.opt_air.param_groups[0]["lr"]),
            "air_loss": float(flow_total.total.detach()),
            "contact_loss": float(contact_total.total.detach()),
            "air_parts": dict(flow_total.parts),
            "contact_parts": dict(contact_total.parts),
            "counts": {**{f"air.{k}": v for k, v in flow_total.counts.items()},
                       **{f"contact.{k}": v for k, v in contact_total.counts.items()}},
            "scales_by_case": {
                case.case_id: case.scale_dict() for case, _ in batches
            },
            "event_alignment_by_case": {
                case.case_id: dict(case.event_alignment) for case, _ in batches
            },
        }
        self.history.loops.append(record)
        return record

    def step(self) -> dict[str, Any]:
        if self.config.training_mode == "joint":
            return self.joint_step()
        batches = self._batches()
        air_total, lambda_pde, lambda_data = self._air_update(batches)
        contact_total = None
        for _ in range(int(self.config.contact_inner_steps)):
            contact_total = self.contact_update(
                batches, lambda_pde=lambda_pde, lambda_data=lambda_data
            )
        self.loop += 1
        record = {
            "loop": self.loop,
            "contact_inner_steps": int(self.config.contact_inner_steps),
            "physics_terms": self.config.physics_terms,
            "phase_weighting": "uniform",
            "contact_normalization": self.config.contact_normalization,
            "contact_loss_shape": self.config.contact_loss_shape,
            "contact_loss_beta": float(self.config.contact_loss_beta),
            "contact_smooth_l1_delta": float(
                self.config.contact_smooth_l1_delta
            ),
            "contact_target": self.config.contact_target,
            "contact_point_scale": self.config.contact_point_scale,
            "lambda_pde": lambda_pde,
            "lambda_data": lambda_data,
            "contact_learning_rate": float(
                self.opt_contact.param_groups[0]["lr"]
            ),
            "air_learning_rate": float(self.opt_air.param_groups[0]["lr"]),
            "air_loss": float(air_total.total.detach()),
            "contact_loss": float(contact_total.total.detach()),
            "air_parts": dict(air_total.parts),
            "contact_parts": dict(contact_total.parts),
            "counts": {**{f"air.{k}": v for k, v in air_total.counts.items()},
                       **{f"contact.{k}": v for k, v in contact_total.counts.items()}},
            "scales_by_case": {
                case.case_id: case.scale_dict() for case, _ in batches
            },
            "event_alignment_by_case": {
                case.case_id: dict(case.event_alignment) for case, _ in batches
            },
            "right_boundary_coverage_by_case": {
                case.case_id: _theta_coverage(case, batch.t_right)
                for case, batch in batches
            },
        }
        self.history.loops.append(record)
        return record

    # -- validation ------------------------------------------------------
    def _air_errors(self, case: CaseData, batch: CaseBatch) -> dict[str, Any]:
        if batch.t_data.numel() == 0:
            return {
                "air_rmse": None,
                "rho_rmse": None, "u_rmse": None, "p_rmse": None,
                "n_rho": 0, "n_u": 0, "n_p": 0,
                "n_outside_domain": 0,
            }
        scales = self._scales[case.case_id]
        with torch.enable_grad():
            r0d, rsd, dsd = self._contact_inputs(case, batch.t_data)
            c_data = self.contact_net(
                batch.t_data.reshape(-1, 1), r0d, rsd, dsd,
                self._closures[case.case_id],
                time_input=case.time_input, create_graph=False,
            )
        c_data = _detach_contact(c_data)
        zeta, inside, outside = data_coordinates(
            radius=batch.radius_data, t=batch.t_data, contact=c_data, case=case
        )
        inside = inside.reshape(-1)
        r0 = _full(case.charge_radius_m, batch.t_data)
        with torch.no_grad():
            fields = self.air_net(
                zeta.detach(), batch.t_data.reshape(-1, 1), r0.reshape(-1, 1), scales,
                time_input=case.time_input,
            )
            rho_err, n_rho = masked_rmse(
                fields.density, batch.rho_data, batch.valid_rho & inside,
                case.rho_scale,
            )
            u_err, n_u = masked_rmse(
                fields.velocity, batch.u_data, batch.valid_u & inside,
                case.u_scale,
            )
            p_err, n_p = masked_rmse(
                fields.pressure, batch.p_data, batch.valid_p & inside,
                case.p_scale,
            )
        components = [value for value in (rho_err, u_err, p_err) if value is not None]
        return {
            "air_rmse": sum(components) / len(components) if components else None,
            "rho_rmse": rho_err, "u_rmse": u_err, "p_rmse": p_err,
            "n_rho": n_rho, "n_u": n_u, "n_p": n_p,
            "n_outside_domain": int(outside),
        }

    def evaluate(self) -> dict[str, Any]:
        if not self._validation:
            return {
                "score": None,
                "evaluable": False,
                "reason": "no independent validation frames were configured "
                          "(validation.holdout_fraction is 0 or no split exists)",
                "cases": [],
            }
        per_case: list[dict[str, Any]] = []
        for sample in self._validation:
            case = next(c for c in self.validation_cases if c.case_id == sample.case_id)
            batch = sample.batch
            air = self._air_errors(case, batch)
            violation = None
            cells_violation = None
            point_violation = None
            n_contact = 0
            if batch.t_contact.numel():
                with torch.enable_grad():
                    r0, rs, ds = self._contact_inputs(case, batch.t_contact)
                    c_fields = self.contact_net(
                        batch.t_contact.reshape(-1, 1), r0, rs, ds,
                        self._closures[case.case_id],
                        time_input=case.time_input, create_graph=False,
                    )
                c_fields = _detach_contact(c_fields)
                violation, n_contact = contact_violation_rmse(c_fields, batch, case)
                cells_violation, _ = contact_violation_cells_rmse(
                    c_fields, batch, case
                )
                point_violation, _ = contact_point_rmse(
                    c_fields, batch, case,
                    scale=self.config.contact_point_scale,
                )
            available = [
                value for value in (air["air_rmse"], violation) if value is not None
            ]
            score = sum(available) if available else None
            per_case.append({
                "case_id": case.case_id,
                "evaluable": bool(available),
                **air,
                "contact_violation": violation,
                "contact_violation_cells": cells_violation,
                "contact_point_rmse": point_violation,
                "n_contact": n_contact,
                "score": score,
            })
        scores = [item["score"] for item in per_case if item["score"] is not None]
        return {
            "score": sum(scores) / len(scores) if scores else None,
            "evaluable": bool(scores),
            "n_cases": len(per_case),
            "n_evaluable": len(scores),
            "reason": (
                None if scores else
                "no validation case has any valid data or contact label; the score "
                "is not evaluable and must not be used for best-model selection"
            ),
            "cases": per_case,
        }

    def train(self, *, loops: int | None = None, resume_loop: int | None = None) -> dict[str, Any]:
        target = self.config.loops if loops is None else int(loops)
        if target < self.loop:
            raise TrainingError(f"target loops {target} is below current loop {self.loop}")
        if self.loop == 0 and self.config.contact_warm_start != "none":
            self.warm_start_contact_poly()
        records = []
        while self.loop < target:
            record = self.step()
            # Record the optimizers' actual learning rates: they are not the
            # config values after a resume or a CLI override.  ``learning_rate``
            # is retained for older tools and means the ContactNet value.
            rates = self.effective_learning_rates()
            record["learning_rate"] = rates["contact"]
            record["contact_learning_rate"] = rates["contact"]
            record["air_learning_rate"] = rates["air"]
            record["contact_data_weight"] = float(self.config.contact_data_weight)
            records.append(record)
            if self.config.log_every > 0 and self.loop % self.config.log_every == 0:
                parts = record.get("air_parts", {})
                print(
                    f"loop {self.loop:5d}  air={record['air_loss']:.6e}  "
                    f"contact={record['contact_loss']:.6e}  "
                    f"lambda_data={record['lambda_data']:.3f}  "
                    f"lr_contact={record['contact_learning_rate']:.3e}  "
                    f"lr_air={record['air_learning_rate']:.3e}  "
                    f"pde_norm m={parts.get('pde_mass_normalised', float('nan')):.3e} "
                    f"mom={parts.get('pde_momentum_normalised', float('nan')):.3e} "
                    f"e={parts.get('pde_energy_normalised', float('nan')):.3e}"
                )
            if self.config.validate_every > 0 and self.loop % self.config.validate_every == 0:
                verdict = self.evaluate()
                if verdict["evaluable"] and verdict["score"] is not None:
                    if verdict["score"] < self.history.best_score:
                        self.history.best_score = verdict["score"]
                        self.history.best_loop = self.loop
                        self.save(self.output_dir / "best.pt")
                    print(f"  validation score = {verdict['score']:.6e}")
                else:
                    print(
                        "  validation not evaluable: "
                        f"{verdict.get('reason') or 'no usable validation samples'}"
                    )
            if self.config.checkpoint_every > 0 and self.loop % self.config.checkpoint_every == 0:
                self.save(self.output_dir / "last.pt")
        self.save(self.output_dir / "last.pt")
        return {
            "loops": self.loop,
            "history": self.history.as_dict(),
            "last_validation": self.evaluate(),
            "contact_warm_start": self.warm_start_report,
        }

    # -- checkpoint ------------------------------------------------------
    @staticmethod
    def _case_signature(case: CaseData) -> str:
        digest = hashlib.sha256()

        def add(name: str, value) -> None:
            digest.update(name.encode("utf-8"))
            if isinstance(value, str):
                digest.update(value.encode("utf-8"))
                return
            array = np.ascontiguousarray(np.asarray(value))
            digest.update(array.dtype.str.encode("ascii"))
            digest.update(str(array.shape).encode("ascii"))
            digest.update(array.tobytes())

        add("case_id", case.case_id)
        add("role", case.role)
        add("charge_radius", np.asarray([case.charge_radius_m]))
        add("precursor", json.dumps(case.precursor, sort_keys=True, allow_nan=True))
        add("t0", np.asarray([case.t0]))
        add("t_end", np.asarray([case.t_end]))
        add("initial", np.asarray([
            case.initial.Rc0, case.initial.Rs0, case.initial.zeta_s0,
            case.initial.Rs_data_at_t0,
        ]))
        add("shock_times", case.shock.times)
        add("shock_radii", case.shock.radii)
        add("shock_valid", case.shock.valid)
        add("contact_times", case.contact.times)
        add("contact_low", case.contact.low)
        add("contact_up", case.contact.up)
        add("contact_valid", case.contact.valid)
        add(
            "raw_times",
            np.zeros(0) if case.raw_times_s is None else case.raw_times_s,
        )
        add("obs_time", case.observations.time)
        add("obs_radius", case.observations.radius)
        add("obs_density", case.observations.density)
        add("obs_velocity", case.observations.velocity)
        add("obs_pressure", case.observations.pressure)
        add("obs_valid_density", case.observations.valid_density)
        add("obs_valid_velocity", case.observations.valid_velocity)
        add("obs_valid_pressure", case.observations.valid_pressure)
        add("obs_frame", case.observations.frame_index)
        add("event_alignment", json.dumps(case.event_alignment, sort_keys=True, allow_nan=True))
        add("contact_config", json.dumps(case.contact_config, sort_keys=True))
        add("shock_config", json.dumps(case.shock_config, sort_keys=True))
        add("notes", "\n".join(case.notes))
        add("tolerances", json.dumps(case.tolerances, sort_keys=True))
        return digest.hexdigest()

    @staticmethod
    def _batch_payload(batch: CaseBatch) -> dict[str, Any]:
        names = (
            "t_pde", "zeta_pde", "t_ic", "zeta_ic", "t_right", "t_data",
            "radius_data", "rho_data", "u_data", "p_data", "valid_rho",
            "valid_u", "valid_p", "t_contact", "low_contact", "up_contact",
        )
        payload: dict[str, Any] = {"case_id": batch.case_id}
        for name in names:
            value = getattr(batch, name)
            payload[name] = (
                value.detach().cpu().numpy() if hasattr(value, "detach")
                else np.asarray(value)
            )
        reference = getattr(batch, "contact_reference", None)
        payload["contact_reference"] = (
            None if reference is None
            else torch.as_tensor(reference).detach().cpu().numpy()
        )
        return payload

    @staticmethod
    def _batch_from_payload(payload: Mapping[str, Any]) -> CaseBatch:
        def array(name: str, dtype: str):
            value = np.asarray(payload[name])
            return torch.as_tensor(value, dtype=getattr(torch, dtype))

        return CaseBatch(
            case_id=str(payload["case_id"]),
            t_pde=array("t_pde", "float64"), zeta_pde=array("zeta_pde", "float64"),
            t_ic=array("t_ic", "float64"), zeta_ic=array("zeta_ic", "float64"),
            t_right=array("t_right", "float64"),
            t_data=array("t_data", "float64"), radius_data=array("radius_data", "float64"),
            rho_data=array("rho_data", "float64"), u_data=array("u_data", "float64"),
            p_data=array("p_data", "float64"),
            valid_rho=array("valid_rho", "bool"), valid_u=array("valid_u", "bool"),
            valid_p=array("valid_p", "bool"),
            t_contact=array("t_contact", "float64"),
            low_contact=array("low_contact", "float64"),
            up_contact=array("up_contact", "float64"),
            contact_reference=(
                None if payload.get("contact_reference") is None
                else array("contact_reference", "float64")
            ),
        )

    @staticmethod
    def _check_state_dict(module: torch.nn.Module, state: Mapping[str, Any], name: str) -> None:
        current = module.state_dict()
        if set(state) != set(current):
            missing = sorted(set(current) - set(state))
            extra = sorted(set(state) - set(current))
            raise TrainingError(
                f"checkpoint {name} keys do not match the current architecture; "
                f"missing={missing[:5]}, extra={extra[:5]}"
            )
        for key, value in current.items():
            saved = state[key]
            if tuple(saved.shape) != tuple(value.shape) or saved.dtype != value.dtype:
                raise TrainingError(
                    f"checkpoint {name} architecture mismatch at {key!r}: saved "
                    f"shape {tuple(saved.shape)} / dtype {saved.dtype}, current is "
                    f"{tuple(value.shape)} / {value.dtype}"
                )

    @staticmethod
    def _check_optimizer(
        optimizer: torch.optim.Optimizer, state: Mapping[str, Any],
        module: torch.nn.Module, name: str,
    ) -> None:
        parameters = list(module.parameters())
        groups = state.get("param_groups", [])
        if len(groups) != 1 or len(groups[0].get("params", [])) != len(parameters):
            raise TrainingError(
                f"checkpoint {name} optimizer parameter groups do not match the model"
            )
        for key, entry in state.get("state", {}).items():
            if int(key) >= len(parameters):
                raise TrainingError(f"checkpoint {name} optimizer references unknown parameter {key}")
            parameter = parameters[int(key)]
            for field_name in ("exp_avg", "exp_avg_sq"):
                value = entry.get(field_name)
                if value is not None and tuple(value.shape) != tuple(parameter.shape):
                    raise TrainingError(
                        f"checkpoint {name} optimizer state {field_name}[{key}] has "
                        f"shape {tuple(value.shape)}, parameter has {tuple(parameter.shape)}"
                    )

    def save(self, path: Path | str) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "format": "spherical_blast_pinn.contact_air_checkpoint",
            # Version 7 adds the ContactNet inner-step / separate-learning-rate
            # training contract to the saved config.  The network payload and
            # the physics are unchanged, so version-6 checkpoints remain
            # readable for prediction and can be resumed only with the
            # historical contact_inner_steps=1 (checked in ``load``).
            "version": 7,
            "loop": self.loop,
            "stage_state": self.stage_state,
            "contact_net": self.contact_net.state_dict(),
            "air_net": self.air_net.state_dict(),
            "opt_contact": self.opt_contact.state_dict(),
            "opt_air": self.opt_air.state_dict(),
            "contact_net_describe": self.contact_net.describe(),
            "air_net_describe": self.air_net.describe(),
            "config": {
                name: getattr(self.config, name)
                for name in self.config.__dataclass_fields__
            },
            "case_ids": [case.case_id for case in self.cases],
            "case_signatures": [self._case_signature(case) for case in self.cases],
            "case_metadata": [case.as_dict() for case in self.cases],
            "validation_case_ids": [case.case_id for case in self.validation_cases],
            "validation_case_signatures": [
                self._case_signature(case) for case in self.validation_cases
            ],
            "validation": [
                {"case_id": sample.case_id, "batch": self._batch_payload(sample.batch)}
                for sample in self._validation
            ],
            "history": self.history.as_dict(),
            "effective_learning_rates": self.effective_learning_rates(),
            "torch_rng": torch.get_rng_state(),
            "generator": self.generator.get_state(),
            "numpy_rng": np.random.get_state(),
            "python_rng": random.getstate(),
        }
        # Write to a temporary file in the same directory and atomically
        # replace the destination.  ``last.pt`` is rewritten every
        # checkpoint_every loops; a crash or full disk during a direct
        # ``torch.save`` would otherwise leave a truncated (unloadable) file
        # in place of the last good checkpoint.
        descriptor, temporary = tempfile.mkstemp(
            prefix=path.name + ".", suffix=".tmp", dir=str(path.parent)
        )
        os.close(descriptor)
        try:
            torch.save(payload, temporary)
            os.replace(temporary, path)
        finally:
            if os.path.exists(temporary):
                os.unlink(temporary)
        return path

    def load(self, path: Path | str) -> dict[str, Any]:
        path = Path(path)
        payload = torch.load(path, map_location="cpu", weights_only=False)
        if payload.get("format") != "spherical_blast_pinn.contact_air_checkpoint":
            raise TrainingError(f"{path}: not a contact-air checkpoint")
        version = payload.get("version")
        if version not in (6, 7):
            raise TrainingError(
                f"{path}: checkpoint version {version!r} is not supported. "
                "Retrain: version 6 records the product_model (JWL isentropic "
                "or Miller afterburn) closure; version 7 additionally records "
                "the ContactNet inner-step and separate-learning-rate training "
                "contract. Version-5 checkpoints are TNT-isentropic only"
            )
        expected = [case.case_id for case in self.cases]
        if list(payload.get("case_ids", [])) != expected:
            raise TrainingError(
                f"{path}: checkpoint case ids {payload.get('case_ids')!r} do not match "
                f"the current training cases {expected!r}"
            )
        if list(payload.get("case_signatures", [])) != [
            self._case_signature(case) for case in self.cases
        ]:
            raise TrainingError(
                f"{path}: training data / precursor / shock trajectory / split "
                "signature does not match the current cases (including the full raw "
                "output clock); refusing to resume on different data"
            )
        validation_ids = [case.case_id for case in self.validation_cases]
        if list(payload.get("validation_case_ids", [])) != validation_ids:
            raise TrainingError(
                f"{path}: checkpoint validation case ids do not match the current split"
            )
        if list(payload.get("validation_case_signatures", [])) != [
            self._case_signature(case) for case in self.validation_cases
        ]:
            raise TrainingError(
                f"{path}: checkpoint validation split/data signature differs from the "
                "current one (including the full raw output clock); the fixed "
                "validation frames would change"
            )
        saved_config = payload.get("config", {})
        for key in (
            "validation_holdout_fraction", "validation_data_points",
            "validation_contact_points", "n_schedule", "n_pde", "n_ic",
            "n_right", "n_data", "n_contact", "seed",
        ):
            saved = saved_config.get(key)
            current = getattr(self.config, key)
            if saved is None or float(saved) != float(current):
                raise TrainingError(
                    f"{path}: checkpoint {key}={saved!r} does not match the current "
                    f"{current!r}; the training/validation split or sampling changed"
                )
        saved_contact_weight = saved_config.get("contact_data_weight", 1.0)
        if float(saved_contact_weight) != float(self.config.contact_data_weight):
            raise TrainingError(
                f"{path}: checkpoint contact_data_weight="
                f"{saved_contact_weight!r} does not match the current "
                f"{self.config.contact_data_weight!r}; pass the same "
                "--contact-data-weight (or configure it) before resuming"
            )
        for key, default in (
            ("contact_normalization", "separation_radius"),
            ("contact_loss_shape", "quadratic"),
            ("contact_target", "interval"),
            ("contact_point_scale", "separation_radius"),
        ):
            saved = saved_config.get(key, default)
            current = getattr(self.config, key)
            if str(saved) != str(current):
                raise TrainingError(
                    f"{path}: checkpoint {key}={saved!r} does not match the "
                    f"current {current!r}; the contact-loss convention changed"
                )
        for key, default in (
            ("contact_loss_beta", 1.0),
            ("contact_smooth_l1_delta", 1.0),
        ):
            saved = saved_config.get(key, default)
            current = getattr(self.config, key)
            if float(saved) != float(current):
                raise TrainingError(
                    f"{path}: checkpoint {key}={saved!r} does not match the "
                    f"current {current!r}; the contact-loss convention changed"
                )
        saved = saved_config.get("contact_inner_steps", 1)
        if int(saved) != int(self.config.contact_inner_steps):
            raise TrainingError(
                f"{path}: checkpoint contact_inner_steps={saved!r} does not "
                f"match the current {self.config.contact_inner_steps!r}; the "
                "ContactNet optimization budget changed"
            )
        for key, default in (
            ("pressure_data_loss", "linear"),
            ("pressure_boundary_loss", "linear"),
            ("density_data_loss", "linear"),
        ):
            saved = saved_config.get(key, default)
            current = getattr(self.config, key)
            if str(saved) != str(current):
                raise TrainingError(
                    f"{path}: checkpoint {key}={saved!r} does not match "
                    f"the current {current!r}; the data/boundary loss changed"
                )
        saved = saved_config.get("shock_consistency_weight", 0.0)
        if float(saved) != float(self.config.shock_consistency_weight):
            raise TrainingError(
                f"{path}: checkpoint shock_consistency_weight={saved!r} does "
                f"not match the current {self.config.shock_consistency_weight!r}"
            )
        saved = saved_config.get("shock_consistency_start_loop", 0)
        if int(saved) != int(self.config.shock_consistency_start_loop):
            raise TrainingError(
                f"{path}: checkpoint shock_consistency_start_loop={saved!r} "
                f"does not match the current "
                f"{self.config.shock_consistency_start_loop!r}"
            )
        saved = saved_config.get("closure_correction_shock_progress_max", 30.0)
        if float(saved) != float(self.config.closure_correction_shock_progress_max):
            raise TrainingError(
                f"{path}: checkpoint closure_correction_shock_progress_max="
                f"{saved!r} does not match the current "
                f"{self.config.closure_correction_shock_progress_max!r}"
            )
        saved_correction = saved_config.get("closure_pressure_correction")
        current_correction = self.config.closure_pressure_correction
        saved_pairs = (
            None if saved_correction is None
            else tuple((float(x), float(f)) for x, f in saved_correction)
        )
        if saved_pairs != current_correction:
            raise TrainingError(
                f"{path}: checkpoint closure_pressure_correction does not "
                "match the current table; the closure target changed"
            )
        saved = saved_config.get("training_mode", "alternating")
        current = self.config.training_mode
        if str(saved) != str(current):
            raise TrainingError(
                f"{path}: checkpoint training_mode={saved!r} does not match "
                f"the current {current!r}; alternating and joint have different "
                "ContactNet objectives (IC/interface/PDE vs interval data only)"
            )
        saved = saved_config.get("physics_terms", "full")
        current = self.config.physics_terms
        if str(saved) != str(current):
            raise TrainingError(
                f"{path}: checkpoint physics_terms={saved!r} does not match "
                f"the current {current!r}; a data-only baseline cannot resume "
                "from a physics-informed checkpoint"
            )
        # The time scale is a plain attribute, not a state_dict entry, so the
        # shape check alone cannot detect a 0.01 checkpoint resumed into a 1.0
        # network.  Check the model metadata before restoring anything.
        for key, module in (
            ("contact_net", self.contact_net), ("air_net", self.air_net),
        ):
            if not describe_matches(payload.get(f"{key}_describe"), module.describe()):
                raise TrainingError(
                    f"{path}: {key} model metadata (time_reference_s / architecture) "
                    "does not match the current network; refusing to resume"
                )
        self._check_state_dict(self.contact_net, payload["contact_net"], "contact_net")
        self._check_state_dict(self.air_net, payload["air_net"], "air_net")
        self._check_optimizer(
            self.opt_contact, payload["opt_contact"], self.contact_net, "opt_contact"
        )
        self._check_optimizer(self.opt_air, payload["opt_air"], self.air_net, "opt_air")
        saved_validation = payload.get("validation", [])
        if [entry.get("case_id") for entry in saved_validation] != validation_ids:
            raise TrainingError(
                f"{path}: saved validation samples do not match the current validation cases"
            )
        restored_validation = [
            ValidationSample(
                case_id=str(entry["case_id"]),
                batch=self._batch_from_payload(entry["batch"]),
            )
            for entry in saved_validation
        ]
        self.contact_net.load_state_dict(payload["contact_net"])
        self.air_net.load_state_dict(payload["air_net"])
        self.opt_contact.load_state_dict(payload["opt_contact"])
        self.opt_air.load_state_dict(payload["opt_air"])
        self.loop = int(payload["loop"])
        self.stage_state = str(payload.get("stage_state", "alternating"))
        history = payload.get("history", {})
        saved_best = history.get("best_score", None)
        best_score = float("inf") if saved_best is None else float(saved_best)
        self.history = TrainingHistory(
            loops=list(history.get("loops", [])),
            best_score=best_score,
            best_loop=history.get("best_loop"),
        )
        self._validation = restored_validation
        if "torch_rng" in payload:
            torch.set_rng_state(payload["torch_rng"])
        if "generator" in payload:
            self.generator.set_state(payload["generator"])
        if "numpy_rng" in payload:
            np.random.set_state(payload["numpy_rng"])
        if "python_rng" in payload:
            random.setstate(payload["python_rng"])
        return {"loop": self.loop, "case_ids": expected, "stage_state": self.stage_state}


__all__ = [
    "AlternatingTrainer",
    "TrainConfig",
    "TrainingError",
    "TrainingHistory",
    "LossError",
]
