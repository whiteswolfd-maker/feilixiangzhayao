"""Shared ContactNet and AirNet.

``ContactNet`` maps physical ``(t, R0)`` to ``R_c``.  ``R_c`` is parameterised
as ``R_s(t) * sigmoid(raw)`` so it stays inside the identified external shock;
``dR_c/dt`` is formed from the full product rule, including the measured
``dR_s/dt = D_s`` and the autograd derivative of ``raw``.  ``AirNet`` maps
``(zeta, t, R0)`` to ``(rho, u, p)``; ``e = p/((gamma_a-1) rho)`` is derived.

The two networks share parameters across all training radii.  They support two
explicit time-input conventions:

``legacy``
    ``x_t = t / time_reference_s``.  This is the historical convention; it does
    not remove the per-case origin and does not align similarity stages.

``similarity``
    ``T_star = case.time_scale = R_sep / u_a_sep`` and
    ``theta = (t - case.t0) / T_star``, then
    ``x_t = theta / similarity_input_divisor``.  The divisor is only a fixed
    numerical input scale (64.0 in this experiment); it is not a physical
    constant and is never selected from validation error.

The conversion is shared by the normal and functional AirNet paths.  ``t``
remains physical seconds in every derivative: the scaling is inside the
autograd graph, so ``d x_t / d t = 1 / (divisor * T_star)`` and the PDE/contact
speed chain rule is unchanged.  ``R0`` and ``zeta`` are never rescaled.

``AirNet`` also has an optional ``r0_input_gate``.  Its default ``none`` is the
historical behavior.  ``similarity_time`` replaces ``R0`` in the network input
by ``R0 * (1 - exp(-(t-t0)/T_star))``: at t0 the R0 input is zero for every
case, while the output value is still a soft IC target, not a hard value.

``AirNet.forward_functional(..., detach_parameters=True)`` evaluates the same
network with frozen parameter values.  The contact stage uses it so gradients
can flow through ``zeta``/``t`` into ``ContactNet`` without populating any
``AirNet`` parameter gradient; this is parameter isolation, not ``no_grad`` on
the physical residual.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Mapping

import torch
from torch import nn
from torch.nn import functional as F


class ModelError(RuntimeError):
    """A network input or physical closure is invalid."""


TIME_INPUT_MODES = ("legacy", "similarity")
R0_INPUT_GATE_MODES = ("none", "similarity_time")
SIMILARITY_INPUT_DIVISOR_DEFAULT = 64.0


@dataclass(frozen=True)
class TimeInput:
    """Per-case origin and physical time scale for the similarity input.

    ``origin`` is the model time ``t0`` in seconds and ``scale`` is
    ``R_sep/u_a_sep`` in seconds.  Both are physical quantities; the network
    divisor is a separate numerical input scale stored on the network.

    ``window`` is the optional physical training window ``t_end - t0``.  When
    it is set, the similarity input is ``(t - origin)/window`` and lies in
    ``[0, 1]``; the divisor is not applied.  It is a numerical coordinate
    normalization, not a physical time.
    """

    origin: float
    scale: float
    window: float | None = None

    def __post_init__(self) -> None:
        origin = float(self.origin)
        scale = float(self.scale)
        if not math.isfinite(origin):
            raise ModelError("time-input origin must be finite")
        if not math.isfinite(scale) or scale <= 0.0:
            raise ModelError("time-input scale must be finite and positive")
        if self.window is not None:
            window = float(self.window)
            if not math.isfinite(window) or window <= 0.0:
                raise ModelError("time-input window must be finite and positive")
            object.__setattr__(self, "window", window)
        object.__setattr__(self, "origin", origin)
        object.__setattr__(self, "scale", scale)


def _validate_time_input_mode(mode: str) -> str:
    value = str(mode)
    if value not in TIME_INPUT_MODES:
        raise ModelError(
            f"time input mode must be one of {TIME_INPUT_MODES}, got {value!r}"
        )
    return value


def _validate_divisor(value: float) -> float:
    divisor = float(value)
    if not math.isfinite(divisor) or divisor <= 0.0:
        raise ModelError("similarity input divisor must be finite and positive")
    return divisor


def _validate_r0_input_gate(mode: str) -> str:
    value = str(mode)
    if value not in R0_INPUT_GATE_MODES:
        raise ModelError(
            f"R0 input gate must be one of {R0_INPUT_GATE_MODES}, got {value!r}"
        )
    return value


@dataclass(frozen=True)
class JWLClosure:
    A: torch.Tensor
    B: torch.Tensor
    C: torch.Tensor
    R1: torch.Tensor
    R2: torch.Tensor
    omega: torch.Tensor
    V_sep: torch.Tensor
    R_sep: torch.Tensor

    def pressure(self, V: torch.Tensor) -> torch.Tensor:
        return (
            self.A * torch.exp(-self.R1 * V)
            + self.B * torch.exp(-self.R2 * V)
            + self.C / torch.clamp(V, min=1.0e-12) ** (1.0 + self.omega)
        )

    def pointwise_pressure(self, V: torch.Tensor) -> torch.Tensor:
        return self.pressure(V)


@dataclass(frozen=True)
class MillerClosure:
    """PBXW-115 Miller afterburn closure (torch, differentiable).

    ``pressure(V, E, lam)`` is the JWL EOS with the afterburn energy term.
    The state ``(E, lam)`` is integrated along the predicted contact
    trajectory by :meth:`pressure_profile`; ``pointwise_pressure`` is only a
    placeholder for callers that do not need the product pressure (prediction
    payload, contact-data loss).
    """

    A: torch.Tensor
    B: torch.Tensor
    R1: torch.Tensor
    R2: torch.Tensor
    omega: torch.Tensor
    E0: torch.Tensor
    Q: torch.Tensor
    a_per_us: torch.Tensor
    m: torch.Tensor
    n: torch.Tensor
    rate_pressure_scale: torch.Tensor
    V_sep: torch.Tensor
    R_sep: torch.Tensor

    def pressure(
        self, V: torch.Tensor, E: torch.Tensor, lam: torch.Tensor
    ) -> torch.Tensor:
        Vc = torch.clamp(V, min=1.0e-12)
        return (
            self.A * (1.0 - self.omega / (self.R1 * Vc)) * torch.exp(-self.R1 * Vc)
            + self.B * (1.0 - self.omega / (self.R2 * Vc)) * torch.exp(-self.R2 * Vc)
            + self.omega * (E + lam * self.Q) / Vc
        )

    def pointwise_pressure(self, V: torch.Tensor) -> torch.Tensor:
        zero = torch.zeros_like(V)
        return self.pressure(V, self.E0 + zero, zero)

    def rate(self, p: torch.Tensor, lam: torch.Tensor) -> torch.Tensor:
        a_si = self.a_per_us * 1.0e6
        pressure = torch.clamp(p / self.rate_pressure_scale, min=0.0)
        return (
            a_si
            * pressure ** self.n
            * torch.clamp(1.0 - lam, min=0.0) ** self.m
        )

    def pressure_profile(
        self,
        times: torch.Tensor,
        V: torch.Tensor,
        dVdt: torch.Tensor,
    ) -> torch.Tensor:
        """Integrate (E, lambda) from t0 and return p_c at the time nodes.

        The contact trajectory ``V(t)`` and ``dV/dt`` are supplied by the
        trainer from the predicted ContactNet radius.  RK4 in time; the
        midpoint volume and volume rate are linear averages of the nodes.
        """
        if times.ndim != 1 or V.ndim != 1 or dVdt.ndim != 1:
            raise ModelError("pressure_profile expects 1-D time/V/dVdt")
        if not (times.numel() == V.numel() == dVdt.numel()):
            raise ModelError("pressure_profile arrays must have the same length")
        E = self.E0
        lam = torch.zeros_like(E)
        out: list[torch.Tensor] = []
        for index in range(times.numel()):
            p_i = self.pressure(V[index], E, lam)
            out.append(p_i)
            if index + 1 >= times.numel():
                break
            dt = times[index + 1] - times[index]
            V_mid = 0.5 * (V[index] + V[index + 1])
            dV_mid = 0.5 * (dVdt[index] + dVdt[index + 1])
            k1_e = -p_i * dVdt[index]
            k1_l = self.rate(p_i, lam)
            p2 = self.pressure(V_mid, E + 0.5 * dt * k1_e, lam + 0.5 * dt * k1_l)
            k2_e = -p2 * dV_mid
            k2_l = self.rate(p2, lam + 0.5 * dt * k1_l)
            p3 = self.pressure(V_mid, E + 0.5 * dt * k2_e, lam + 0.5 * dt * k2_l)
            k3_e = -p3 * dV_mid
            k3_l = self.rate(p3, lam + 0.5 * dt * k2_l)
            p4 = self.pressure(V[index + 1], E + dt * k3_e, lam + dt * k3_l)
            k4_e = -p4 * dVdt[index + 1]
            k4_l = self.rate(p4, lam + dt * k3_l)
            E = E + dt * (k1_e + 2.0 * k2_e + 2.0 * k3_e + k4_e) / 6.0
            lam = lam + dt * (k1_l + 2.0 * k2_l + 2.0 * k3_l + k4_l) / 6.0
        return torch.stack(out)


@dataclass(frozen=True)
class Scales:
    rho: torch.Tensor
    u: torch.Tensor
    p: torch.Tensor
    e: torch.Tensor
    gamma: torch.Tensor


@dataclass(frozen=True)
class ContactFields:
    radius: torch.Tensor
    speed: torch.Tensor
    sigmoid: torch.Tensor
    raw: torch.Tensor
    pressure: torch.Tensor
    relative_volume: torch.Tensor


@dataclass(frozen=True)
class AirFields:
    density: torch.Tensor
    velocity: torch.Tensor
    pressure: torch.Tensor
    specific_energy: torch.Tensor


def _mlp(input_dim: int, width: int, depth: int, *, dtype, device) -> nn.Sequential:
    layers: list[nn.Module] = []
    last = input_dim
    for _ in range(int(depth)):
        linear = nn.Linear(last, int(width), dtype=dtype, device=device)
        nn.init.xavier_uniform_(linear.weight)
        nn.init.zeros_(linear.bias)
        layers.append(linear)
        layers.append(nn.Tanh())
        last = int(width)
    final = nn.Linear(last, 1, dtype=dtype, device=device)
    nn.init.xavier_uniform_(final.weight)
    nn.init.zeros_(final.bias)
    layers.append(final)
    return nn.Sequential(*layers)


class ContactNet(nn.Module):
    """``(t, R0) -> R_c`` with ``R_c = R_s sigmoid(raw)``."""

    def __init__(self, *, width: int = 50, depth: int = 5, dtype=torch.float64,
                 device="cpu", time_reference_s: float = 1.0,
                 time_input_mode: str = "legacy",
                 similarity_input_divisor: float = SIMILARITY_INPUT_DIVISOR_DEFAULT,
                 contact_output: str = "sigmoid_rs",
                 time_features: str = "linear",
                 chebyshev_degree: int = 0,
                 r0_input_mode: str = "raw",
                 include_r0_feature: bool = True,
                 scale_basis: str = "linear",
                 shock_progress_max: float = 30.0) -> None:
        super().__init__()
        if not math.isfinite(float(time_reference_s)) or float(time_reference_s) <= 0.0:
            raise ModelError("time_reference_s must be finite and positive")
        self.dtype = dtype
        self.device = device
        self.time_reference_s = float(time_reference_s)
        self.time_input_mode = _validate_time_input_mode(time_input_mode)
        self.similarity_input_divisor = _validate_divisor(similarity_input_divisor)
        if contact_output not in (
            "sigmoid_rs", "softplus_shift", "softplus_scaled", "bounded_rs",
            "separation_ratio",
        ):
            raise ModelError(
                "contact_output must be 'sigmoid_rs', 'softplus_shift', "
                "'softplus_scaled', 'bounded_rs' or 'separation_ratio'"
            )
        if time_features not in (
            "linear", "log1p", "sqrt", "chebyshev", "shock_progress"
        ):
            raise ModelError(
                "time_features must be 'linear', 'log1p', 'sqrt', 'chebyshev' "
                "or 'shock_progress'"
            )
        degree = int(chebyshev_degree)
        if time_features in ("chebyshev", "shock_progress") and degree < 1:
            raise ModelError(
                "chebyshev/shock_progress features require chebyshev_degree >= 1"
            )
        if time_features not in ("chebyshev", "shock_progress") and degree != 0:
            raise ModelError(
                "chebyshev_degree is only valid with time_features='chebyshev' "
                "or 'shock_progress'"
            )
        if r0_input_mode not in ("raw", "separation_radius"):
            raise ModelError(
                "r0_input_mode must be 'raw' or 'separation_radius'"
            )
        if not isinstance(include_r0_feature, bool):
            raise ModelError("include_r0_feature must be a boolean")
        if scale_basis not in ("linear", "tensor"):
            raise ModelError("scale_basis must be 'linear' or 'tensor'")
        if scale_basis == "tensor" and not include_r0_feature:
            raise ModelError(
                "scale_basis='tensor' requires include_r0_feature=True"
            )
        if scale_basis == "tensor" and time_features not in (
            "chebyshev", "shock_progress"
        ):
            raise ModelError(
                "scale_basis='tensor' requires a Chebyshev/shock-progress basis"
            )
        if not math.isfinite(float(shock_progress_max)) or float(shock_progress_max) <= 1.0:
            raise ModelError("shock_progress_max must be finite and greater than 1")
        self.contact_output = contact_output
        self.time_features = time_features
        self.chebyshev_degree = degree
        self.r0_input_mode = r0_input_mode
        self.include_r0_feature = include_r0_feature
        self.scale_basis = scale_basis
        self.shock_progress_max = float(shock_progress_max)
        # R0 remains the physical lower bound in ``bounded_rs`` even when it is
        # not an MLP feature.  The flag only changes the MLP input width.
        # ``scale_basis='tensor'`` replaces the single raw-R0 column by the
        # tensor product R0 * T_k(x), so the scale difference may vary with x
        # instead of being one global coefficient.
        if include_r0_feature and scale_basis == "tensor":
            r0_columns = degree
        else:
            r0_columns = 1 if include_r0_feature else 0
        if time_features == "linear":
            input_dim = 1 + r0_columns
        elif time_features in ("chebyshev", "shock_progress"):
            input_dim = degree + r0_columns
        else:
            input_dim = 2 + r0_columns
        self.net = _mlp(input_dim, width, depth, dtype=dtype, device=device)
        if time_features in ("chebyshev", "shock_progress"):
            self.poly = nn.Linear(input_dim, 1, dtype=dtype, device=device)
            nn.init.zeros_(self.poly.weight)
            nn.init.zeros_(self.poly.bias)
        else:
            self.poly = None

    def scaled_time(
        self, t: torch.Tensor, time_input: TimeInput | None = None
    ) -> torch.Tensor:
        """Return the network time argument without breaking autograd.

        In similarity mode the origin and scale are required per case.  The
        physical ``t`` is never detached, so any later ``grad(..., t)`` remains
        a derivative with respect to seconds.
        """
        if self.time_input_mode == "legacy":
            return t / self.time_reference_s
        if time_input is None:
            raise ModelError(
                "similarity time input requires TimeInput(case.t0, case.time_scale)"
            )
        if time_input.window is not None:
            return (t - time_input.origin) / time_input.window
        return (t - time_input.origin) / (
            time_input.scale * self.similarity_input_divisor
        )

    def _time_description(self) -> dict[str, Any]:
        if self.time_input_mode == "legacy":
            return {
                "time_input": "legacy",
                "time_origin_rule": "zero",
                "time_scale_rule": "time_reference_s",
                "similarity_input_divisor": self.similarity_input_divisor,
            }
        return {
            "time_input": "similarity",
            "time_origin_rule": "case.t0",
            "time_scale_rule": "case.t_end - case.t0 (window)",
            "similarity_input_divisor": self.similarity_input_divisor,
        }

    def _chebyshev_terms(self, x: torch.Tensor) -> torch.Tensor:
        terms = [x]
        previous, current = torch.ones_like(x), x
        for _ in range(2, self.chebyshev_degree + 1):
            previous, current = current, 2.0 * x * current - previous
            terms.append(current)
        return torch.cat(terms, dim=-1)

    def shock_progress(self, shock_radius: torch.Tensor, r0: torch.Tensor) -> torch.Tensor:
        """Dimensionless shock progress ``log(R_s/R0)/log(shock_progress_max)``.

        The denominator is a fixed numerical scale (like the similarity input
        divisor), not a per-case normalisation.  Both the value and its
        analytic derivative are used by the separation-ratio output.
        """
        rs = shock_radius.reshape(-1, 1)
        radius0 = r0.reshape(-1, 1)
        if not bool((rs > 0.0).all() and (radius0 > 0.0).all()):
            raise ModelError("shock progress needs positive R_s and R0")
        return torch.log(rs / radius0) / math.log(self.shock_progress_max)

    def _scale_features(
        self, base: torch.Tensor, r0_in: torch.Tensor
    ) -> torch.Tensor:
        """Append the scale feature in the configured basis.

        ``linear`` adds one raw-R0 column (the historical behaviour).
        ``tensor`` adds ``R0 * T_k(x)`` for every Chebyshev term, so the scale
        dependence can vary with x instead of being a single global
        coefficient.  With at least two training radii this is identifiable;
        with one radius it is still a gauge and is not used.
        """
        if not self.include_r0_feature:
            return base
        if self.scale_basis == "tensor":
            return torch.cat([base, r0_in * base], dim=-1)
        return torch.cat([base, r0_in], dim=-1)

    def _features(
        self, t_scaled: torch.Tensor, r0_in: torch.Tensor,
        shock_progress: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if self.time_features == "linear":
            return self._scale_features(t_scaled, r0_in)
        if self.time_features == "chebyshev":
            x = 2.0 * torch.clamp(t_scaled, min=0.0, max=1.0) - 1.0
            return self._scale_features(self._chebyshev_terms(x), r0_in)
        if self.time_features == "shock_progress":
            if shock_progress is None:
                raise ModelError(
                    "shock_progress features require the shock-progress argument"
                )
            x = 2.0 * shock_progress - 1.0
            return self._scale_features(self._chebyshev_terms(x), r0_in)
        if self.time_features == "log1p":
            extra = torch.log1p(torch.clamp(t_scaled, min=0.0)) / math.log(2.0)
        else:  # sqrt
            extra = torch.sqrt(torch.clamp(t_scaled, min=0.0) + 1.0e-6)
        return self._scale_features(torch.cat([t_scaled, extra], dim=-1), r0_in)

    def forward(
        self,
        t: torch.Tensor,
        r0: torch.Tensor,
        shock_radius: torch.Tensor,
        shock_speed: torch.Tensor,
        closure: JWLClosure | MillerClosure,
        *,
        time_input: TimeInput | None = None,
        create_graph: bool = True,
    ) -> ContactFields:
        if not (
            t.shape == r0.shape == shock_radius.shape == shock_speed.shape
        ):
            raise ModelError(
                "t, R0, R_s and dR_s/dt must have the same shape"
            )
        t_leaf = (t if t.requires_grad else t.detach()).reshape(-1, 1).requires_grad_(True)
        r0_in = r0.reshape(-1, 1)
        r0_feature = (
            r0_in / closure.R_sep
            if self.r0_input_mode == "separation_radius"
            else r0_in
        )
        rs_in = shock_radius.reshape(-1, 1)
        ds_in = shock_speed.reshape(-1, 1)
        # The MLP sees a dimensionless time; the conversion stays in the
        # autograd graph, so raw_t below is still d(raw)/dt in 1/s and speed
        # stays m/s.
        t_scaled = self.scaled_time(t_leaf, time_input)
        progress_leaf = None
        if self.time_features == "shock_progress":
            # log(R_s/R0) is a function of t only through R_s(t); keep an
            # explicit leaf so its derivative can be chained analytically with
            # the supplied shock speed.  The shock radius/speed themselves are
            # fixed data, not a detached time lookup.
            progress = self.shock_progress(rs_in, r0_in)
            progress_leaf = progress.detach().requires_grad_(True)
        features = self._features(t_scaled, r0_feature, progress_leaf)
        raw = self.net(features)
        if self.poly is not None:
            raw = raw + self.poly(features)
        if self.time_features == "shock_progress":
            d_raw_dprogress = torch.autograd.grad(
                raw.sum(), progress_leaf,
                create_graph=create_graph, retain_graph=create_graph,
            )[0]
            # d/dt log(R_s/R0) = D_s / R_s; the fixed denominator is the same
            # numerical scale used in ``shock_progress``.
            raw_t = d_raw_dprogress * ds_in / (
                rs_in * math.log(self.shock_progress_max)
            )
        else:
            raw_t = torch.autograd.grad(
                raw.sum(), t_leaf, create_graph=create_graph, retain_graph=create_graph
            )[0]
        s = torch.sigmoid(raw)
        if self.contact_output == "sigmoid_rs":
            radius = rs_in * s
            # Full product rule: R_s(t) sigmoid(raw(t)).
            speed = ds_in * s + rs_in * s * (1.0 - s) * raw_t
        elif self.contact_output == "softplus_shift":
            # Paper-style direct radius.  softplus(raw) is dimensionless, so
            # it is scaled by R0 before adding to the physical lower bound.
            radius = r0_in * (1.0 + F.softplus(raw))
            speed = r0_in * s * raw_t
        elif self.contact_output == "bounded_rs":
            # Lower-bounded and upper-bounded moving-domain form:
            #   R0 < R_c < R_s, no hard cap and no zero-gradient branch.
            # The paper's charge-radius lower bound is retained; the upper
            # bound is the identified shock, required because the air layer
            # ends at R_s.
            radius = r0_in + (rs_in - r0_in) * s
            speed = ds_in * s + (rs_in - r0_in) * s * (1.0 - s) * raw_t
        elif self.contact_output == "separation_ratio":
            # Gauge-free cross-radius form: the network predicts R_c/R_sep.
            # R_sep is per-case known from the precursor, and the only input
            # coordinate is the dimensionless shock progress, so no free R0
            # column exists.  Radius must stay inside the identified shock.
            radius = closure.R_sep * torch.exp(raw)
            speed = radius * raw_t
            if not bool((radius < rs_in).all()):
                raise ModelError(
                    "separation_ratio R_c reached or exceeded the identified "
                    "shock R_s; the air layer would have non-positive thickness"
                )
        else:
            # Scale-aware variant for multi-radius extrapolation; the output
            # form is the same as softplus_shift.
            radius = r0_in * (1.0 + F.softplus(raw))
            speed = r0_in * s * raw_t
        V = closure.V_sep * (radius / closure.R_sep) ** 3
        pressure = closure.pointwise_pressure(V)
        if not bool(torch.isfinite(radius).all() and torch.isfinite(speed).all()):
            raise ModelError("contact radius or speed is not finite")
        return ContactFields(
            radius=radius, speed=speed, sigmoid=s, raw=raw,
            pressure=pressure, relative_volume=V,
        )

    def describe(self) -> dict[str, Any]:
        base_inputs = (
            ["log(R_s/R0)"] if self.time_features == "shock_progress"
            else ["t_s"]
        )
        inputs = list(base_inputs)
        if self.include_r0_feature:
            inputs += (
                ["R0_m * Chebyshev(x)"]
                if self.scale_basis == "tensor"
                else ["R0_m"]
            )
        return {
            "name": "ContactNet",
            "inputs": inputs,
            "include_r0_feature": self.include_r0_feature,
            "scale_basis": self.scale_basis,
            "r0_geometry_role": (
                "none: R_c is scaled by R_sep"
                if self.contact_output == "separation_ratio"
                else "physical lower bound in bounded_rs"
            ),
            "geometry": {
                "sigmoid_rs": "R_c = R_s(t) * sigmoid(raw)",
                "softplus_shift": "R_c = R0 * (1 + softplus(raw))",
                "softplus_scaled": "R_c = R0 * (1 + softplus(raw))",
                "bounded_rs": "R_c = R0 + (R_s(t)-R0)*sigmoid(raw)",
                "separation_ratio": "R_c = R_sep * exp(raw)",
            }[self.contact_output],
            "contact_output": self.contact_output,
            "r0_input_mode": self.r0_input_mode,
            "time_features": self.time_features,
            "chebyshev_degree": self.chebyshev_degree,
            "shock_progress_max": self.shock_progress_max,
            "width": self.net[0].out_features,
            "depth": sum(isinstance(m, nn.Linear) for m in self.net) - 1,
            "parameters": sum(p.numel() for p in self.parameters()),
            "time_reference_s": self.time_reference_s,
            **self._time_description(),
        }


class AirNet(nn.Module):
    """``(zeta, t, R0) -> (rho, u, p)`` with positive density/pressure."""

    def __init__(self, *, width: int = 32, depth: int = 10, dtype=torch.float64,
                 device="cpu", time_reference_s: float = 1.0,
                 time_input_mode: str = "legacy",
                 similarity_input_divisor: float = SIMILARITY_INPUT_DIVISOR_DEFAULT,
                 r0_input_gate: str = "none",
                 include_r0: bool = True) -> None:
        super().__init__()
        if not math.isfinite(float(time_reference_s)) or float(time_reference_s) <= 0.0:
            raise ModelError("time_reference_s must be finite and positive")
        self.time_reference_s = float(time_reference_s)
        self.time_input_mode = _validate_time_input_mode(time_input_mode)
        self.similarity_input_divisor = _validate_divisor(similarity_input_divisor)
        self.r0_input_gate = _validate_r0_input_gate(r0_input_gate)
        if not isinstance(include_r0, bool):
            raise ModelError("include_r0 must be a boolean")
        if not include_r0 and self.r0_input_gate != "none":
            raise ModelError(
                "r0_input_gate is only valid when include_r0=True"
            )
        if self.r0_input_gate != "none" and self.time_input_mode != "similarity":
            raise ModelError(
                "r0_input_gate='similarity_time' requires time_input='similarity'"
            )
        self.include_r0 = include_r0
        layers: list[nn.Module] = []
        last = 3 if include_r0 else 2
        for _ in range(int(depth)):
            linear = nn.Linear(last, int(width), dtype=dtype, device=device)
            nn.init.xavier_uniform_(linear.weight)
            nn.init.zeros_(linear.bias)
            layers.append(linear)
            layers.append(nn.Tanh())
            last = int(width)
        self.trunk = nn.Sequential(*layers)
        self.head_rho = nn.Linear(width, 1, dtype=dtype, device=device)
        self.head_u = nn.Linear(width, 1, dtype=dtype, device=device)
        self.head_p = nn.Linear(width, 1, dtype=dtype, device=device)
        for head in (self.head_rho, self.head_u, self.head_p):
            nn.init.xavier_uniform_(head.weight)
            nn.init.zeros_(head.bias)
        self.dtype = dtype
        self.device = device

    def scaled_time(
        self, t: torch.Tensor, time_input: TimeInput | None = None
    ) -> torch.Tensor:
        if self.time_input_mode == "legacy":
            return t / self.time_reference_s
        if time_input is None:
            raise ModelError(
                "similarity time input requires TimeInput(case.t0, case.time_scale)"
            )
        if time_input.window is not None:
            return (t - time_input.origin) / time_input.window
        return (t - time_input.origin) / (
            time_input.scale * self.similarity_input_divisor
        )

    def _time_description(self) -> dict[str, Any]:
        gate_rule = (
            "none"
            if self.r0_input_gate == "none"
            else "R0*(1-exp(-(t-case.t0)/case.time_scale))"
        )
        if self.time_input_mode == "legacy":
            return {
                "time_input": "legacy",
                "time_origin_rule": "zero",
                "time_scale_rule": "time_reference_s",
                "similarity_input_divisor": self.similarity_input_divisor,
                "r0_input_gate": self.r0_input_gate,
                "r0_gate_rule": gate_rule,
            }
        return {
            "time_input": "similarity",
            "time_origin_rule": "case.t0",
            "time_scale_rule": "case.t_end - case.t0 (window)",
            "similarity_input_divisor": self.similarity_input_divisor,
            "r0_input_gate": self.r0_input_gate,
            "r0_gate_rule": gate_rule,
        }

    def _network_inputs(
        self,
        zeta: torch.Tensor,
        t: torch.Tensor,
        r0: torch.Tensor,
        time_input: TimeInput | None,
    ) -> torch.Tensor:
        """Build the shared AirNet feature vector, ordinary and functional.

        ``r0_input_gate='none'`` is the historical behavior.  The optional
        ``similarity_time`` gate is

            theta=(t-case.t0)/case.time_scale
            gate=1-exp(-theta)
            R0_input=R0*gate

        so at t0 all cases feed R0_input=0 while the output value remains
        soft-constrained only by ``air_ic_loss``.  For t>t0 the physical R0
        input returns smoothly.
        """
        parts = [zeta, self.scaled_time(t, time_input)]
        if self.include_r0:
            if self.r0_input_gate == "none":
                r0_input = r0
            else:
                if time_input is None:
                    raise ModelError(
                        "r0_input_gate='similarity_time' requires "
                        "TimeInput(case.t0, case.time_scale)"
                    )
                theta = (t - time_input.origin) / time_input.scale
                gate = -torch.expm1(-theta)
                r0_input = r0 * gate
            parts.append(r0_input)
        return torch.cat(parts, dim=-1)

    def forward(
        self, zeta: torch.Tensor, t: torch.Tensor, r0: torch.Tensor, scales: Scales,
        *, time_input: TimeInput | None = None,
    ) -> AirFields:
        if zeta.shape != t.shape or zeta.shape != r0.shape:
            raise ModelError("zeta, t and R0 must have the same shape")
        # Dimensionless time; derivatives are still taken with respect to the
        # physical t passed in, because the conversion is part of the graph.
        hidden = self.trunk(self._network_inputs(zeta, t, r0, time_input))
        return self._heads(hidden, scales)

    def _heads(self, hidden: torch.Tensor, scales: Scales) -> AirFields:
        rho_raw = self.head_rho(hidden)
        u_raw = self.head_u(hidden)
        p_raw = self.head_p(hidden)
        density = scales.rho * F.softplus(rho_raw)
        pressure = scales.p * F.softplus(p_raw)
        velocity = scales.u * u_raw
        energy = pressure / (
            torch.clamp(scales.gamma - 1.0, min=1.0e-12)
            * torch.clamp(density, min=1.0e-30)
        )
        if not bool(
            torch.isfinite(density).all()
            and torch.isfinite(velocity).all()
            and torch.isfinite(pressure).all()
        ):
            raise ModelError("air fields are not finite")
        return AirFields(
            density=density, velocity=velocity, pressure=pressure,
            specific_energy=energy,
        )

    def forward_functional(
        self,
        zeta: torch.Tensor,
        t: torch.Tensor,
        r0: torch.Tensor,
        scales: Scales,
        *,
        detach_parameters: bool = True,
        time_input: TimeInput | None = None,
    ) -> AirFields:
        """Evaluate with frozen parameters but live inputs.

        Every ``Linear`` uses detached weight/bias when
        ``detach_parameters=True``.  Gradients with respect to ``zeta``/``t``
        remain, so a ContactNet-dependent ``zeta`` still receives its gradient.
        The time conversion is the same as :meth:`forward`.
        """
        if zeta.shape != t.shape or zeta.shape != r0.shape:
            raise ModelError("zeta, t and R0 must have the same shape")
        hidden = self._network_inputs(zeta, t, r0, time_input)
        for module in self.trunk:
            if isinstance(module, nn.Linear):
                weight = module.weight.detach() if detach_parameters else module.weight
                bias = module.bias.detach() if detach_parameters else module.bias
                hidden = F.linear(hidden, weight, bias)
            elif isinstance(module, nn.Tanh):
                hidden = F.tanh(hidden)
            else:  # pragma: no cover - architecture is fixed
                raise ModelError(f"unsupported trunk module {type(module).__name__}")
        if detach_parameters:
            out_rho = F.linear(hidden, self.head_rho.weight.detach(), self.head_rho.bias.detach())
            out_u = F.linear(hidden, self.head_u.weight.detach(), self.head_u.bias.detach())
            out_p = F.linear(hidden, self.head_p.weight.detach(), self.head_p.bias.detach())
        else:
            out_rho = self.head_rho(hidden)
            out_u = self.head_u(hidden)
            out_p = self.head_p(hidden)
        rho_raw, u_raw, p_raw = out_rho, out_u, out_p
        density = scales.rho * F.softplus(rho_raw)
        pressure = scales.p * F.softplus(p_raw)
        velocity = scales.u * u_raw
        energy = pressure / (
            torch.clamp(scales.gamma - 1.0, min=1.0e-12)
            * torch.clamp(density, min=1.0e-30)
        )
        return AirFields(
            density=density, velocity=velocity, pressure=pressure,
            specific_energy=energy,
        )

    def describe(self) -> dict[str, Any]:
        return {
            "name": "AirNet",
            "inputs": (
                ["zeta", "t_s", "R0_m"] if self.include_r0
                else ["zeta", "t_s"]
            ),
            "include_r0": self.include_r0,
            "outputs": ["rho", "u", "p"],
            "width": self.trunk[0].out_features,
            "depth": sum(isinstance(m, nn.Linear) for m in self.trunk),
            "parameters": sum(p.numel() for p in self.parameters()),
            "time_reference_s": self.time_reference_s,
            **self._time_description(),
        }


def closure_from_precursor(
    precursor: Mapping[str, Any], *, like: torch.Tensor
) -> JWLClosure | MillerClosure:
    jwl = precursor["jwl"]

    def scalar(value: float) -> torch.Tensor:
        return torch.as_tensor(float(value), dtype=like.dtype, device=like.device)

    if precursor.get("product_model") == "miller":
        afterburn = precursor["afterburn"]
        return MillerClosure(
            A=scalar(jwl["A"]), B=scalar(jwl["B"]),
            R1=scalar(jwl["R1"]), R2=scalar(jwl["R2"]),
            omega=scalar(jwl["omega"]),
            E0=scalar(afterburn["E0"]), Q=scalar(afterburn["Q0"]),
            a_per_us=scalar(afterburn["QA_per_us"]),
            m=scalar(afterburn["QM"]), n=scalar(afterburn["QN"]),
            rate_pressure_scale=scalar(
                afterburn.get("rate_pressure_scale", 1.0e11)
            ),
            V_sep=scalar(precursor["V_sep"]), R_sep=scalar(precursor["R_sep"]),
        )
    return JWLClosure(
        A=scalar(jwl["A"]), B=scalar(jwl["B"]), C=scalar(jwl["C"]),
        R1=scalar(jwl["R1"]), R2=scalar(jwl["R2"]), omega=scalar(jwl["omega"]),
        V_sep=scalar(precursor["V_sep"]), R_sep=scalar(precursor["R_sep"]),
    )


def scales_from_precursor(precursor: Mapping[str, Any], *, like: torch.Tensor) -> Scales:
    def scalar(value: float) -> torch.Tensor:
        return torch.as_tensor(float(value), dtype=like.dtype, device=like.device)

    return Scales(
        rho=scalar(precursor["rho_a_sep"]), u=scalar(precursor["u_a_sep"]),
        p=scalar(precursor["p_a_sep"]), e=scalar(precursor["e_a_sep"]),
        gamma=scalar(precursor["gamma_air"]),
    )


def air_fields_with_derivatives(
    net: AirNet,
    zeta: torch.Tensor,
    t: torch.Tensor,
    r0: torch.Tensor,
    scales: Scales,
    *,
    create_graph: bool,
    functional: bool = False,
    time_input: TimeInput | None = None,
) -> tuple[AirFields, dict[str, torch.Tensor]]:
    """Return fields and their first derivatives at fixed ``zeta`` and ``R0``.

    ``functional=True`` freezes the parameter values while keeping input
    derivatives live (contact stage).
    """
    zeta_leaf = zeta.detach().reshape(-1, 1).requires_grad_(True)
    t_leaf = t.detach().reshape(-1, 1).requires_grad_(True)
    if functional:
        fields = net.forward_functional(
            zeta_leaf, t_leaf, r0.reshape(-1, 1), scales,
            detach_parameters=True, time_input=time_input,
        )
    else:
        fields = net(
            zeta_leaf, t_leaf, r0.reshape(-1, 1), scales,
            time_input=time_input,
        )
    derivatives: dict[str, torch.Tensor] = {}
    for name, value in (("rho", fields.density), ("u", fields.velocity), ("p", fields.pressure)):
        derivatives[f"{name}_t"] = torch.autograd.grad(
            value.sum(), t_leaf, create_graph=create_graph, retain_graph=True
        )[0]
        derivatives[f"{name}_z"] = torch.autograd.grad(
            value.sum(), zeta_leaf, create_graph=create_graph, retain_graph=True
        )[0]
    return fields, derivatives


__all__ = [
    "AirFields",
    "AirNet",
    "ContactFields",
    "ContactNet",
    "JWLClosure",
    "ModelError",
    "R0_INPUT_GATE_MODES",
    "Scales",
    "SIMILARITY_INPUT_DIVISOR_DEFAULT",
    "TIME_INPUT_MODES",
    "TimeInput",
    "air_fields_with_derivatives",
    "closure_from_precursor",
    "scales_from_precursor",
]
