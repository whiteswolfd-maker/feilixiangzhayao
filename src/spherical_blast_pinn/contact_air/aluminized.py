"""Aluminized-explosive product model of Yue Junzheng (2017), Chapter 4.

This module is a calibration layer: it implements the Miller-form JWL

    p = A (1 - w/(R1 V)) exp(-R1 V)
      + B (1 - w/(R2 V)) exp(-R2 V)
      + w (E + lambda Q) / V

with

    d lambda / dt = a (1 - lambda)^m p^n,

the CJ state implied by the JWL parameters, and the initial-shock outflow
state obtained by expanding the products from CJ and matching the air
strong-shock relation.  Everything is in SI; the Miller rate constant is
stored in 1/us with an explicit pressure scale so the unit convention can be
calibrated against the published outflow table.

The module deliberately does not touch the TNT path in ``precursor.py``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq

AIR_DENSITY = 1.225
AIR_GAMMA = 1.4
AIR_PRESSURE = 101325.0


@dataclass(frozen=True)
class MillerJWL:
    """JWL parameters plus the Miller reaction constants (SI)."""

    A: float
    B: float
    R1: float
    R2: float
    omega: float
    E0: float
    Q: float
    a_per_us: float
    m: float
    n: float
    rho0: float
    rate_pressure_scale: float = 1.0e6

    def __post_init__(self) -> None:
        for name in (
            "A", "B", "R1", "R2", "omega", "E0", "Q",
            "a_per_us", "m", "n", "rho0", "rate_pressure_scale",
        ):
            value = float(getattr(self, name))
            if not math.isfinite(value) or value <= 0.0:
                raise ValueError(f"{name} must be finite and positive")

    def pressure(self, V: float, E: float, lam: float) -> float:
        return (
            self.A * (1.0 - self.omega / (self.R1 * V)) * math.exp(-self.R1 * V)
            + self.B * (1.0 - self.omega / (self.R2 * V)) * math.exp(-self.R2 * V)
            + self.omega * (E + lam * self.Q) / V
        )

    def dp_dV(self, V: float, E: float, lam: float) -> float:
        """Frozen-composition derivative (E and lambda held fixed)."""
        return (
            self.A
            * math.exp(-self.R1 * V)
            * (self.omega / (self.R1 * V * V) - self.R1 * (1.0 - self.omega / (self.R1 * V)))
            + self.B
            * math.exp(-self.R2 * V)
            * (self.omega / (self.R2 * V * V) - self.R2 * (1.0 - self.omega / (self.R2 * V)))
            - self.omega * (E + lam * self.Q) / (V * V)
        )

    def sound_speed(self, V: float, E: float, lam: float) -> float:
        value = -V * V * self.dp_dV(V, E, lam) / self.rho0
        return math.sqrt(max(value, 0.0))

    def rate(self, p: float, lam: float) -> float:
        """d lambda / dt in 1/s."""
        a_si = self.a_per_us * 1.0e6
        pressure = max(p / self.rate_pressure_scale, 0.0)
        return a_si * pressure ** self.n * max(1.0 - lam, 0.0) ** self.m


@dataclass(frozen=True)
class CJState:
    V: float
    pressure: float
    density: float
    velocity: float
    sound_speed: float
    detonation_velocity: float


@dataclass(frozen=True)
class OutflowState:
    V: float
    radius: float
    pressure: float
    velocity: float
    total_energy: float
    lam: float
    time: float


def cj_state(model: MillerJWL) -> CJState:
    """Solve the CJ condition p + (1 - V) dp/dV = 0 at lambda = 0."""

    def residual(V: float) -> float:
        return model.pressure(V, model.E0, 0.0) + (1.0 - V) * model.dp_dV(
            V, model.E0, 0.0
        )

    V = brentq(residual, 0.2, 1.0 - 1.0e-9, xtol=1.0e-14)
    p = model.pressure(V, model.E0, 0.0)
    c = model.sound_speed(V, model.E0, 0.0)
    D = math.sqrt(-model.dp_dV(V, model.E0, 0.0) / model.rho0)
    u = D * (1.0 - V)
    return CJState(
        V=V,
        pressure=p,
        density=model.rho0 / V,
        velocity=u,
        sound_speed=c,
        detonation_velocity=D,
    )


def outflow_state(
    model: MillerJWL,
    charge_radius: float,
    *,
    v_max: float = 60.0,
    rtol: float = 1.0e-9,
    atol: tuple[float, float, float, float] = (1.0e-7, 1.0e-3, 1.0e-11, 1.0e-14),
) -> OutflowState:
    """Expand the products from CJ until the strong-shock matching condition."""

    cj = cj_state(model)
    R0 = float(charge_radius)
    if not math.isfinite(R0) or R0 <= 0.0:
        raise ValueError("charge_radius must be finite and positive")

    def rhs(V: float, y: np.ndarray) -> list[float]:
        u, E, lam, _t = y
        p = model.pressure(V, E, lam)
        c = model.sound_speed(V, E, lam)
        dt_dV = R0 / (3.0 * u * V ** (2.0 / 3.0))
        return [
            c / V,
            -p,
            model.rate(p, lam) * dt_dV,
            dt_dV,
        ]

    def hit(V: float, y: np.ndarray) -> float:
        u, E, lam, _t = y
        p = model.pressure(V, E, lam)
        u_air = math.sqrt(2.0 * p / ((AIR_GAMMA + 1.0) * AIR_DENSITY))
        return u - u_air

    hit.terminal = True
    hit.direction = 1.0

    solution = solve_ivp(
        rhs,
        (cj.V, v_max),
        [cj.velocity, model.E0, 0.0, 0.0],
        events=hit,
        rtol=rtol,
        atol=list(atol),
        max_step=0.005,
        dense_output=False,
    )
    if solution.t_events[0].size:
        V = float(solution.t_events[0][0])
        u, E, lam, t = (float(value) for value in solution.y_events[0][0])
    else:
        V = float(solution.t[-1])
        u, E, lam, t = (float(value) for value in solution.y[:, -1])
    return OutflowState(
        V=V,
        radius=R0 * V ** (1.0 / 3.0),
        pressure=model.pressure(V, E, lam),
        velocity=u,
        total_energy=E + lam * model.Q,
        lam=lam,
        time=t,
    )


PBXW115 = MillerJWL(
    A=372.9e9,
    B=5.412e9,
    R1=4.453,
    R2=1.102,
    omega=0.344,
    E0=6.0e9,
    Q=6.0e9,
    a_per_us=0.028,
    m=0.68,
    n=0.185,
    rho0=1792.0,
    # Calibrated against the d0 trend of Table 4.4: with p in GPa the larger
    # charge burns more by outflow (lambda 0.62 -> 0.92) and V/p/u/E rise with
    # size, as in the thesis.  With p in MPa lambda saturates at 1 and the
    # size trend reverses, so GPa is the consistent rate pressure unit.
    rate_pressure_scale=1.0e9,
)

# Effective model used by the production LS-DYNA PBXW-115 decks
# (R50_pbxw115_prod/R50.k and R100_pbxw115_prod/R100.k):
#   *EOS_JWL_AFTERBURN, OPT=3, Q0=0.01 Mbar (1 GPa), QA=0.02 with p in Mbar.
# The paper-nominal PBXW115 above (Q=6 GPa, a=0.028 with p in GPa) is kept for
# the literature comparison only; the reduced effective values are what the
# ALE1D decks actually ran and what the PINN closure must match.
PBXW115_EFFECTIVE = MillerJWL(
    A=372.9e9,
    B=5.412e9,
    R1=4.453,
    R2=1.102,
    omega=0.344,
    E0=6.0e9,
    Q=1.0e9,
    a_per_us=0.02,
    m=0.68,
    n=0.185,
    rho0=1792.0,
    rate_pressure_scale=1.0e11,
)


def _main() -> None:
    cj = cj_state(PBXW115)
    print(
        "CJ: V=%.6f p=%.4f GPa rho=%.1f u=%.2f c=%.2f D=%.2f (D-u-c=%.4f)"
        % (
            cj.V,
            cj.pressure / 1e9,
            cj.density,
            cj.velocity,
            cj.sound_speed,
            cj.detonation_velocity,
            cj.detonation_velocity - cj.velocity - cj.sound_speed,
        )
    )
    for d0 in (0.20, 0.40):
        state = outflow_state(PBXW115, d0 / 2.0)
        print(
            "d0=%.0f cm: V=%.4f r_c=%.5f p=%.2f MPa u=%.1f E=%.4f GPa lam=%.3f t=%.2f us"
            % (
                d0 * 100.0,
                state.V,
                state.radius,
                state.pressure / 1e6,
                state.velocity,
                state.total_energy / 1e9,
                state.lam,
                state.time * 1e6,
            )
        )
    print("Table 4.4 d0=20/40: V=15.4686/16.699 p=72.8/79.6 MPa u=7411.3/7748.9 "
          "E=3.2714/3.8614 GPa t=30.5/62.2 us")


if __name__ == "__main__":
    _main()
