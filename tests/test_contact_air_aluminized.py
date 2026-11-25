"""Calibration tests for the Chapter 4 aluminized product model."""

from __future__ import annotations

import math

import pytest

from spherical_blast_pinn.contact_air.aluminized import (
    PBXW115,
    PBXW115_EFFECTIVE,
    cj_state,
    outflow_state,
)


def test_pbxw115_cj_is_self_consistent():
    cj = cj_state(PBXW115)
    assert cj.V == pytest.approx(0.713983, abs=1.0e-5)
    assert cj.pressure / 1.0e9 == pytest.approx(18.116, abs=0.01)
    assert cj.density == pytest.approx(2509.9, abs=1.0)
    assert cj.velocity == pytest.approx(1700.4, abs=1.0)
    assert cj.sound_speed == pytest.approx(4244.8, abs=1.0)
    assert cj.detonation_velocity == pytest.approx(5945.2, abs=1.0)
    assert cj.detonation_velocity - cj.velocity - cj.sound_speed == pytest.approx(
        0.0, abs=1.0e-6
    )


def test_pbxw115_outflow_is_finite_and_physical():
    state = outflow_state(PBXW115, 0.10)
    assert math.isfinite(state.V) and state.V > 1.0
    assert math.isfinite(state.radius) and state.radius > 0.10
    assert math.isfinite(state.pressure) and state.pressure > 0.0
    assert math.isfinite(state.velocity) and state.velocity > 0.0
    assert math.isfinite(state.total_energy) and state.total_energy > 0.0
    assert 0.0 <= state.lam <= 1.0
    assert math.isfinite(state.time) and state.time > 0.0


def test_effective_pbxw115_matches_documented_separation():
    for r0, radius, pressure, velocity, lam in (
        (0.05, 0.08434, 41.996e6, 5345.0, 0.088),
        (0.10, 0.16997, 42.323e6, 5365.7, 0.172),
    ):
        state = outflow_state(PBXW115_EFFECTIVE, r0)
        assert state.radius == pytest.approx(radius, rel=1.0e-4)
        assert state.pressure == pytest.approx(pressure, rel=1.0e-4)
        assert state.velocity == pytest.approx(velocity, rel=1.0e-4)
        assert state.lam == pytest.approx(lam, abs=2.0e-3)


def test_rate_pressure_scale_changes_the_burn_fraction():
    gpa = outflow_state(PBXW115, 0.10)
    mpa_model = type(PBXW115)(
        **{**PBXW115.__dict__, "rate_pressure_scale": 1.0e6}
    )
    mpa = outflow_state(mpa_model, 0.10)
    assert mpa.lam > gpa.lam
