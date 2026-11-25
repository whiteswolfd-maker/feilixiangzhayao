"""Torch Miller closure used by the PBXW-115 training path."""
from __future__ import annotations

import pytest
import torch

from spherical_blast_pinn.contact_air.aluminized import PBXW115_EFFECTIVE
from spherical_blast_pinn.contact_air.models import (
    MillerClosure,
    closure_from_precursor,
)

PRECURSOR = {
    "product_model": "miller",
    "jwl": {
        "A": 372.9e9, "B": 5.412e9, "C": 0.0,
        "R1": 4.453, "R2": 1.102, "omega": 0.344,
    },
    "afterburn": {
        "Q0": 1.0e9, "QA_per_us": 0.02, "QM": 0.68, "QN": 0.185,
        "E0": 6.0e9, "rate_pressure_scale": 1.0e11,
    },
    "V_sep": 4.7987802628035094,
    "R_sep": 0.0843361217152618,
}


def test_miller_closure_t0_pressure_matches_scalar_model():
    like = torch.zeros(1, 1, dtype=torch.float64)
    closure = closure_from_precursor(PRECURSOR, like=like)
    assert isinstance(closure, MillerClosure)
    V0 = torch.tensor(4.7987802628035094, dtype=torch.float64)
    zero = torch.zeros((), dtype=torch.float64)
    p0 = closure.pressure(V0, closure.E0, zero)
    expected = PBXW115_EFFECTIVE.pressure(4.7987802628035094, 6.0e9, 0.0)
    assert float(p0) == pytest.approx(expected, rel=1.0e-12)
    assert float(closure.rate(p0, zero)) > 0.0


def test_miller_closure_profile_is_finite_and_positive():
    like = torch.zeros(1, 1, dtype=torch.float64)
    closure = closure_from_precursor(PRECURSOR, like=like)
    times = torch.linspace(0.0, 2.0e-5, 9, dtype=torch.float64)
    V = torch.linspace(4.7987802628035094, 6.0, 9, dtype=torch.float64)
    dVdt = torch.full((9,), 1.0e5, dtype=torch.float64)
    pressure = closure.pressure_profile(times, V, dVdt)
    assert pressure.shape == times.shape
    assert bool(torch.isfinite(pressure).all())
    assert bool((pressure > 0.0).all())
