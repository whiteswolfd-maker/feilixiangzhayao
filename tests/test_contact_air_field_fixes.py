"""Field fixes: closure-pressure correction and log-density data loss."""
from __future__ import annotations

from pathlib import Path

import pytest
import torch

from spherical_blast_pinn.config import load_config
from spherical_blast_pinn.contact_air.cli import _section, _train_config
from spherical_blast_pinn.contact_air.models import AirNet, ContactNet
from spherical_blast_pinn.contact_air.testing import synthetic_case_for
from spherical_blast_pinn.contact_air.trainer import (
    AlternatingTrainer,
    TrainConfig,
    TrainingError,
)

ROOT = Path(__file__).resolve().parent.parent


def _config(tmp_path, *, correction=None, density="linear"):
    return TrainConfig(
        n_pde=8, n_ic=4, n_right=4, n_data=8, n_contact=6,
        loops=1, learning_rate=1.0e-3, log_every=0, checkpoint_every=0,
        validate_every=0, seed=11, validation_holdout_fraction=0.0,
        validation_data_points=0, validation_contact_points=0,
        density_data_loss=density,
        closure_pressure_correction=correction,
    )


def _trainer(tmp_path, config, cases=None):
    cases = cases or [
        synthetic_case_for(0.05, case_id="r050", n_frames=11, n_radial=1600)
    ]
    return AlternatingTrainer(
        cases=cases,
        contact_net=ContactNet(width=8, depth=1, dtype=torch.float64),
        air_net=AirNet(width=8, depth=1, dtype=torch.float64),
        config=config, output_dir=tmp_path,
    )


def test_new_config_parses_the_field_fix_options():
    section = _section(
        load_config(ROOT / "configs" / "contact_air" / "nonideal_pbxw115_original_fix.yaml")
    )
    config = _train_config(section, None)
    assert config.density_data_loss == "log"
    assert config.closure_pressure_correction is not None
    assert len(config.closure_pressure_correction) == 11
    assert config.closure_pressure_correction[0] == pytest.approx((0.255, 0.115))
    assert config.closure_correction_shock_progress_max == pytest.approx(30.0)


@pytest.mark.parametrize(
    "table",
    [
        ((0.5, 1.0),),                      # fewer than two knots
        ((0.6, 1.0), (0.5, 1.0)),           # not increasing
        ((0.5, 1.0), (0.5, 1.0)),           # duplicate x
        ((0.5, 0.0), (0.6, 1.0)),           # non-positive factor
        ((0.5, float("nan")), (0.6, 1.0)),  # non-finite
    ],
)
def test_invalid_closure_correction_is_rejected(table):
    with pytest.raises(TrainingError):
        TrainConfig(closure_pressure_correction=table)


def test_invalid_correction_coordinate_scale_is_rejected():
    with pytest.raises(TrainingError):
        TrainConfig(closure_correction_shock_progress_max=1.0)


def test_closure_correction_requires_the_miller_closure(tmp_path):
    with pytest.raises(TrainingError, match="Miller"):
        _trainer(
            tmp_path,
            _config(tmp_path, correction=((0.3, 1.0), (0.6, 2.0))),
        )


def test_log_density_loss_trains_and_reports_finite_terms(tmp_path):
    config = _config(tmp_path, density="log")
    trainer = _trainer(tmp_path, config)
    record = trainer.step()
    assert record["air_loss"] >= 0.0
    assert record["counts"]["air.data_rho"] > 0
    assert torch.isfinite(torch.tensor(record["air_loss"]))
