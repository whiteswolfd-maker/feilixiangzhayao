"""Gauge-free separation-ratio ContactNet and its interval-lower warm start."""
from __future__ import annotations

import numpy as np
import pytest
import torch

from spherical_blast_pinn.contact_air.models import (
    AirNet,
    ContactNet,
    closure_from_precursor,
)
from spherical_blast_pinn.contact_air.testing import synthetic_case_for
from spherical_blast_pinn.contact_air.trainer import (
    AlternatingTrainer,
    TrainConfig,
)


def _separation_net(
    case, *, width=16, depth=1, degree=8, include_r0=False, scale_basis="linear"
):
    return ContactNet(
        width=width, depth=depth, dtype=torch.float64,
        contact_output="separation_ratio",
        time_features="shock_progress",
        chebyshev_degree=degree,
        time_input_mode="legacy",
        r0_input_mode="raw",
        include_r0_feature=include_r0,
        scale_basis=scale_basis,
        shock_progress_max=30.0,
    )


def _evaluate(net, case, closure, t, *, create_graph=False):
    r0 = torch.full_like(t, float(case.charge_radius_m))
    rs, ds = case.shock_tensors(t)
    with torch.enable_grad():
        return net(
            t.reshape(-1, 1), r0.reshape(-1, 1), rs.reshape(-1, 1), ds.reshape(-1, 1),
            closure, time_input=case.time_input, create_graph=create_graph,
        )


def test_separation_ratio_speed_matches_finite_difference():
    case = synthetic_case_for(0.05, case_id="r050", n_frames=21, n_radial=1600)
    closure = closure_from_precursor(
        case.precursor, like=torch.zeros(1, 1, dtype=torch.float64)
    )
    net = _separation_net(case)
    with torch.no_grad():
        # A tiny non-constant polynomial keeps R_c below R_s but makes dR_c/dt
        # non-zero, so the finite-difference check is meaningful.
        net.poly.weight.zero_()
        net.poly.bias.fill_(0.05)
        net.poly.weight[0, 0] = 0.02
        linears = [m for m in net.net if isinstance(m, torch.nn.Linear)]
        linears[-1].weight.zero_()
        linears[-1].bias.zero_()
    t = torch.linspace(float(case.t0), float(case.t_end), 9, dtype=torch.float64)[1:-1]
    fields = _evaluate(net, case, closure, t, create_graph=True)
    speed = fields.speed.detach().reshape(-1)
    assert bool(torch.isfinite(speed).all())
    assert float(speed.abs().max()) > 0.0
    h = 1.0e-8
    plus = _evaluate(net, case, closure, t + h).radius.detach().reshape(-1)
    minus = _evaluate(net, case, closure, t - h).radius.detach().reshape(-1)
    finite_difference = (plus - minus) / (2.0 * h)
    assert torch.allclose(speed, finite_difference, rtol=1.0e-4, atol=1.0e-2)


def test_separation_ratio_is_gauge_free_and_keeps_r0_out_of_the_mlp():
    case = synthetic_case_for(0.05, case_id="r050", n_frames=21, n_radial=1600)
    net = _separation_net(case)
    description = net.describe()
    assert description["contact_output"] == "separation_ratio"
    assert description["time_features"] == "shock_progress"
    assert description["include_r0_feature"] is False
    assert description["inputs"] == ["log(R_s/R0)"]
    assert description["geometry"] == "R_c = R_sep * exp(raw)"
    # The first layer has no R0 column at all: its input is the degree-8
    # Chebyshev basis only.
    assert net.net[0].in_features == 8


def _warm_trainer(tmp_path, *, include_r0=False, scale_basis="linear"):
    case = synthetic_case_for(0.05, case_id="r050", n_frames=21, n_radial=1600)
    config = TrainConfig(
        n_pde=8, n_ic=4, n_right=4, n_data=8, n_contact=12,
        loops=1, learning_rate=1.0e-3, log_every=0, checkpoint_every=0,
        validate_every=0, seed=11, validation_holdout_fraction=0.0,
        validation_data_points=0, validation_contact_points=0,
        training_mode="joint", contact_warm_start="interval_lower",
    )
    trainer = AlternatingTrainer(
        cases=[case],
        contact_net=_separation_net(
            case, include_r0=include_r0, scale_basis=scale_basis
        ),
        air_net=AirNet(width=8, depth=1),
        config=config, output_dir=tmp_path,
    )
    return trainer


def test_interval_lower_warm_start_fits_the_labels_and_still_trains(tmp_path):
    trainer = _warm_trainer(tmp_path)
    report = trainer.warm_start_contact_poly()
    assert report["method"] == "interval_lower"
    assert report["n_labels"] > 0
    assert np.isfinite(report["mean_violation_cells"])
    assert report["mean_violation_cells"] < 5.0
    assert float(trainer.contact_net.poly.weight.abs().sum()) > 0.0
    # The warm start zeroes the MLP output head; the ordinary interval hinge
    # still has a usable gradient and one joint step must succeed.
    record = trainer.step()
    assert record["contact_inner_steps"] == 1
    assert record["contact_loss"] >= 0.0


def test_interval_lower_warm_start_includes_the_identifiable_r0_column(tmp_path):
    trainer = _warm_trainer(tmp_path, include_r0=True)
    # The polynomial skip now sees [Chebyshev_8, R0]; the warm start must fit
    # the same feature width instead of failing on a shape mismatch.
    assert trainer.contact_net.poly.weight.shape == (1, 9)
    report = trainer.warm_start_contact_poly()
    assert report["method"] == "interval_lower"
    assert np.isfinite(report["mean_violation_cells"])
    assert report["mean_violation_cells"] < 5.0
    record = trainer.step()
    assert record["contact_inner_steps"] == 1


def test_tensor_scale_basis_warm_starts_with_x_dependent_r0_columns(tmp_path):
    trainer = _warm_trainer(
        tmp_path, include_r0=True, scale_basis="tensor"
    )
    net = trainer.contact_net
    # degree-8 Chebyshev plus its eight R0 * T_k(x) products.
    assert net.net[0].in_features == 16
    assert net.describe()["scale_basis"] == "tensor"
    assert net.poly.weight.shape == (1, 16)
    report = trainer.warm_start_contact_poly()
    assert report["method"] == "interval_lower"
    assert np.isfinite(report["mean_violation_cells"])
    assert report["mean_violation_cells"] < 5.0
    record = trainer.step()
    assert record["contact_inner_steps"] == 1


def test_sepcoord_config_resolves_to_the_gauge_free_form():
    from pathlib import Path

    from spherical_blast_pinn.config import load_config
    from spherical_blast_pinn.contact_air.cli import (
        _networks,
        _section,
        _train_config,
    )

    root = Path(__file__).resolve().parent.parent
    section = _section(load_config(
        root / "configs" / "contact_air" / "nonideal_pbxw115_sepcoord.yaml"
    ))
    contact, _air = _networks(section)
    config = _train_config(section, None)
    assert contact.contact_output == "separation_ratio"
    assert contact.time_features == "shock_progress"
    assert contact.include_r0_feature is False
    assert contact.shock_progress_max == pytest.approx(30.0)
    assert config.contact_warm_start == "interval_lower"
    assert config.contact_inner_steps == 1
