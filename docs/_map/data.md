# Contact-Air Case/Cache Report — PBXW-115 Cases

All paths absolute. Repo root: `F:\2-codex-coupled-handoff-pinn\NonIdealExplosivePINN`.

## 1. Case config schema keys (`contact_air:` section)

Top-level sections: `version`, `precursor`, `contact_interval`, `shock_detection`, `tolerances`, `cases`, `networks`, `sampling`, `training`, `validation`, `output_dir` (`configs/contact_air/base.yaml:14-134`).

### 1.1 `cases[]` entry keys
Parsed by `cli._case_specs` (`src/spherical_blast_pinn/contact_air/cli.py:117-125`) and `cli._make_case` (`cli.py:284-322`):
- `case_id` (str, must equal the source npz `metadata.case_id`; `cli.py:613-616`)
- `role` (`train` | `validation` | `test`; only `train` is selected for training, `cli.py:128-149`)
- `charge_radius_m` (float, must equal the source npz `charge_radius_m` to 1e-12; `cli.py:617-621`)
- `cache` (path, resolved against repo root, `cli.py:93-95`, `src/spherical_blast_pinn/config.py:118-123`)
- `synthetic` (bool; must be `false` for real caches, `cli.py:268-266`, `cli.py:251-265`)
- synthetic-only: `n_frames`, `n_radial`, `duration_s` (`cli.py:313-321`)

### 1.2 `precursor` (TNT JWL material)
`configs/contact_air/base.yaml:17-43`; dataclass `src/spherical_blast_pinn/contact_air/precursor.py:91-131`; parser `precursor.py:133-171`.
- `material_source`, `material_source_verified` (provenance; verified cannot stay "unverified_config_defaults", `precursor.py:119-131`)
- `epsilon_denominator_factor` (200.0), `shock_model` (`strong`|`exact`), `v_max`, `integration_limit`, `root_tolerance`
- `jwl`: `A`, `B`, `C` (null = closed from `p(V_cj)=p_CJ`, `precursor.py:383-392`), `R1`, `R2`, `omega`, `rho_tnt` (alias `rho0`, `precursor.py:52-60`)
- `detonation`: `velocity`, `cj_pressure`, `cj_density`
- `air`: `density`, `pressure`, `gamma`
- `epsilon_s` is rejected outright (`precursor.py:134-141`).
- Unrecognised keys are silently dropped (`from_mapping` only reads known keys) — a `product_model: miller` key does nothing until code is added.

### 1.3 Contact extraction (`contact_interval`)
`configs/contact_air/base.yaml:49-54`; `ContactLabelConfig` `src/spherical_blast_pinn/contact_air/data.py:74-130`; labeler `one_d.py:966`.
Keys: `pure_product_threshold`, `pure_air_threshold`, `min_pure_air_cells`, `event_search_window_s`, `geometry_tolerance_m`. Labels use actual cell boundaries, never the interval midpoint (`data.py:126-129`).

### 1.4 Shock extraction (`shock_detection`)
`configs/contact_air/base.yaml:60-70`; `ShockDetectionConfig` `one_d.py:1052-1086`; detector `one_d.py:1356`; event alignment `one_d.py:1491`.
Keys: `relative_prominence`, `absolute_prominence_pa_per_m`, `transition_cells`, `min_cells_from_contact`, `min_pressure_jump_fraction`, `require_ambient_outside`, `ambient_pressure_tolerance_fraction`, `geometry_tolerance_m`, `position_tolerance_m`, `smoothing` (only null accepted).

### 1.5 `tolerances`
`configs/contact_air/base.yaml:75-77`: `ambient_pressure_pa`, `ambient_density_kg_m3`. Diagnostics only, not the right BC.

### 1.6 Normalization
There is no normalization block. Scales are derived from the precursor dict (`data.py:373-447`) plus network input conventions: `networks.time_input` (`legacy`|`similarity`), `similarity_input_divisor`, `time_reference_s`, `r0_input_gate`, `contact_output` (`base.yaml:87-108`; consumed in `cli._networks` `cli.py:366-403` and `TimeInput` `src/spherical_blast_pinn/contact_air/models.py:60-90`).

### 1.7 Training/sampling/validation
`cli._train_config` `cli.py:406-462`:
- `sampling`: `n_pde`, `n_ic`, `n_right`, `n_data`, `n_contact` (totals split across cases, `trainer.py:415-425`)
- `training`: `loops`, `learning_rate`, `n_schedule`, `log_every`, `checkpoint_every`, `validate_every`, `seed`, `gradient_clip`, `contact_data_weight`, `contact_normalization`, `contact_loss_shape`, `contact_loss_beta`, `contact_smooth_l1_delta`, `contact_target`, `contact_point_scale`, `training_mode`, `pressure_data_loss`, `physics_terms`
- `validation`: `holdout_fraction`, `data_points`, `contact_points`
- `networks.contact`: `width`, `depth`, `time_features`, `chebyshev_degree`; `networks.air`: `width`, `depth`

## 2. Cache build flow

Command: `cli.command_build_cache` (`cli.py:592-639`), parser `cli.py:1007-1013`.

1. Config load and case lookup: `cli.py:593-608`.
2. Standard 1-D npz read: `cli.py:610` -> `one_d.read_standard_1d` (`one_d.py:601-882`). Accepts `<file>.npz` with `metadata` or a directory (`metadata.json` + `data.npz`) (`one_d.py:621-636`). Requires `format=spherical_blast_pinn.standard_1d_source`, `version=1` (`one_d.py:33-34,637-641`), `case_id`, `charge_radius_m`, explicit `units` per field (`one_d.py:642-649`, tables `one_d.py:102-122`), `absolute_pressure: true` (`one_d.py:650-654`), `coordinate=radial_r`, `velocity_component=radial_u`, `position_type` (`one_d.py:655-681`).
3. Identity checks: `source.case_id == --case` (`cli.py:613-616`), `source.charge_radius_m == --radius/config` (`cli.py:617-621`).
4. Precursor: `cli.py:622` -> `compute_precursor` (`precursor.py:368-651`); config built by `cli._precursor_config` (`cli.py:103-106`), which injects `charge_radius_m` into the section's `precursor` block.
5. `build_case` (`data.py:919-1050`): contact tables `data.py:937`; shock detection `data.py:938-943`; event alignment `data.py:945-953`; contact table `data.py:958-961`; shock trajectory `data.py:962-965`; initial geometry `data.py:966-970`; air observations `data.py:971-974` (only cells with `contact_up <= r <= R_s`, `data.py:736-856`); separation report `data.py:975-979`; `t_end` = end of the continuous `R_s` segment containing `t0` (`data.py:980-988`); rejects cases with no `D_s > c_inf` time in that segment (`data.py:992-1007`); records `source_payload` incl. thresholds and shock config (`data.py:1008-1032`).
6. `save_case` (`data.py:1053-1106`): metadata `format="spherical_blast_pinn.contact_air_case"`, **version 7** (`data.py:1055-1058`), `case=case.as_dict()`, `precursor=case.precursor` (`data.py:1063-1065`). Arrays (`np.savez`, `data.py:1077-1105`): `obs_time`, `obs_radius`, `obs_density`, `obs_velocity`, `obs_pressure`, `valid_density/velocity/pressure`, `obs_frame`, `contact_times/low/up/valid`, `contact_reference[_source]`, `shock_times/radius/valid`, `raw_times`.
7. Load gate: `load_case` requires version 7 (`data.py:1109-1187`, check `data.py:1117-1123`); boundary-only `load_prediction_case` same (`data.py:1189-1242`, check `data.py:1200-1204`).
8. Cache version constant: literal `7` at `data.py:1058`; only place it is accepted.

## 3. Where `t0/Rc0/Rs0` and scales live and are consumed

Stored:
- In cache metadata `precursor` dict: `t0`, `Rc0`, `Rs0`, `R_sep`, `epsilon_s`, `V_sep`, `p_sep`, `p_a_sep`, `u_c_sep`, `u_a_sep`, `rho_a_sep`, `e_a_sep`, `D_s_sep`, `jwl`, `detonation`, ... (`precursor.PrecursorResult.as_dict` `precursor.py:242-300`; written `data.py:1064-1065`).
- In `case` dict: `t0`, `initial.{Rc0,Rs0,Rs_data_at_t0,zeta_s0}`, `scales` (`data.py:562-591`).
- Reloaded into `InitialGeometry` (`data.py:1162-1171`) / `PredictionCaseData` (`data.py:1221-1225`).

Consumed:
- `TimeInput(t0, R_sep/u_a_sep, window=t_end-t0)` `data.py:421-424`; same for prediction `data.py:657-658`.
- `build_initial_geometry` `geometry.py:511-549` (fails if `Rc0 >= R_s_data(t0)`, `geometry.py:535-540`).
- Sampling t0 window/IC points `sampling.py:78-118,149-165`.
- Air IC at t0 uses `rho_scale/u_scale/p_scale` `losses.py:193-214`; interface loss compares `contact.pressure` to air p `losses.py:217-229`; contact IC target `precursor["Rc0"]` `losses.py:397-405`.
- Trainer: theta normalization `trainer.py:100`; `t0` contact input `trainer.py:612-615`; closure/scales dicts `trainer.py:402-409`; case signature includes precursor/t0/initial/shock/contact `trainer.py:1116-1148`.
- Predict: `closure_from_precursor` / `scales_from_precursor` `cli.py:844-846`; evaluate scales `cli.py:947-951`.
- Scale properties: `rho_scale/u_scale/p_scale/e_scale/length_scale/time_scale` `data.py:373-419`; `energy_density_scale` `data.py:427-430`; `scale_dict` `data.py:432-447`; residual scales `losses.py:132-137`.

## 4. Adding `r50_pbxw115_q0p1` and `r100_pbxw115_q0p1`

Verified source headers (read-only): both npz are SI (`units: m, s, kg/m^3, m/s, Pa`), `version=1`, 1002 frames, 50,000 cells, `case_id` exactly `r50_pbxw115_q0p1` / `r100_pbxw115_q0p1`, `charge_radius_m` 0.05 / 0.10. Frame times: 0 to 1.00000341 ms / 2.00003578 ms; dt min/max 19.5 ns/1.02 µs and 38.9 ns/2.04 µs.

### 4.1 Effective PBXW model parameters (verified against `docs/nonideal_replacement_plan.md` table 2.4)
`aluminized.MillerJWL` (`src/spherical_blast_pinn/contact_air/aluminized.py:37-89,199-216`) with:
```
A=372.9e9, B=5.412e9, R1=4.453, R2=1.102, omega=0.344,
E0=6.0e9, Q=1.0e9, a_per_us=0.02, m=0.68, n=0.185,
rho0=1792.0, rate_pressure_scale=1.0e11   # p in Mbar for the Miller rate
```
I ran `cj_state`/`outflow_state` with these values (Python 3.10): they reproduce the doc table exactly —
R0=0.05: V=4.7988, R_sep=0.08434 m, p_sep=41.996 MPa, u=5345.0 m/s, E=0.2293 GPa, lambda=0.088, t_out=9.98 µs;
R0=0.10: V=4.9105, R_sep=0.16997 m, p_sep=42.323 MPa, u=5365.7 m/s, E=0.2811 GPa, lambda=0.172, t_out=20.19 µs.
CJ: V=0.713983, p=18.1157 GPa, D=5945.16 m/s, u=1700.41, c=4244.75, rho=2509.9 (matches deck `G:\50-500\nonideal\50\R50_pbxw115_prod\R50.k:22-29`: `*EOS_JWL_AFTERBURN`, OPT=3, Q0=0.01, QA=0.02, QM=0.68, QN=0.185, CONM=1.0 — i.e. g-cm-us-Mbar).

Expected derived precursor with `epsilon_denominator_factor=200`, air 1.225 / 101320 / 1.4, strong-shock match:
```
R0=0.05: R_cj=0.044689  t_cj=7.517us  t_sep=17.496us  eps=0.3945us  t0=17.891us
         D_s=6414.0  u_a=5345.0  rho_a=7.35  e_a=14.2844 MJ/kg  Rc0=0.08644  Rs0=0.08687
         scales rho=7.35 u=5345.0 p=41.996 MPa L=0.08434 T=15.779us
R0=0.10: R_cj=0.089377  t_cj=15.034us t_sep=35.228us  eps=0.7919us  t0=36.019us
         D_s=6438.9  u_a=5365.7  rho_a=7.35  e_a=14.3956 MJ/kg  Rc0=0.17422  Rs0=0.17507
         scales rho=7.35 u=5365.7 p=42.323 MPa L=0.16997 T=31.677us
```
Use these as acceptance numbers for the new precursor. `aluminized.PBXW115` is the paper-nominal model (Q=6 GPa, a=0.028, 1e9 scale) and must not be used (doc 2.2). The module's hardcoded `AIR_PRESSURE=101325` does not enter the strong-shock match (only density/gamma do, `aluminized.py:163-167`); config air pressure 101320 is unaffected.

### 4.2 New config file (e.g. `configs/contact_air/nonideal_pbxw115.yaml`)
```yaml
inherits: base.yaml
contact_air:
  precursor:
    material_source: "PBXW-115 deck R50_pbxw115_prod/R50.k, Q0_eff=1 GPa, QA_eff=0.02 Mbar"
    material_source_verified: false
    epsilon_denominator_factor: 200.0
    shock_model: strong
    jwl: {A: 3.729e11, B: 5.412e9, C: null, R1: 4.453, R2: 1.102, omega: 0.344, rho_tnt: 1792.0}
    detonation: {velocity: 5945.16, cj_pressure: 1.81157e10, cj_density: 2509.9}
    air: {density: 1.225, pressure: 101320.0, gamma: 1.4}
    product_model: miller            # new key, needs code support
    afterburn: {Q0_pa: 1.0e9, QA_per_us: 0.02, QM: 0.68, QN: 0.185, rate_pressure_scale_pa: 1.0e11}
  contact_interval:
    event_search_window_s: 5.0e-5   # same convention as split_train_r50_500_fullframes.yaml:24-26
  cases:
    - {case_id: r50_pbxw115_q0p1,  role: train, charge_radius_m: 0.050, cache: outputs/nonideal/cache/r50_pbxw115_q0p1.npz,  synthetic: false}
    - {case_id: r100_pbxw115_q0p1, role: test,  charge_radius_m: 0.100, cache: outputs/nonideal/cache/r100_pbxw115_q0p1.npz, synthetic: false}
  output_dir: outputs/contact_air_pbxw115
  networks: {contact_output: bounded_rs, time_input: similarity, similarity_input_divisor: 64.0}
  sampling: {n_pde: 2048, n_ic: 512, n_right: 512, n_data: 512, n_contact: 512}
  training: {loops: 6600, n_schedule: 3300, training_mode: joint, contact_normalization: charge_radius,
             contact_loss_shape: quadratic, contact_data_weight: 1.0, pressure_data_loss: log, physics_terms: full}
  validation: {holdout_fraction: 0.0, data_points: 0, contact_points: 0}
```
(`role: test` keeps R100 out of training for the zero-shot plan; use `train` for both if joint multi-radius training is wanted. `_select_specs` filters to `role: train` only, `cli.py:128-149`.)

### 4.3 Build caches (run for each; `--case` must equal the npz `case_id`)
```
python -m spherical_blast_pinn.contact_air.cli build-cache \
  --config configs/contact_air/nonideal_pbxw115.yaml --case r50_pbxw115_q0p1 --radius 0.05 \
  --role train --source G:/50-500/nonideal/50/r50_pbxw115_q0p1.npz \
  --out outputs/nonideal/cache/r50_pbxw115_q0p1.npz

python -m spherical_blast_pinn.contact_air.cli build-cache \
  --config configs/contact_air/nonideal_pbxw115.yaml --case r100_pbxw115_q0p1 --radius 0.10 \
  --role test --source G:/50-500/nonideal/100/r100_pbxw115_q0p1.npz \
  --out outputs/nonideal/cache/r100_pbxw115_q0p1.npz
```
Then `precheck --case ... --all` to inspect `t0/t_end`, `initial_compatibility`, `separation`, `observations` (`cli.py:500-589`).

Notes:
- `build-cache` does not take `t_end`; the end is the last frame of the continuous `R_s` segment containing `t0` (`data.py:980-988`). R50 -> ~1.000003 ms, R100 -> ~2.000036 ms.
- The cache build reads the whole 3.2 GB npz and runs 1002-frame contact/shock/observation extraction; expect several GB RAM and minutes. Stored observations are only the shocked air layer `contact_up <= r <= R_s` (`data.py:736-856`), so the cache is much smaller than the source.
- The build is sensitive to `event_search_window_s`: with t0 ~ 18/36 µs and dense early frames (dt ~ 20 ns), a 10 µs window still spans many frames; 5e-5 matches the existing split and is the safe choice. Record whatever is used in the cache; changing it later invalidates the cache semantics.

## 5. Minimal code/config changes + version migration

The current pipeline is TNT-JWL-only: the closure is `p(V)` (`models.py:119-136`, used at `models.py:344-345`), the precursor is the JWL isentrope (`precursor.py:368-651`), and the cache stores version 7. The PBXW effective model requires:

1. `src/spherical_blast_pinn/contact_air/precursor.py`
   - `PrecursorConfig` (`precursor.py:91-131`) + `from_mapping` (`precursor.py:133-171`): add `product_model` (`jwl_isentrope`|`miller`) and an `afterburn` block (`Q0`, `QA`, `QM`, `QN`, `rate_pressure_scale`). Unknown keys are currently dropped silently, so this is mandatory.
   - `compute_precursor` (`precursor.py:368`): add a Miller branch that builds `aluminized.MillerJWL` and calls `outflow_state` instead of the `_release_velocity` root solve; set `V_sep`, `p_sep`, `u_c_sep`, `R_sep`, `t_sep = t_cj + outflow.time`, `epsilon`, `t0`, `Rc0`, `Rs0` exactly as `precursor.py:441-490`; keep `air_hugoniot` for `D_s/u_a/rho_a/e_a`.
   - `PrecursorResult` (`precursor.py:172-240`) + `as_dict` (`precursor.py:242-300`): add `product_model`, `Q0`, `QA`, `QM`, `QN`, `lam_sep`, `E_sep`; define what `C` is for Miller (unused; keep `None` or 0.0 consistently so the cache comparison is stable).
   - Determinism matters: `cli._check_cached_case` (`cli.py:268-282`) recomputes the precursor and requires `t0/R_sep/Rc0/Rs0` equal to 1e-12; `outflow_state` has fixed `rtol/atol/max_step` (`aluminized.py:136-181`), so it qualifies.
2. `src/spherical_blast_pinn/contact_air/models.py`
   - `JWLClosure` (`models.py:119-136`) -> `MillerClosure` with `pressure(V,E,lam)` and `rate(p,lam)`; `closure_from_precursor` (`models.py:582-593`) selects the model and passes `Q0/QA/QM/QN/rate scale`.
   - `ContactNet.forward` (`models.py:344-345`) currently does `V = V_sep*(R_c/R_sep)^3; p = closure.pressure(V)`. For `p(V,E,lambda)` it must integrate `dlambda/dt` and `dE/dt = -p dV/dt` along the predicted `R_c(t)` (the `dR_c/dt` autograd graph already exists at `models.py:318-343`); either integrate per point from `t0` with a fixed-step scheme inside `forward`, or output the state as extra fields and integrate where `t` is ordered. A precomputed `p_c(V,lambda,E)` table is the doc's alternative (doc 2.5).
3. `src/spherical_blast_pinn/contact_air/data.py`
   - `p_c_at_t0` / `_jwl_pressure_numpy` (`data.py:409-415`, `data.py:708-713`) must use the Miller `p(V,E,lambda)` (or simply return `precursor["p_c_t0"]` for the Miller model, since the precursor already computes it); otherwise `initial_compatibility` (`data.py:449-481`) reports a TNT-closure pressure.
   - Cache version bump 7 -> 8: `data.py:1058`; accept 8 in `load_case` (`data.py:1117`), `load_prediction_case` (`data.py:1200`), and update the messages; update `tests/test_contact_air_regressions.py:313` which matches `"version 7"`. No array-layout migration is needed (the arrays are unchanged); the version gate exists so a TNT-closure cache cannot be silently trained with the Miller closure. Existing TNT caches (`outputs/fullframes/cache/*.npz`) then require rebuild or a separate code path.
   - Record the model in `source_payload` (`data.py:1008-1032`) for provenance.
4. `src/spherical_blast_pinn/contact_air/cli.py`
   - Shared-physics comparison: add `product_model` to `_SHARED_PRECURSOR_SCALARS` (`cli.py:154-158`) and `"afterburn"` to the compared blocks (`cli.py:188-200`), otherwise a cache/checkpoint from a different product model compares as "matching".
   - Checkpoint format version 5 -> 6 in `_load_checkpoint` (`cli.py:766-775`); prediction npz format 2 -> 3 optional (`cli.py:864-867`).
5. `src/spherical_blast_pinn/contact_air/trainer.py`
   - Checkpoint version 5 -> 6 at `trainer.py:1259` and the load gate `trainer.py:1298-1303`.
   - Add the closure model to `ContactNet.describe` or the checkpoint physics comparison so a checkpoint trained under one closure cannot be resumed/predicted under the other (currently `describe()` `models.py:354-376` does not mention the closure).
6. `src/spherical_blast_pinn/contact_air/aluminized.py`
   - Add an explicit effective constant (do not repurpose `PBXW115`), e.g. `PBXW115_EFFECTIVE = MillerJWL(..., Q=1.0e9, a_per_us=0.02, rate_pressure_scale=1.0e11)`; add a test in `tests/test_contact_air_aluminized.py` asserting the doc table values (R_sep 0.08434/0.16997, p_sep 41.996/42.323 MPa).
7. `src/spherical_blast_pinn/contact_air/losses.py`
   - No formula change: interface (`losses.py:217-229`) and contact IC (`losses.py:397-405`) consume `ContactFields.pressure` and `precursor["Rc0"]`; they follow automatically once the closure returns the Miller pressure.

Acceptance checks after the change: `precheck` must show `t0=17.891/36.019 µs`, `Rc0=0.08644/0.17422`, `Rs0=0.08687/0.17507`, and the cache build must pass `build_initial_geometry` (`Rc0 < R_s_data(t0)`, `geometry.py:535-540`) and the supersonic check (`data.py:992-1007`); otherwise the effective model and the data clock are inconsistent and the build fails explicitly rather than silently.