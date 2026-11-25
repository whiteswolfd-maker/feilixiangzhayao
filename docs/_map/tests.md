# Test audit: TNT precursor/JWL, cache/checkpoint versions, PBXW-115 impact

All paths absolute. Root: `F:\2-codex-coupled-handoff-pinn\NonIdealExplosivePINN`.

## 1. TNT material values and hard-coded precursor/normalization numbers

**Where the TNT values actually live (outside `tests\`)**
- `F:\2-codex-coupled-handoff-pinn\NonIdealExplosivePINN\src\spherical_blast_pinn\contact_air\testing.py:15-33` — `DEFAULT_PRECURSOR`: TNT JWL `A=3.7120e11`, `B=3.7471e9`, `C=null`, `R1=4.15`, `R2=0.95`, `omega=0.30`, `rho_tnt=1630`, plus `D_CJ=6930`, `p_CJ=2.1e10`, `rho_CJ=2200`. Every `default_precursor`/`synthetic_case_for` test inherits these.
- `F:\2-codex-coupled-handoff-pinn\NonIdealExplosivePINN\configs\contact_air\base.yaml:28-39` — duplicate TNT JWL/detonation block; `F:\2-codex-coupled-handoff-pinn\NonIdealExplosivePINN\configs\contact_air\smoke.yaml:5-16` inherits it and names the only case `tnt_50mm`.
- `F:\2-codex-coupled-handoff-pinn\NonIdealExplosivePINN\src\spherical_blast_pinn\contact_air\precursor.py:303,386,395,408,441,490` — isentropic `_p(V)` branch and `p_c_t0`.

**Tests that pin TNT values or TNT-derived numbers**
- `F:\2-codex-coupled-handoff-pinn\NonIdealExplosivePINN\tests\test_contact_air_precursor.py:16,19-23,27,40,55,63,76,87,111` — uses `DEFAULT_PRECURSOR` directly; assertions at `:28` (`V_cj < V_sep`), `:32` (`R_sep > 0.05`), `:33` (`t0 > t_sep`), `:41-51` (epsilon/t0/Rc0/Rs0 formulas), `:69-72`, `:82`.
- `F:\2-codex-coupled-handoff-pinn\NonIdealExplosivePINN\tests\test_contact_air_cli.py:19,25,28` — precheck on `tnt_50mm` asserts `V_sep_above_V_cj` and `epsilon_formula.startswith("R_sep /")`.
- `F:\2-codex-coupled-handoff-pinn\NonIdealExplosivePINN\tests\test_contact_air_reference_audit.py:38,42-44,290` — TNT density `1630.0` used for charge mass/scaled distance.
- `F:\2-codex-coupled-handoff-pinn\NonIdealExplosivePINN\tests\test_contact_air_contract.py:34` — product density `1630.0` in the contract frame.
- `F:\2-codex-coupled-handoff-pinn\NonIdealExplosivePINN\tests\test_contact_air_d3plot_import.py:54,72,84,138` — `1.63e-9 g/cm^3` / `1.63e3 kg/m^3` TNT-density fixture.
- `F:\2-codex-coupled-handoff-pinn\NonIdealExplosivePINN\tests\test_contact_air_aluminized.py:18-26` — PBXW-115 CJ values hard-coded (`V=0.713983`, `p=18.116 GPa`, `rho=2509.9`, `u=1700.4`, `c=4244.8`, `D=5945.2`); `:42-46` clones `PBXW115` with `rate_pressure_scale=1e6`.

**Hard-coded `t0` / `R_sep` / geometry fixtures**
- `F:\2-codex-coupled-handoff-pinn\NonIdealExplosivePINN\tests\test_contact_air_geometry.py:119,123,133,138` — `t0`, `Rc0`, `Rs0`, `R_sep=0.1`.
- `F:\2-codex-coupled-handoff-pinn\NonIdealExplosivePINN\tests\test_contact_air_data.py:172-173` — cache round-trip equality on `t0`/`t_end`.
- `F:\2-codex-coupled-handoff-pinn\NonIdealExplosivePINN\tests\test_contact_air_one_d.py:199,225,243-250` — event alignment relative to `precursor.t0`.
- `F:\2-codex-coupled-handoff-pinn\NonIdealExplosivePINN\tests\test_contact_air_regressions.py:169,207,264,436` — `case.t0`, `Rs_data_at_t0`, comment that `R_sep/t0/Rc0/Rs0` vary with radius.
- `F:\2-codex-coupled-handoff-pinn\NonIdealExplosivePINN\tests\test_contact_air_time_scaling.py:100-103,235-276` — `time_input.origin == case.t0`, per-case `t0` controls.
- `F:\2-codex-coupled-handoff-pinn\NonIdealExplosivePINN\tests\test_contact_air_training.py:411`; `F:\2-codex-coupled-handoff-pinn\NonIdealExplosivePINN\tests\test_contact_air_training_diagnostics.py:74-92`; `F:\2-codex-coupled-handoff-pinn\NonIdealExplosivePINN\tests\test_contact_air_r0_gate.py:87,109,121,228-230` — IC/gate checks anchored at `case.t0`.

**Hard-coded normalization scales**
- `F:\2-codex-coupled-handoff-pinn\NonIdealExplosivePINN\tests\test_contact_air_contact_normalization.py:20-28,59,101,120` — `length_scale=0.1` = 50 mm `R_sep`; fallback cell `R0/500`.
- `F:\2-codex-coupled-handoff-pinn\NonIdealExplosivePINN\tests\test_contact_air_contact_point.py:26,66-72` — same `R_sep=0.1` point loss normalization.
- `F:\2-codex-coupled-handoff-pinn\NonIdealExplosivePINN\tests\test_contact_air_time_scaling.py:110-127,149-160,163-187,190-232,247,263-264` — `similarity_input_divisor=64.0`, explicit `TimeInput` scales.
- `F:\2-codex-coupled-handoff-pinn\NonIdealExplosivePINN\tests\test_contact_air_cli.py:151`; `F:\2-codex-coupled-handoff-pinn\NonIdealExplosivePINN\tests\test_contact_air_training.py:25,41,413`; `F:\2-codex-coupled-handoff-pinn\NonIdealExplosivePINN\tests\test_contact_air_r0_gate.py:57,91,125,167,225` — assert divisor `64.0`.
- `F:\2-codex-coupled-handoff-pinn\NonIdealExplosivePINN\tests\test_contact_air_regressions.py:289-301` — energy residual scale from `case.p_scale/(gamma-1)`; `:556-562` — `p_c_at_t0` vs `p_scale`.
- `F:\2-codex-coupled-handoff-pinn\NonIdealExplosivePINN\tests\test_contact_air_data.py:320-322`; `F:\2-codex-coupled-handoff-pinn\NonIdealExplosivePINN\tests\test_contact_air_r0_gate.py:251-254` — `rho_scale`/`u_scale`/`p_scale` used as the loss normalizers.

## 2. Cache / checkpoint version constants and checks

- **Cache**: `F:\2-codex-coupled-handoff-pinn\NonIdealExplosivePINN\src\spherical_blast_pinn\contact_air\data.py:1056-1058` writes format `spherical_blast_pinn.contact_air_case`, version `7`; rejection checks at `:1117-1123` (`load_case`) and `:1200-1204` (`load_prediction_case`); rebuild rationale at `:1069-1075`.
- **Standard 1-D source**: `F:\2-codex-coupled-handoff-pinn\NonIdealExplosivePINN\src\spherical_blast_pinn\contact_air\one_d.py:33-34` (`STANDARD_FORMAT`, `STANDARD_VERSION = 1`); check `:633-637`; writes `:883-884`, `:943-944`.
- **Checkpoint**: `F:\2-codex-coupled-handoff-pinn\NonIdealExplosivePINN\src\spherical_blast_pinn\contact_air\trainer.py:1257-1259` writes `spherical_blast_pinn.contact_air_checkpoint` version `5`; rejection `:1296-1303`. Duplicate guard in `F:\2-codex-coupled-handoff-pinn\NonIdealExplosivePINN\src\spherical_blast_pinn\contact_air\cli.py:766-775`.
- **Prediction NPZ**: `F:\2-codex-coupled-handoff-pinn\NonIdealExplosivePINN\src\spherical_blast_pinn\contact_air\cli.py:864-866` writes format `spherical_blast_pinn.contact_air_prediction`, version `2`; no reader-side version check (evaluate at `cli.py:910` reads fields directly).
- **Only test pinning a cache version**: `F:\2-codex-coupled-handoff-pinn\NonIdealExplosivePINN\tests\test_contact_air_regressions.py:307-314` writes metadata version `6` and requires the error text to match `"version 7"`. This breaks on any cache bump to 8.
- **Tests writing standard-source version 1**: `F:\2-codex-coupled-handoff-pinn\NonIdealExplosivePINN\tests\test_contact_air_data.py:90-94` (missing-units case), `F:\2-codex-coupled-handoff-pinn\NonIdealExplosivePINN\tests\test_contact_air_extraction_bridge.py:76-93` (missing-units case). No test asserts wrong-standard-version rejection.
- **No test pins checkpoint version 5.** Version-adjacent payload-schema tests: `F:\2-codex-coupled-handoff-pinn\NonIdealExplosivePINN\tests\test_contact_air_training.py:391-399` (legacy `time_reference`), `:405-424` (similarity metadata), `:427-447` (missing describe fields), `:501-510`, `:548-556` (raw clock), `:559-569` (legacy weight); `F:\2-codex-coupled-handoff-pinn\NonIdealExplosivePINN\tests\test_contact_air_r0_gate.py:196-208,280-289,316-324`; `F:\2-codex-coupled-handoff-pinn\NonIdealExplosivePINN\tests\test_contact_air_cli.py:154-165`.
- **Unrelated report-schema versions** (do not bump with cache/checkpoint): `F:\2-codex-coupled-handoff-pinn\NonIdealExplosivePINN\tests\test_contact_air_diagnostic_summary.py:62-63,145,174,190,229` (`version/metric_version 3`), `F:\2-codex-coupled-handoff-pinn\NonIdealExplosivePINN\tests\test_contact_air_pair_summary.py:104-106,133-135` and `F:\2-codex-coupled-handoff-pinn\NonIdealExplosivePINN\tests\test_contact_air_adam_direction.py:176-178,207-209` (`version 1`).

## 3. Tests that need a PBXW-115 variant or a version bump

- **Only existing PBXW-115 coverage**: `F:\2-codex-coupled-handoff-pinn\NonIdealExplosivePINN\tests\test_contact_air_aluminized.py:16-46` (CJ self-consistency, outflow, rate-pressure scale). Nothing connects `PBXW115`/`MillerJWL` to `PrecursorConfig`, `JWLClosure`, cache, or training; a PBXW precursor/closure/cache test suite must be added.
- **TNT-fixture-bound suites that need a PBXW parameterization or parallel fixture** (all go through `default_precursor`/`synthetic_case_for`):
  `F:\2-codex-coupled-handoff-pinn\NonIdealExplosivePINN\tests\test_contact_air_precursor.py` (whole file), `...\test_contact_air_cli.py:16-28`, `...\test_contact_air_pipeline.py:71-158`, `...\test_contact_air_extraction_bridge.py:43-73`, `...\test_contact_air_regressions.py:91,328-350,415-448,556-571`, `...\test_contact_air_geometry.py:88-112`, `...\test_contact_air_mapping.py:64-126`, `...\test_contact_air_time_scaling.py:22-26,169-180,301-330`, `...\test_contact_air_r0_gate.py:35-39,218-313`, `...\test_contact_air_data.py:167-348`, `...\test_contact_air_training.py` (whole file), `...\test_contact_air_training_diagnostics.py`, `...\test_contact_air_adam_direction.py:14,33-39`, `...\test_contact_air_contact_fullcontact_pair.py:14,33-39`, `...\test_contact_air_contact_point.py:22,107`, `...\test_contact_air_sampling_index.py:10,174-180`, `...\test_contact_objective_ablation.py:12,31-37`, `...\test_contact_air_one_d.py:229-300`.
- **Cache bump to 8**: `F:\2-codex-coupled-handoff-pinn\NonIdealExplosivePINN\tests\test_contact_air_regressions.py:307-314` fails on the literal `"version 7"`; `load_case`/`load_prediction_case` round-trip tests (`test_contact_air_data.py:167-200`, `test_contact_air_contact_point.py:106-129`) adapt automatically.
- **Checkpoint bump to 6**: no test hard-codes `5`, but payload-mutating tests must match any new required metadata: `F:\2-codex-coupled-handoff-pinn\NonIdealExplosivePINN\tests\test_contact_air_training.py:391-447,501-510,559-569`, `F:\2-codex-coupled-handoff-pinn\NonIdealExplosivePINN\tests\test_contact_air_regressions.py:415-447`, `F:\2-codex-coupled-handoff-pinn\NonIdealExplosivePINN\tests\test_contact_air_pipeline.py:102-115`.
- **`p(V) -> p(V,E,lambda)` signature change**: `ContactFields` mocks/stubs that only supply `pressure` + `relative_volume` and a 5-arg forward will break:
  `F:\2-codex-coupled-handoff-pinn\NonIdealExplosivePINN\tests\test_contact_air_regressions.py:65-71,74-87,186-193`; `...\test_contact_air_data.py:223-229,241-247,289-296,330-337`; `...\test_contact_air_contact_point.py:52-58`; `...\test_contact_air_contact_normalization.py:45-51`. Closure-consuming trainer/forward tests: `...\test_contact_air_training.py:161-175,200-208`; `...\test_contact_air_r0_gate.py:296-302`; `...\test_contact_air_time_scaling.py:22-26,169-180,301-319`; `...\test_contact_air_geometry.py:89-107`; `...\test_contact_air_mapping.py:64-90`.

## 4. Tests asserting the `p_c(V)` isentropic closure or its shape

- **None directly.** No test imports `JWLClosure` (`F:\2-codex-coupled-handoff-pinn\NonIdealExplosivePINN\src\spherical_blast_pinn\contact_air\models.py:118-134`) or calls `closure.pressure`/checks monotonic p(V). Only `closure_from_precursor` is used as an opaque argument.
- Indirect coverage:
  - `F:\2-codex-coupled-handoff-pinn\NonIdealExplosivePINN\tests\test_contact_air_precursor.py:26-36` asserts the release branch is physical (`V_cj < V_sep`, `p_sep > ambient`, `all(checks)`); `:39-51` asserts `t0 = t_sep + epsilon`, `Rc0`, `Rs0` from `R_sep`; `:75-83` asserts supplied `C` reproduces `V_sep`. This exercises `precursor._p` at `precursor.py:303,408,441,490`, not `JWLClosure`.
  - `F:\2-codex-coupled-handoff-pinn\NonIdealExplosivePINN\tests\test_contact_air_cli.py:25` asserts `V_sep_above_V_cj`.
  - `F:\2-codex-coupled-handoff-pinn\NonIdealExplosivePINN\tests\test_contact_air_regressions.py:556-562` asserts the reported `p_c_at_t0` vs `p_scale` relative difference from `precursor.initial_pressure_compatibility`.
  - ContactNet's closure pressure is only checked for finiteness/domain or path consistency: `F:\2-codex-coupled-handoff-pinn\NonIdealExplosivePINN\tests\test_contact_air_time_scaling.py:301-330` (finite radius/raw, `R0 < Rc < Rs`), `F:\2-codex-coupled-handoff-pinn\NonIdealExplosivePINN\tests\test_contact_air_r0_gate.py:53-118` (forward vs manual path), `F:\2-codex-coupled-handoff-pinn\NonIdealExplosivePINN\tests\test_contact_air_mapping.py:64-90` (contact speed product rule). No shape/derivative assertion on `p(V)`.

**Doc cross-reference**: `F:\2-codex-coupled-handoff-pinn\NonIdealExplosivePINN\docs\nonideal_replacement_plan.md:270,379` states `JWLClosure` is still TNT `p(V)` and non-isentropic PBXW needs `p(V,E,lambda)`; current tests contain no guard for that replacement.