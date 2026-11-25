# Report

## 1. Public API

### `F:\2-codex-coupled-handoff-pinn\NonIdealExplosivePINN\src\spherical_blast_pinn\contact_air\precursor.py`

| Symbol | Location | Signature / fields |
|---|---|---|
| `PrecursorError` | :29 | `class PrecursorError(RuntimeError)` |
| `JWLParameters` (frozen) | :33-61 | `A: float, B: float, C: float \| None, R1: float, R2: float, omega: float, rho_tnt: float`; `__post_init__` :43; `from_mapping(cls, payload: Mapping[str, Any]) -> JWLParameters` :51 |
| `AirState` (frozen) | :64-74 | `density: float, pressure: float, gamma: float` |
| `DetonationState` (frozen) | :77-87 | `velocity: float, cj_pressure: float, cj_density: float` |
| `PrecursorConfig` (frozen) | :90-166 | `charge_radius_m: float, detonation: DetonationState, jwl: JWLParameters, air: AirState, epsilon_denominator_factor: float = 200.0, shock_model: str = "strong", v_max: float = 100.0, integration_limit: int = 200, root_tolerance: float = 1.0e-12, material_source: str = "unverified_config_defaults", material_source_verified: bool = False`; `from_mapping` :132; rejects `epsilon_s` :134-139; validates verified-source label :123-130 |
| `PrecursorResult` (mutable dataclass) | :169-300 | fields :171-200 (`config, V_cj, V_sep, C, c_source, u_cj, c_cj, p_cj, p_sep, p_c_t0, initial_pressure_compatibility, u_c_sep, u_a_sep, rho_a_sep, e_a_sep, D_s_sep, R_cj, R_sep, t_cj, t_surface_ref, t_sep, epsilon_s, t0, Rc0, Rs0, shock_model, checks, provenance, notes, clock`); properties :202-240 (`charge_radius, epsilon, air_density, air_pressure, gamma_air, rho_scale, u_scale, p_scale, e_scale, length_scale`); `as_dict()` :242-300 |
| `air_hugoniot` | :340 | `(pressure: float, air: AirState, model: str) -> tuple[float, float, float, float]` returning `(D_s, u_2, rho_2, e_2)` |
| `compute_precursor` | :368 | `(config: PrecursorConfig) -> PrecursorResult` |
| `compare_shock_models` | :653 | `(config: PrecursorConfig) -> dict[str, Any]` (runs strong and exact, returns both `as_dict()` plus relative differences) |
| `__all__` | :695-705 | the above public names |

Private helpers: `_p` :303, `_dp_dV` :311, `_sound_speed` :319, `_release_velocity` :326.

Caveat: `PrecursorResult.p_scale` :230-232 returns `self.p_a_sep`, but `p_a_sep` is not a field or property (only the dict key at :278). Calling `.p_scale` on the result object raises `AttributeError`. All current consumers use `CaseData.p_scale` or `as_dict()`, so the bug is latent.

### `F:\2-codex-coupled-handoff-pinn\NonIdealExplosivePINN\src\spherical_blast_pinn\contact_air\aluminized.py`

| Symbol | Location | Signature / fields |
|---|---|---|
| module constants | :31-33 | `AIR_DENSITY=1.225`, `AIR_GAMMA=1.4`, `AIR_PRESSURE=101325.0` |
| `MillerJWL` (frozen) | :36-89 | `A, B, R1, R2, omega, E0, Q, a_per_us, m, n, rho0, rate_pressure_scale=1.0e6`; `pressure(V: float, E: float, lam: float) -> float` :62; `dp_dV(V, E, lam) -> float` :69 (frozen composition); `sound_speed(V, E, lam) -> float` :81; `rate(p: float, lam: float) -> float` :85 (returns 1/s) |
| `CJState` (frozen) | :92-99 | `V, pressure, density, velocity, sound_speed, detonation_velocity` |
| `OutflowState` (frozen) | :102-110 | `V, radius, pressure, velocity, total_energy, lam, time` |
| `cj_state` | :113 | `(model: MillerJWL) -> CJState` |
| `outflow_state` | :136 | `(model: MillerJWL, charge_radius: float, *, v_max: float = 60.0, rtol: float = 1.0e-9, atol: tuple[float,float,float,float] = (1.0e-7, 1.0e-3, 1.0e-11, 1.0e-14)) -> OutflowState` |
| `PBXW115` | :199-216 | nominal preset `A=372.9e9, B=5.412e9, R1=4.453, R2=1.102, omega=0.344, E0=6.0e9, Q=6.0e9, a_per_us=0.028, m=0.68, n=0.185, rho0=1792.0, rate_pressure_scale=1.0e9` |
| `_main` | :219 | prints CJ and outflow at d0=20/40 cm |

`aluminized.py` has no production consumer: only `tests\test_contact_air_aluminized.py:9-13` imports it and `docs\nonideal_replacement_plan.md` references it.

## 2. How the precursor values are computed

### `precursor.py` pipeline (all in `compute_precursor` :368-650)

- `V_cj = rho_tnt / cj_density`, required in `(0,1)` :375-380 (dimensionless relative volume).
- `C`: if `jwl.C is None`, closed from CJ pressure :381-386, `C = (p_CJ - A e^{-R1 V_cj} - B e^{-R2 V_cj}) * V_cj^{1+omega}`; else supplied :387-389. Positivity enforced :390-394. `p_cj` recomputed and checked against `detonation.cj_pressure` to 1e-6 relative :395-400.
- `u_cj = D * (1 - rho_tnt/rho_cj)` :402-404 (mass jump); `c_cj = _sound_speed(V_cj)` :405, with `c^2 = -V^2 (dp/dV)/rho_tnt` :319-323.
- Release branch: `u(V) = u_cj + integral_{V_cj}^{V} c(eta)/eta d eta` via `_release_velocity` :326-337 (`quad`, eps 1e-10).
- `V_sep`: root of `u_release(V) = u_air(p(V))` using `air_hugoniot`; bracket scan over 400 points on `[V_cj(1+1e-9), v_max]` :414-429, then `brentq` :433-440.
- `p_sep = _p(V_sep)` :441; `u_c_sep` :442; air separation state from `air_hugoniot(p_sep, air, shock_model)` :443.
- Air Hugoniot :340-365. Strong: `D_s = sqrt((gamma+1)p2/(2 rho1))`, `u2 = sqrt(2 p2/((gamma+1)rho1))`, `rho2 = rho1(gamma+1)/(gamma-1)` :350-353. Exact: :354-358. `e2 = p2/((gamma-1)rho2)` :364.
- `R_cj = R0 V_cj^(1/3)` :450; `R_sep = R0 V_sep^(1/3)` :451; `t_cj = R_cj/D` :452; `t_surface_ref = R0/D` :453 (separate reference only).
- `t_sep = t_cj + integral_{R_cj}^{R_sep} dR / u_c(V(R))`, `V=(R/R0)^3`, single `quad` :455-474.
- `epsilon = R_sep / (epsilon_denominator_factor * (D_s - u_c_sep))` :475-485; `t0 = t_sep + epsilon` :486; `Rc0 = R_sep + u_c_sep*epsilon` :487; `Rs0 = R_sep + D_s*epsilon` :488.
- `V_c0 = V_sep (Rc0/R_sep)^3` :489; `p_c_t0 = _p(V_c0)` :490; compatibility report :491-507.
- `clock` :508-539 records `t_cj=R_cj/D` as an unverified uniform-CJ approximation and `t_surface_ref` as not the model origin.
- 12 consistency checks :541-559; `provenance` :561-601; `notes` :602-618.
- Normalization scales are not separate calculations: `rho_scale=rho_a_sep`, `u_scale=u_a_sep`, `p_scale=p_sep` (serialized as `p_a_sep` :278), `e_scale=e_a_sep`, `length_scale=R_sep` :222-240. `CaseData.time_scale = R_sep/u_a_sep` (`data.py:418-419`), `energy_density_scale = p_scale/(gamma-1) + 0.5 rho_scale u_scale^2` (`data.py:427-430`).
- `p_a_sep` exists only as a serialized alias of `p_sep` (`precursor.py:278`); downstream reads the dict key (`data.py:383,646`, `models.py:601`).

### `aluminized.py` pipeline

- CJ: solve `p(V,E0,0) + (1-V) dp/dV(V,E0,0) = 0` by `brentq` on `(0.2, 1-1e-9)` :116-121; `p`, `c` at the root :122-123; `D = sqrt(-dp_dV/rho0)` :124; `u = D(1-V)` :125; `rho = rho0/V` :129. CJ consistency `D-u-c=0` is checked only in the test (`tests\test_contact_air_aluminized.py:24-26`), not in code.
- Outflow: `solve_ivp` in `V` from `V_cj` to `v_max`, state `[u, E, lambda, t]`, rhs `[c/V, -p, rate(p,lambda)*dt_dV, dt_dV]`, `dt_dV = R0/(3 u V^(2/3))` :151-161. Event: `u - sqrt(2p/((gamma_a+1)rho_a))` with terminal/direction=+1 :163-170 (strong shock only, hardcoded `AIR_*`).
- Separation state: first event crossing :182-184; `radius = R0 V^(1/3)` :190; `pressure = model.pressure(V,E,lam)` :191; `total_energy = E + lam*Q` :193; `time` = elapsed time from CJ (initial `t=0`) :195.
- Silent failure: if the event never fires, it returns the `v_max` end state without raising :185-187. `sound_speed` clamps negative `c^2` to zero :83 instead of raising.
- `aluminized` does not compute `D_s`, `rho_a_sep`, `e_a_sep`, `t_cj`, `epsilon`, `t0`, `Rc0`, `Rs0`, or normalization scales; a new precursor must add those.

## 3. Downstream consumers

`precursor` import/usage:

- `src\spherical_blast_pinn\contact_air\cli.py:71` imports; `_precursor_config` :103-106; `compute_precursor(...).as_dict()` :280, :313, :353, :540, :622; cache/checkpoint comparison `_SHARED_PRECURSOR_SCALARS` :154-157, `_SHARED_DIMENSIONLESS` :162-164, `_compare_shared_precursor` :179-205 (key-set equality for `jwl`/`detonation` blocks), `_compare_cached_precursor` :221-231 (also `t0`, `R_sep`, `Rc0`, `Rs0`), `_check_cached_case` :268-281, prediction compatibility :791-814; prediction closure/scales :844-846.
- `src\spherical_blast_pinn\contact_air\data.py:47` imports `PrecursorResult`; `build_case` :919-1050 uses `air_pressure` :940, `t_sep`/`t0` :948, `t0/Rc0/Rs0/R_sep/u_c_sep/D_s_sep` :966-969, `t0` :980-1007, `precursor.as_dict()` :1036. `CaseData` properties :365-447 (`t0`, `epsilon`, `rho_scale`, `u_scale`, `p_scale`, `e_scale`, `length_scale`, `gamma_air`, ambient, `u_c_sep`, `p_c_at_t0` :410-415, `time_scale`, `time_input`, `energy_density_scale`, `scale_dict`); `initial_compatibility` :449-470. `synthetic_radial_case` :1250-1333 uses `t0,Rc0,Rs0,D_s_sep,rho_a_sep,u_a_sep,p_sep,air_density,air_pressure,p_c_t0,u_c_sep`; `synthetic_case` :1336-1365. `save_case` :1053-1106 stores `precursor` and cache `version: 7` :1058; `load_case` :1109-1186 and `load_prediction_case` :1189-1242 read `R_sep,u_c_sep,D_s_sep,t0,Rc0,Rs0`.
- `src\spherical_blast_pinn\contact_air\models.py:582-592` `closure_from_precursor` requires `jwl["A","B","C","R1","R2","omega"]`, `V_sep`, `R_sep` (`float(jwl["C"])` means `C` must not be `None`); :595-603 `scales_from_precursor` requires `rho_a_sep,u_a_sep,p_a_sep,e_a_sep,gamma_air`. `JWLClosure.pressure` :129-134; `ContactNet.forward` computes `V = V_sep (R_c/R_sep)^3` and `p_c = closure.pressure(V)` :344-345; used by `losses.interface_loss` (`losses.py:217-231`).
- `src\spherical_blast_pinn\contact_air\losses.py:400` `contact_ic_loss` reads `case.precursor["Rc0"]`.
- `src\spherical_blast_pinn\contact_air\trainer.py:402-409` builds `_closures`/`_scales` from `case.precursor`; checkpoint metadata embeds `case.precursor` JSON :1132.
- `src\spherical_blast_pinn\contact_air\reference_audit.py:1055-1106` reads `metadata["case"]["precursor"]`, `jwl` A/B/C/R1/R2/omega, `V_sep`, `R_sep`, `t0`, and recomputes the TNT `p(V)` :1072-1076.
- `src\spherical_blast_pinn\contact_air\testing.py:13-33` TNT defaults `DEFAULT_PRECURSOR`; `default_precursor` :47-50; `synthetic_case_for` :53-63.
- Scripts: `scripts\benchmark_sampling.py:54-55`, `scripts\physical_residuals.py:40-41,71-72,165-166`, `scripts\summarize_pinn_data_only.py:30-31,110-111` call `closure_from_precursor`/`scales_from_precursor`; `scripts\make_synthetic_standard_1d.py:27,45-47` calls `default_precursor`; `scripts\compare_empirical.py:173` reads `case.precursor["jwl"]["rho_tnt"]` to form a TNT-equivalent charge mass.
- Configs: `configs\contact_air\base.yaml:17-43` (TNT JWL, `C: null`, epsilon factor, air); `configs\contact_air\split_train_r50_500_fullframes.yaml:19-22` only overrides provenance; `configs\contact_air\_tmp_train_50_500_meth2.yaml:8-9`.
- Tests: `tests\test_contact_air_precursor.py`, `tests\test_contact_air_aluminized.py`, `tests\test_contact_air_cli.py` (precheck), plus cache/regression tests using `CaseData`.

## 4. What a new PBXW-115 precursor must produce

Call path to preserve: config `contact_air.precursor` -> `PrecursorConfig.from_mapping` -> `compute_precursor(...)` -> `.as_dict()` (`cli.py:103-106,280`), and `build_case(..., precursor=...)` (`data.py:919`). Consumers duck-type the object; only attributes listed in section 3 and the dict keys below are read.

Required `as_dict()` contents (current consumer reads):

- top-level: `charge_radius_m`, `epsilon_s`, `epsilon_denominator_factor`, `shock_model`, `air_density`, `air_pressure`, `gamma_air`, `V_cj`, `V_sep`, `C`, `u_cj`, `c_cj`, `p_cj`, `p_sep`, `p_a_sep`, `p_c_t0`, `u_c_sep`, `u_a_sep`, `rho_a_sep`, `e_a_sep`, `D_s_sep`, `R_cj`, `R_sep`, `t_cj`, `t_surface_ref`, `t_sep`, `t0`, `Rc0`, `Rs0`, `c_source`, `initial_pressure_compatibility`, `material_source`, `material_source_verified`, `checks`, `provenance`, `notes`, `clock`, `epsilon_formula`.
- `jwl` block: exactly `A, B, C, R1, R2, omega, rho_tnt` with `C` a positive float (not `None`; `models.py:589` calls `float(jwl["C"])`). `detonation` block: `velocity, cj_pressure, cj_density`.
- Cache/checkpoint comparison needs key-set equality between cached and freshly computed `jwl`/`detonation` blocks (`cli.py:188-200`); adding Miller keys (e.g. `E0`, `Q`, `a_per_us`, `m`, `n`, `rate_pressure_scale`) requires the same keys on both sides and a cache-version bump (currently `version: 7`, `data.py:1058,1117`).
- Physical constraints enforced/assumed: `V_cj < V_sep`; `p_sep > air.pressure`; `rho_a_sep > air.density`; `e_a_sep > 0`; `D_s_sep > u_c_sep`; `|u_a_sep - u_c_sep| <= 1e-6 max(...)` (`precursor.py:444-448,541-559`); `R_sep = R0 V_sep^(1/3)`; `t0 > t_sep`; `Rc0 < Rs0`; `D_s(t) > c_inf` somewhere in the `t0` segment (`data.py:992-1007`); `Rc0 < R_s_data(t0)` (`geometry.py:535-540`).
- Numeric targets already fixed by the plan: CJ at `V_cj=0.713983`, `p_cj=18.1157 GPa`, `rho_cj=2509.9 kg/m3`, `u_cj=1700.41 m/s`, `c_cj=4244.75 m/s`, `D=5945.16 m/s` (`docs\nonideal_replacement_plan.md:169-176`); effective Q=1 GPa models `R50: V_sep=4.7988, R_sep=0.08434 m, p_sep=41.996 MPa, u_sep=5345.0 m/s, E_total=0.2293 GPa, lambda=0.088, outflow time=9.98 us` and `R100: V_sep=4.9105, R_sep=0.16997 m, p_sep=42.323 MPa, u_sep=5365.7 m/s, E_total=0.2811 GPa, lambda=0.172, outflow time=20.19 us` (`docs:199-206`). `t_cj=R_cj/D`, `t_sep=t_cj+outflow time`, then epsilon/t0/Rc0/Rs0 formulas (`docs:214-225`).
- Consumer-schema limitation: `JWLClosure` only stores `A, B, C, R1, R2, omega, V_sep, R_sep` (`models.py:118-134`) and evaluates `A e^{-R1V} + B e^{-R2V} + C/V^{1+omega}`; there is no `E` or `lambda`. Therefore, without changing consumers, the precursor can only supply a legacy C-form equivalent. If `C` must keep `JWLClosure`/`reference_audit`/`data.p_c_at_t0` sane, derive it with the existing formula `C = (p_CJ_miller - A e^{-R1 V_cj} - B e^{-R2 V_cj}) V_cj^{1+omega}` (`precursor.py:385`), using Miller's CJ pressure. Note the Miller form multiplies A and B by `(1-omega/(R1V))`, so the legacy closure will not reproduce the Miller release branch exactly; exact `p(V,E,lambda)` requires the planned `JWLClosure` change (`docs:238-279`).
- `data.CaseData.p_c_at_t0` (`data.py:410-415`) and `reference_audit` (`reference_audit.py:1072-1076`) recompute TNT-form `p(V)` from the dict, so the Miller history dependence will be inconsistent there until those consumers change; `p_c_t0` stored in the dict is not read by them.
- `rho_tnt` is also used as the charge density for a TNT-equivalent mass (`scripts\compare_empirical.py:173-175`); for PBXW it would be `rho0=1792`, so empirical TNT comparison is only meaningful as a yield-scaled equivalent.

## 5. TNT C-form assumptions in `precursor.py` that must be bypassed or changed

Must change/replace:

- `JWLParameters` :33-61: no `E0`, `Q`, `lambda`, or rate constants; `C` is a required-or-closed C-form coefficient. A Miller config needs additional fields or a separate parameter object.
- `_p` :303-308: `A e^{-R1V} + B e^{-R2V} + C/V^{1+omega}`. Missing Miller factors `(1-omega/(R1V))` and the `omega(E+lambda Q)/V` term. Replace with `MillerJWL.pressure` (`aluminized.py:62-67`).
- `_dp_dV` :311-316: same issue; replace with `MillerJWL.dp_dV` (`aluminized.py:69-79`), which is frozen-composition (`E`, `lambda` fixed).
- `_sound_speed` :319-323: C-form isentropic sound speed; replace with `MillerJWL.sound_speed(V,E,lambda)` (`aluminized.py:81-83`), and keep the policy decision about the clamp-to-zero there.
- `_release_velocity` :326-337: isentropic integral `integral c(eta)/eta d eta`. Miller release is non-isentropic (`dE/dV=-p`, `d lambda/dV != 0`); bypass it and use the ODE integration (`aluminized.py:151-161`).
- `compute_precursor` C closure and CJ audit :381-400: invalid for Miller. The CJ condition is `p + (1-V) dp/dV = 0` at `lambda=0`, `E=E0` (`aluminized.py:113-133`). If a legacy `C` is still required for the current consumers, compute it from the Miller CJ state as described in section 4.
- `c_cj` :405: must come from the Miller sound speed, and the CJ consistency `D-u-c=0` should be checked explicitly (currently only the aluminized test does).
- Release/root solve :407-440: replace the `_release_velocity` mismatch with the ODE event (`aluminized.py:163-181`) or a bracketed root on the integrated Miller `u(V) - u_air(p(V,E,lambda))`. Also treat "no event" as failure; `aluminized.outflow_state` currently falls back silently to `v_max` (`aluminized.py:185-187`).
- `p_sep` / `u_c_sep` :441-442: use the ODE end state `(V_sep, E_sep, lambda_sep, u_sep)` and `MillerJWL.pressure`; do not evaluate `_p`.
- `t_sep` quadrature :455-474: replace with `t_cj + OutflowState.time` (the ODE integrates `dt/dV`), or interpolate the ODE `u(V)` and integrate `1/u`; the closed-form sound-speed integral is no longer valid.
- `p_c_t0` :489-490: replace with Miller pressure at `(V_c0, E_sep, lambda_sep)`; `lambda` at separation is nonzero (0.088/0.172 per the table), so a `lambda=0` evaluation is wrong.
- `checks` :541-559: `C_positive` and `p_cj_consistent` are C-form-specific; replace with CJ residual, `lambda in [0,1]`, ODE event found, and `E`/`p` positivity checks.
- `as_dict` :242-300: must keep the legacy `C` and `jwl`/`detonation` key sets for cache/checkpoint comparison; extra Miller keys require matching `cli.py:188-200` and cache-version changes (`data.py:1058,1117`).
- `compare_shock_models` :653-692: reusable only if `compute_precursor` is EOS-aware; the strong/exact Hugoniot comparison itself is EOS-independent.
- `PrecursorConfig` :90-166: no EOS selector and no Miller fields. To keep the CLI call path, add `eos`/Miller parameters (or accept `rho0` alias already supported at :60) and either still require the `detonation` block (feed Miller CJ values, since `cli._precursor_config` and `from_mapping` demand it) or change config parsing, which is a consumer change.
- `clock`/`provenance`/`notes` :508-618: text and assumptions refer to JWL/CJ and must be updated, but the structure can remain.

Reusable unchanged:

- `air_hugoniot` :340-365 (EOS-independent; strong and exact).
- `epsilon`, `t0`, `Rc0`, `Rs0` block :475-488.
- Scaling properties :222-240 given the new separation state.
- `PrecursorError` and the config validation patterns.

Additional gap: `aluminized.outflow_state` hardcodes air `1.225/1.4/101325` and only supports the strong-shock matching; the precursor config uses `101320` (`base.yaml:42`). A new precursor must pass the configured air state or accept the 5 Pa discrepancy, and must implement the `exact` option itself if `shock_model="exact"` is to remain meaningful.

## 6. Unit assumptions

- `precursor.py` is wholly SI: `p`, `A`, `B`, `C` in Pa; `rho` in kg/m3; `D`, `u` in m/s; `R` in m; `t` in s; specific energy in J/kg. `V` is dimensionless `rho_TNT/rho_product`, explicitly not the mass specific volume (`precursor.py:14-16,602-604`).
- `air_hugoniot` returns `e_2 = p2/((gamma-1)rho2)` in J/kg (`precursor.py:364`); this is the `e_scale` consumed by `Scales.e` (`models.py:601`) and `losses.py:145`.
- Air pressure is absolute, not overpressure; overpressure is formed only at output (`data.py:1024-1027`). `epsilon_s` and all times are seconds.
- `aluminized.py` is SI but with two explicit conventions: `a_per_us` is stored in 1/us and converted by `*1.0e6` to 1/s (`aluminized.py:87`); `rate_pressure_scale` is the pressure unit used inside the rate law (`rate = a (p/scale)^n (1-lambda)^m`, :85-89). Default is `1.0e6` Pa; the nominal `PBXW115` preset uses `1.0e9` (GPa, :215).
- For the effective model required here (`Q0_eff=1 GPa`, `QA=0.02` with p in Mbar), `Q=1.0e9 Pa`, `a_per_us=0.02`, and `rate_pressure_scale=1.0e11` (1 Mbar) per `docs\nonideal_replacement_plan.md:120-128,197`. The nominal `PBXW115` preset (`Q=6 GPa`, `a=0.028`, GPa scale) must not be used for training (`docs:133-134`).
- `E0`/`Q`/`total_energy` in `aluminized` are in the JWL `E` normalization (energy per reference volume, numerically Pa-like: `E0=6.0e9`), whereas `PrecursorResult.e_a_sep` is specific J/kg. Do not copy `OutflowState.total_energy` into `e_a_sep` without dividing by the appropriate density; `Scales.e` and `AirNet` energy use `p/((gamma-1)rho)` in J/kg.
- `OutflowState.time` is the elapsed time from the CJ state in seconds (`aluminized.py:195`); absolute `t_sep` must add `t_cj=R_cj/D`. `OutflowState.radius` is metres, `velocity` m/s, `pressure` Pa.
- `V` in the Miller model uses `rho0` as the reference/charge density (`aluminized.py:50,129`), so `V_cj = rho0/rho_cj = 0.713983` matches `precursor.V_cj` only if the config's `rho_tnt`/`rho0` is set to 1792 and `cj_density` to 2509.9.