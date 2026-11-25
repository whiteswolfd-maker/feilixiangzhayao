## Files
- `F:\2-codex-coupled-handoff-pinn\NonIdealExplosivePINN\src\spherical_blast_pinn\contact_air\models.py`
- `F:\2-codex-coupled-handoff-pinn\NonIdealExplosivePINN\src\spherical_blast_pinn\contact_air\losses.py`
- `F:\2-codex-coupled-handoff-pinn\NonIdealExplosivePINN\src\spherical_blast_pinn\contact_air\mapping.py`
- Related: `trainer.py`, `sampling.py`, `data.py`, `precursor.py`, `aluminized.py`, `cli.py` (same dir), `scripts\*.py`, `tests\*.py`

## 1. JWLClosure

Definition (`models.py:118-134`): `@dataclass(frozen=True)`, 8 tensor fields, all 0-dim:
`A, B, C, R1, R2, omega, V_sep, R_sep` (`:120-127`).

```python
def pressure(self, V):                     # models.py:129-134
    return (A*exp(-R1*V) + B*exp(-R2*V)
            + C / clamp(V, min=1e-12)**(1.0 + omega))
```
No `E`, no `lambda`, no `dp_dV`, no sound speed. Pointwise scalar-in/tensor-in.

Factory (`models.py:582-592`): `closure_from_precursor(precursor, *, like)` reads `precursor["jwl"]["A","B","C","R1","R2","omega"]` plus `precursor["V_sep"]`, `precursor["R_sep"]`; scalars created with `like.dtype/like.device`.

Construction call sites:
- `trainer.py:402-405` — one per train+validation case, `like=torch.zeros(1,1,float64)`; stored in `self._closures`, reused every loop.
- `cli.py:844-845` (`command_predict`).
- `scripts\physical_residuals.py:71,165`; `scripts\summarize_pinn_data_only.py:110`.
- Tests: `tests\test_contact_air_geometry.py:94`, `tests\test_contact_air_mapping.py:71`, `tests\test_contact_air_time_scaling.py:23`.
- `scripts\benchmark_sampling.py:54` imports it but never calls it (uses `trainer._closures`).

Pass sites (`ContactNet.forward(..., closure, ...)`, `models.py:289-299`, annotation `:295`; use `:344-345`):
- `trainer.py:526-529, 556-559, 597-600, 614-617, 634-637, 751-754, 773-776, 807-810, 965-969, 1022-1026`
- `cli.py:848-851`
- `scripts\benchmark_sampling.py:101-104,116-119,129-132`; `analyze_airnet_ic_factor.py:162-165`; `analyze_initial_error.py:46,100`; `diagnose_contact_gradients.py:87`; `diagnose_current_contact_step.py:74`; `evaluate_contact_lr_resume.py:163,319`; `physical_residuals.py:74-77,168-171`; `summarize_pinn_data_only.py:121-124`

## 2. R_c and p_c into the losses / evaluation

`ContactNet.forward` (`models.py:289-351`):
- inputs `t, r0, shock_radius, shock_speed` must share shape; reshaped `[N,1]` (`:301-309`), `t_leaf = t.detach().reshape(-1,1).requires_grad_(True)` (`:306`).
- `features [N,2]` (linear), `[N,3]` (log1p/sqrt), `[N,deg+1]` (chebyshev) (`:222-227, 272-287`); `raw [N,1]`; `raw_t = autograd.grad(raw.sum(), t_leaf)` `[N,1]` (`:318-320`); `s [N,1]`.
- `radius, speed` `[N,1]` per output mode (`:322-343`); `V = V_sep*(radius/R_sep)**3` `[N,1]` with 0-dim scalars broadcast (`:344`); `pressure = closure.pressure(V)` `[N,1]` (`:345`).
- `ContactFields` (`models.py:146-154`): radius, speed, sigmoid, raw, pressure, relative_volume, each `[N,1]`.

`interface_loss` (`losses.py:217-231`):
```
_mse(air_at_contact.velocity - contact.speed, u_scale)
+ _mse(air_at_contact.pressure - contact.pressure, p_scale)
```
Scalar mean over N. `air_at_contact` is AirNet at `zeta=0`, `[N,1]` (`trainer.py:542-547, 619-624, 788-793`), evaluated at the same `batch.t_pde`; `contact` is `[N,1]` at the same times. N = per-case share of `n_pde` (512 split over cases, `trainer.py:427-433`). p_c is per-sample: each row has its own `t` and `R_c(t)`, so its own `V` and `p_c`; no pooling across time.

`air_data_loss` (`losses.py:339-395`): p_c does **not** enter. Only `contact.radius` enters, through `data_coordinates` (`losses.py:308-336`, called `:355-357`): `zeta=(r-R_c)/(R_s-R_c)`, `inside` mask; `contact.speed`/`pressure` unused.

Prediction (`cli.py:833-894`): c_fields evaluated on `t_grid` `[n_t*n_z,1]`, zeta grid `[n_t*n_z,1]`; `contact.radius`/`speed` exported reshaped `(n_t,n_z)` (`:873-877`). `c_fields.pressure` is detached at `:855` but **never written** to the payload (`:864-894`); `command_evaluate` reads only `contact_radius` (`cli.py:917`).

Evaluation (`trainer.py:1001-1049`): contact metrics use `contact.radius` only (`:1028-1035`); air errors use AirNet pressure vs data (`:989-992`). p_c not scored.

Diagnostics that do use p_c: `scripts\evaluate_contact_lr_resume.py:338-340`, `scripts\physical_residuals.py:177` (both `air0.pressure - contact.pressure`).

## 3. Differentiation of p_c; target vs prediction

- The only time derivatives taken are `raw_t` (`models.py:318-320`) and air `rho_t/u_t/p_t/rho_z/u_z/p_z` (`models.py:636-641`). There is **no** `d p_c/dt`, no `d p_c/dR_c`, and no `dp/dV` anywhere in these files.
- p_c is still differentiable implicitly: `p_c = JWL(V(R_c(raw)))`, so in the contact stage (`create_graph=True`, `trainer.py:597-600, 614-617, 634-637`) gradients of the interface term flow into ContactNet parameters through both `p_c` and `speed`. In the air stage contact fields are detached (`trainer.py:530, 560, 777`; `_detach_contact` `:77-83`), so p_c is a constant boundary target for AirNet.
- `interface_loss` is a residual between two **predictions**, neither is data: in `L_a`, AirNet p is the trained quantity and p_c is the fixed target; in `L_c`, p_c is the trained quantity and AirNet p is frozen. No measured contact pressure exists (contact labels are intervals/radius only).
- Consequence: changing the closure directly changes the AirNet target in `L_a` and is not calibrated against any p_c data; `contact_ic_loss` (`losses.py:398-405`) constrains radius only, never p_c(t0).

## 4. Minimal differentiable interface for Miller p_c(V,E,lambda)

Current fixed points:
- Closure is frozen, dimensionless-state, coefficient-only: `models.py:118-134`, `582-592`. No place to carry `E`, `lambda`.
- `ContactFields` is frozen with 6 fields (`models.py:146-154`); adding state means editing 13 constructors: `models.py:348`, `trainer.py:78`, `cli.py:852`, `scripts\analyze_initial_error.py:71`, `tests\test_contact_air_training.py:170`, plus `tests\test_contact_air_contact_normalization.py:48`, `contact_point.py:55`, `data.py:225,243,289,330`, `regressions.py:67,84,187`.
- A Miller torch closure does not exist. `aluminized.py:36-89` has `pressure(V,E,lam)` (`:62-67`), `dp_dV` (`:69-79`, frozen composition), `rate` (`:85-89`), and `PBXW115` (`:199-216`), but it is float/`math.exp`, scipy-based, and separate from `precursor["jwl"]` (no `C`; uses `A(1-w/(R1 V))exp(...)`). Must be ported to torch with the same unit convention: `a_si = a_per_us*1e6`, `p/rate_pressure_scale` with `rate_pressure_scale=1e9` (GPa), `clamp(1-lam, min=0)**m`.
- `V(t)` and `dV/dt` are already in-graph: `V` at `models.py:344`, `dR_c/dt` at `:325/338`, so `dV/dt = 3*V*speed/radius` and `dE/dt = -p*dV/dt` are pointwise writable with no new sampling.

Sampling constraints (`sampling.py`): `t_pde` is fresh i.i.d. uniform in `[t0,t_end]` every loop (`:98-103,116-117`); `t_ic` all `t0` (`:118`); `t_contact` are label frame times with `t0` frame forced in (`:165-196`); `t_data` are observed frames. No chronological sequence, no state carried between loops, no time marching. So history must be reconstructed inside each batch.

Minimal options:
- (a) Collocation state heads — smallest change: extend ContactNet's final layer from 1 to 3 outputs (`models.py:174-177, 228`) giving `raw, E_raw, lam_raw`; `p_c = Miller(V,E,lam)`; add residuals at the same `t_pde`/`t_contact` samples using `autograd.grad` w.r.t. the existing `t_leaf` (`models.py:306` pattern): `dlam/dt - a(1-lam)^m p^n`, `dE/dt + p dV/dt`; add IC `E(t0)=E0, lam(t0)=0`. New terms plug into `contact_stage_terms` (`trainer.py:656-659`) and `combine_contact` (`losses.py:630-642`). Interface loss signature is unchanged: `contact.pressure` becomes `p_c(V,E,lam)`.
- (b) Integrate from `t0` on a fixed per-case grid (RK4 on `[t0,t_end]`, `R_c` on the grid with `create_graph=True`), then differentiate through the interpolation at `t_pde`/`t_contact`. No network-output change, but sequential, needs a grid-sized graph, and the contact data term at `t_contact` also needs interpolation.
- Either way: version bumps required — checkpoint `version 5` (`trainer.py:1259,1298`; `cli.py:770`), cache `version 7` if state is cached (`data.py:1058,1117,1200`), and `ContactNet.describe` (`models.py:353-371`).

## 5. Places assuming TNT/isentropic JWL or pointwise p(V)

In the three files:
- `models.py:118-134` — JWL form with `C/V^(1+omega)`, no `E`, no `lambda`, no rate law; `frozen=True`.
- `models.py:344-345` — `V` from `R_c` alone (uniform product sphere, mass-conserving), then `p = p(V)`; this is the isentropic/pointwise assumption in the training path.
- `models.py:582-592` — closure built exclusively from `precursor["jwl"]` TNT coefficients plus `V_sep/R_sep`.
- `models.py:146-154` — `ContactFields` has no state slots, so the closure interface cannot carry `E/lambda` without schema change.
- `losses.py:217-231` — interface matches only `u` and `p` values; no energy/`lambda` flux, no `p_c` time derivative; correctness depends on `p_c` being a function of `V` only.
- `mapping.py:106-114` (and `:141-152`) — calorically perfect ideal-gas total energy `p/(gamma-1)+0.5 rho u^2`, flux `u(gamma p/(gamma-1)+...)`, constant `gamma` from `case.gamma_air` (`mapping.py:69`, `losses.py:162`); no reaction-energy source. `models.py:504-507` derives `e=p/((gamma_a-1)rho)` the same way.

Direct pipeline dependencies outside the three files:
- `data.py:409-415` `p_c_at_t0` = pointwise JWL at `V(Rc0)`; `data.py:708-713` numpy JWL; consumed in `initial_compatibility` (`data.py:449-481`, `:582-584`) and synthetic cache fill `data.py:1304` (constant product pressure `= p_c_t0`, not history).
- `precursor.py:303-316` `_p`/`_dp_dV` (TNT JWL) used for `V_sep`, `p_sep`, `p_c_t0` (`:490`), sound speed and release velocity — the precursor is TNT JWL throughout.
- `trainer.py:402-405` caches one JWLClosure per case for all train+validation loops; no closure version/state in checkpoints.
- `cli.py:855` computes and detaches `c_fields.pressure` but the field is dead in the prediction payload.
- Tests encode the pointwise schema by constructing `ContactFields` with dummy `pressure=zeros/ones` (`tests\test_contact_air_data.py:225,243,289,330`, `regressions.py:67,84,187`, `contact_normalization.py:48`, `contact_point.py:55`, `training.py:170`).