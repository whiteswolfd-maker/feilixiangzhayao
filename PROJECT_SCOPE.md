# NonIdealExplosivePINN

This is a clean copy of the contact-air PINN source code for the non-ideal
explosive generalization study (2026-11-23).

## What was copied

- `src/`, `tests/`, `configs/`, `scripts/`, `docs/`
- top-level project files (`README.md`, `AGENTS.md`, `CLAUDE.md`,
  `pyproject.toml`, `requirements.txt`, `conftest.py`, `.gitignore`)

## What was deliberately not copied

- `outputs/` (including the 33 GB ideal-gas ALE cache and all old checkpoints)
- `__pycache__/`, `.pytest_cache/`

## Scope of the new project

The old ideal-explosive results are not used as training data here.  The new
project is for:

1. a non-ideal explosive model (finite reaction rate / non-similar behavior);
2. R50 and R100 non-ideal simulations only;
3. a fresh data-import and PINN pipeline for those two cases;
4. a generalization study that compares ideal vs non-ideal physics.

The old `configs/` chain is kept only as source-code provenance.  New run
configs must be added under a new `configs/nonideal/` directory and must not
point at the old ideal `outputs/fullframes` data.

## Isolation from the ideal-explosive project (verified 2026-11-23)

- The two trees are independent copies on different drives.  There is no
  junction, symlink or hard link between them.
- There is no editable install of `spherical-blast-pinn` in the Python
  environment, so an import cannot resolve into the other project by accident.
  `conftest.py` puts this project's own `src/` first on `sys.path`.
- The ideal project contains no reference to this folder.
- The upload script `scripts/sync_to_github.py` was deleted on 2026-11-23,
  together with the `--upload-repo` option in `scripts/record_baseline.py`.
  This project will be uploaded to a new repository of its own.
- The old full-frame audit pipeline was deleted on the same day:
  `configs/contact_air/reference_audit_fullframes.yaml`,
  `scripts/audit_reference_data.py`, `scripts/check_similarity_progress.py`,
  `scripts/prepare_fullframe_data.py`, `scripts/summarize_fullframe_data.py`
  and their tests.  Nothing in this copy now points at the old ideal
  simulation directories.
- The R550-R1000 dataset at `D:\550-1000` (83 GB, 10 case directories,
  850 files) was deleted on 2026-11-23.  Their case entries were removed from
  `split_train_r50_500_fullframes.yaml`, and the default case lists in
  `benchmark_sampling.py`, `compare_time_reference.py`,
  `diagnose_radius_split.py`, `evaluate_contact_lr_resume.py` and
  `localise_errors.py` now cover R50-R500 only.
- The remaining material-source labels no longer carry an absolute path; the
  R50 template deck is not part of this project.

