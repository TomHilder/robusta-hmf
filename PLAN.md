# PLAN.md

A lightweight status + outstanding-work doc for `robusta-hmf`. See CLAUDE.md for how this
file is used. Git history is the detailed record; this is for orientation and forward intent.

## Status

**Hardening the library** (as of 2026-11-18). The paper is accepted (ApJ, in press; AAS
data review fixes merged 2026-11-17, catalogue DOI still to come) and both example
applications (toy validation + Gaia RVS outlier identification) are done. Ongoing work is
software engineering — hardening and polishing the library — plus possible feature
extensions. Releases are automated: push a `vX.Y.Z` tag and
`.github/workflows/release.yml` runs the tests, then builds and publishes to PyPI via
Trusted Publishers (hatch-vcs derives the version from the tag). Latest release is `v0.1.2`
(2026-11-18).

## Outstanding

Forward-looking work. Empty this list as items are done; if it stays empty indefinitely,
retire this file.

**FunctionalRobusta** (function-basis RHMF for ragged data; branch `functional-robusta`)
- Design in `docs/functional/SPEC.md`, phases in `docs/functional/ROADMAP.md`.
- `BSpline` + block-banded solve done (Phase 3, Phase 5 B-spline path). Profiled
  (2026-12-17, `docs/functional/checks/profile_bspline1d.py`, 5k × 929, K = 10, Mac CPU): the
  row and column steps' scatter-add `segment_gram` dominated (0.13 + 0.15 s vs 4 ms each on
  the pixel path); gathering by a `segment_table` + batched matmul cut an iteration from 0.29
  to 0.11 s (still ~9× the pixel path: the gathers of an (n, K) array remain).
- `BSpline2D` (branch `bspline-2d`, PR #19): box-integrated tensor-product B-splines for a 2-D
  PSF. Gaia scale (4,221 functions, P = 7 × 7, K = 10), Mac CPU, per iteration: 14 s at 1e6
  measurements (assembly 5.2 s, block solve 8.8 s), 40 s at 1e7 (assembly 30 s). Open: skip
  empty cells in the assembly (padding ~2.9× when the knot domain is larger than the data),
  Cholesky instead of LU in the block solve, memory (peak RSS ~19 GB), a matrix-free CG
  option if the solve dominates on GPU.

**Engineering / hardening**
- **Switch the Gaia pipeline onto `robusta_hmf.sharded`** — `examples_paper/gaia_rvs`
  (on the `peer-review` branch) still carries `distributed_robusta.py` and
  `20260731_oom_tests.py`, written before the library API existed. Point them at
  `Robusta(override_frame=ShardedFrame(...))` and delete the fork. Same for the metric
  copies in `analysis_funcs.py` and the inline KL in `toy/analyse_toy.py`, now that
  `robusta_hmf.metrics` exists.
- **`loss_cadence`** — the loss is a second full sweep over `Y` and `W` every iteration, and
  under the default `conv_strategy="max_frac_G"` it is not used for convergence at all.
  Computing it only on check iterations would cut a real fraction of the runtime (fp64
  `log1p` and division dominate; K=10 runs at ~0.07 TFLOP/s, nowhere near flop-bound).
  Cheap to add, but it changes what `loss_history` means, so it needs a decision not just a
  patch.
- **Fix NLL scaling** — `likelihoods.py` `loss()` multiplies the log-sum by an ad-hoc
  prefactor $Q^2 = \nu s^2$ (`StudentTLikelihood`) / $s^2$ (`CauchyLikelihood`). This is
  neither the paper's Eq. (170) objective (no prefactor) nor the true Student-t NLL prefactor
  $(\nu+1)/2$ (which is $1$ for Cauchy, $\nu=1$). Harmless for the ALS argmin, but misleading
  as a "negative log-likelihood" and it rescales the SGD gradient. Pick one convention — drop
  the prefactor (match Eq. 170) or use $(\nu+1)/2$ — and apply it consistently across
  `StudentTLikelihood.loss` and `CauchyLikelihood.loss`.
- **Docs** — the site (https://tomhilder.github.io/robusta-hmf) is the README plus an API
  reference built from docstrings, which now cover the public API. `Robusta.mse()` is public
  but raises `NotImplementedError`: implement it or remove it.
- **Type-checking everywhere** — comprehensive type annotations + a type checker run
  across the codebase (the package already ships a `py.typed` marker).
- **Code clean-up** — refactors and dead-code removal.

**After PR #13 (under-determined fits), from its adversarial review**
- One shared run loop for the dense and sharded frames (they are near-copies; every new
  run-level behaviour is written twice).
- Finish consolidating exclusion handling (`state.working_form` is a start; `infer` and the
  sharded kernels still mask their own way).
- One chunked-reduction helper in `sharded.py`, compiled once per frame: the kernels repeat
  the same scan/psum shape six times and are re-jitted on every call (a fixed ~6–10% on short
  4-device fits); drop the `masked` static flag at the same time.
- Warning text and `RunMonitor` owned by `Robusta`, not the frame layer.
- Document the frame contract (`coverage`, `max_diagonals`, `zero_model_loss`, `z_moments`,
  `initial_coefficients`) in `OptFrame`.
- Split `tests/test_underdetermined.py` along its section headers; shared fixtures to
  `conftest.py`.
- Negligible-ridge check in `infer` (only `fit` has it).
- Excluded rows held at zero dilute the `max_frac_*` convergence test.
- A `verbose` switch instead of `print` progress.
- Sharded float32 store counts weights below ~1e-38 as zero (dense does not).
- `infer()` on SGD-fitted models crashes (`opt_state=None`); predates PR #13.

**Possible extensions** (ideas, not commitments)
- Regularisation (no implementation yet; the empty `regularisers.py` placeholder was removed 2026-07-30).
- Non-pixel bases.
- Others TBD.

## Log

Append-only. Add an entry when you do something notable.

| Date | Event |
|------|-------|
| 2026-12-17 | FunctionalRobusta: `BSpline2D` (tensor-product cubic B-splines on 2-D column coordinates, optional exact box means per axis, fixed or per measurement), block-tridiagonal column solve over lines of axis 0 (`banded_block_solve` generalised to any bandwidth); PSF-like toy recovers core/shift/halo and down-weights a faint companion. Per-segment sums via `segment_table` (gather + batched matmul), 2.5× faster 1-D B-spline iterations. Branch `bspline-2d`, PR #19. |
| 2026-12-03 | FunctionalRobusta: `BSpline` basis with block-banded solve (`LocalBound`, `solvers.banded_block_solve`), relative `ridge`; on Gaia DR4 mean RVS spectra it reproduces the per-pixel fit (held-out KL equal to 3 digits) and evaluates the basis at any wavelength. |
| 2026-11-18 | Released `v0.1.2` (docs only): documentation site at https://tomhilder.github.io/robusta-hmf (README + API reference from docstrings; MkDocs Material, deployed from `.github/workflows/docs.yml` on version tags and manual runs; PRs #16, #17). Expanded the public docstrings and turned their Sphinx roles into mkdocstrings links. |
| 2026-11-18 | Released `v0.1.1` (docs only): corrected the defaults stated in the `Robusta.__init__` and `fit()` docstrings; refreshed PLAN.md status; moved the README TODOs into PLAN.md (they were already here). |
| 2026-11-17 | Released `v0.1.0`, the first release since `v0.0.2` (2025-11-24): `ShardedFrame`, `score()` and `robusta_hmf.metrics`, explicit precision (`dtype=`, `PrecisionError`; importing the package no longer enables x64), and the under-determined-fit handling of PR #13. Breaking changes are listed in the GitHub release notes. Hogg's email and Andrew R. Casey added to the package authors; `pandas` moved from the core dependencies to the `examples` group. |
| 2026-11-13 | Under-determined fits (#2, #10; PR #13): NaN/inf inputs are treated as missing (`DataWarning`, or `nan_error=True`); rows and columns with fewer non-zero weights than the rank are excluded before the loop (cascading), returned as NaN with `row_excluded`/`col_excluded` masks, and reported (`UnderdeterminedWarning`, `fit_info.exclusions`); with `als_ridge` they are reported instead, plus a warning when the ridge is below working precision. A rising ALS loss or reaching `max_iter` gives a `ConvergenceWarning`; `model.fit_info` records the run. `score()` honours exclusions. Exclusion on robust weights during the fit was tried and dropped (false positives from the initial guess). Ordinary fits are bit-identical to before. |
| 2026-11-10 | Precision made explicit: `Robusta(dtype=...)`, float64 by default; with `jax_enable_x64` off a float64 fit raises `PrecisionError` instead of silently running in float32 (the global x64 side effect was removed in f6a17aa). Dense loop now raises on a non-finite loss, like the sharded one. Paper scripts set x64 / `dtype=` so they reproduce the published fits. |
| 2026-08-02 | Packed the final full-RVS fit (K=16, Q=7.5) into a single HDF5 file — flux, ivar, model flux, per-pixel robust weights and the whole metadata CSV, in catalogue row order (`export_model_hdf5.py`, `gaia_rvs_results/full_rvs_K16_Q7.50_model.hdf5`, 36 GiB). Added `make_paper_figs.py outlier_taxonomy`: one paper-style exemplar per outlier group named in Section 5, titled "Gaia DR3 <id>: <group>", with Ce/Nd/Zr abundance windows on the neutron-capture example. |
| 2026-06-27 | Slimmed the project-management scaffolding. The previous PLAN.md (full task/decision/log history through Task 17) is preserved in git history. Reduced PLAN.md to status + outstanding-work; trimmed CLAUDE.md project-management ceremony; removed equinox-report.md (also in history). |
| 2026-09-24 | Fixed the two `test_als.py` failures on jax >= 0.8. With $K$ greater than the fixed factor's row count the normal equations are singular by construction, and `jnp.linalg.solve`'s output there changed between jax versions. `solve_normal_equations` now takes `n_obs` and, in that case (no ridge), returns the minimum-norm solution via `eigh`, matching `lstsq` on the whitened problem as PR #5 intended, without the per-row whitening PR #5 reintroduced. Chosen from static shapes, so full-rank fits are unchanged. Suite green on jax 0.8.0 and 0.10.2. |
| 2026-07-31 | Moved the row-sharded ALS scheduler into the library as `robusta_hmf.sharded` (`ShardedFrame`, `GramInitialiser`), shipped as a frame rather than a second model class: `Robusta` gained one hook, `override_frame`, and `OptFrame` gained the seams it needs. Rebuilt the ALS kernels around explicit normal equations and fixed a real bug they surfaced — a fully-masked row or pixel NaN'd the whole batched solve. Added `robusta_hmf.metrics` (KL score of Eq. 20, plus `std_z`/`chi2_red`/`rmse`/`mad_z`) so the two examples can drop their inline copies. `Robusta.infer` now runs through the model's own frame, so sharded and dense inference agree exactly rather than to 2e-7. Lowered the declared jax floor to 0.4.28 to match what the GPU deployments run, with a shim for the `shard_map` move; the suite passes on both 0.4.28 and 0.8.0. 130 new tests. |
| 2026-07-30 | Expanded the test suite (`test-suite` branch): integration tests for the public Robusta API (ground-truth recovery, robust downweighting, infer, missing data, serialization, warnings/errors), resurrected `test_hmf.py`, ridge normal-equation and npz round-trip tests. Suite is 207 tests, ~16 s. Fixed a bug where `Robusta.fit(method="sgd")` crashed (`step_sgd` did not accept `skip_G`). Closes the "Better tests" outstanding item. |
