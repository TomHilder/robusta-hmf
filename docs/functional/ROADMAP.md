# FunctionalRobusta: roadmap

Design: [SPEC.md](SPEC.md). Each phase ends with an exit criterion; tick items as they land.
Ordering principle: a second, sparse basis arrives *before* any Fourier-specific speed work,
so the abstractions are tested against two basis families before anything is optimised.

## Phase 0: spec and roadmap

- [x] `functional-robusta` branch off `main`
- [x] Spec and roadmap agreed

## Phase 1: generic engine, discrete bases, equivalence

- [x] `robusta_hmf.functional` package: `Measurements` (+ `from_matrix`), `Basis` interface,
      `Discrete` basis, state for (α, γ)
- [x] Generic dense step solver (reference path), rank-revealing (minimum norm with an
      eigenvalue cut-off), with a test on a deliberately singular system
- [x] w-step, loss and rotation on flat measurements, reusing `likelihoods.py` and the
      rotation maths where possible
- [x] `FunctionalRobusta.fit` with `Robusta`'s convergence, warnings and precision rules
- [x] `Discrete` fast path: batched K × K solves via `als.py`, keeping the dense (N, M)
      layout when both axes are `Discrete` and the data are rectangular
- [x] Equivalence tests against `Robusta` on small problems (missing data, outliers,
      several K and Q)

**Exit:** discrete × discrete matches `Robusta` to float64 round-off, through both the
generic and the fast path.

## Phase 2: Fourier basis (dense), ragged toy

- [x] `Basis.bind(points)` → bound operator (`evaluate`, `adjoint`, `solve`), built once per
      fit, modelled on FINUFFT's plan / setpts / execute; `Discrete` moved onto it
- [x] `Fourier` basis with dense `evaluate` / `adjoint` (explicit cos/sin design), padded
      period, and the Gram matrix over the data domain
- [x] Convergence on γ measured on function values over the data domain, not raw
      coefficients
- [x] `predict` at arbitrary coordinates
- [x] Initialisation for non-discrete bases
- [x] Ragged toy: per-object coordinates (shifts, different sampling, different lengths);
      recovery of the true functions, compared with "resample to a common grid, then
      `Robusta`"
- [x] Plots of recovered functions, residuals and robust weights
- [ ] Edge-mode check: noise near the ends of the data domain vs the padding fraction

**Exit:** the toy recovers the true basis and flags injected outliers at least as well as
the resample-then-`Robusta` baseline.

## Phase 3: a sparse basis (genericity check)

- [x] `BSpline` basis through the same interface (uniform cubic; `LocalBound`: four non-zero
      functions per point, gathers for evaluate/adjoint; exact Gram by Gauss–Legendre)
- [x] Tests in the Phase 2 style (`tests/test_functional_bspline.py`): values against scipy,
      adjoint, Gram, banded vs generic solve, ragged recovery, knots-on-grid = truncated SVD
- [x] Review: nothing in the loop, state or API needed to know the basis; the only addition
      is an optional relative `ridge` on the banded solve for coefficient combinations that
      vanish at every measurement (knots on an M-point grid with n = M + 2 have two, at the
      ends). Knots that drift against a sample grid make the Nyquist combination invisible
      where samples fall halfway between knots, and the fit diverges: put knots on the grid.

Real-data check (2026-12-03, Gaia DR4 mean RVS spectra, `gaia-relay-2026`
`scripts/fit_bspline.py`, `figures/dr4cmd_bs_vs_pix/`): 931 cubic B-splines with knots on the
929 pixel centres, 50k stars, K = 24, Q = 6, reproduce the per-pixel `Robusta` fit: held-out
KL 1.488e-5 vs 1.489e-5, principal angles ≤ 1.1°, the same flagged stars (430 vs 429), 91
iterations in 354 s (float64, A6000) vs 22 s for the pixel fit.

**Exit:** two basis families run through identical engine code.

## Phase 4: feature parity

- [ ] `infer` (column coefficients fixed), `score`, `robust_weights`, `fit_info`
- [ ] Coverage and exclusion rules generalised to basis support
- [ ] Save and load of state

**Exit:** every `Robusta` feature that has a meaning for `FunctionalRobusta` exists and is
tested.

## Phase 5: scaling

- [ ] Fourier NUFFT backend via jax-finufft, matching the dense backend to its tolerance
- [ ] Reusable NUFFT plans in `bind`, once jax-finufft exposes them (separate jax-finufft PR)
- [ ] Fourier fast path: Toeplitz normal-matrix blocks from type-1 NUFFTs; dense or
      `jax.scipy.sparse.linalg.cg`
- [x] B-spline fast path: block-banded direct solve (`solvers.banded_block_solve`: knots grouped
      in threes → block tridiagonal in 3K × 3K blocks, block Thomas in two scans; linear in n)
- [ ] Benchmarks against the generic path, on problems of increasing size
- [x] Per-segment ``K × K`` sums by gather + batched matmul (`segment_table`), replacing
      scatter-adds where segments are about equal: 1-D B-spline iteration 0.29 → 0.11 s
      (5k × 929, K = 10, Mac CPU; `checks/profile_bspline1d.py`)
- [x] `BSpline2D`: tensor-product cubic B-splines on 2-D coordinates, exact box means
      (closed-form antiderivative; ``4 + ceil(w/h)`` non-zero functions per axis), assembly
      by anchor cell (batched matmuls), block-tridiagonal solve over lines of axis 0; tests
      against the dense solve and a ragged PSF toy (`checks/psf_toy.py`). Mac CPU at Gaia scale
      (4,221 functions, K = 10, `checks/time_bspline2d.py`): 14 s / iteration at 1e6
      measurements, 40 s at 1e7

**Exit:** fast paths match the generic solver, and ragged problems at survey scale
(N ~ 10⁵–10⁶) are practical.

## Phase 6: backend swap

- [ ] `Robusta`'s dense backend delegates to the generic engine with discrete bases
- [ ] Full existing test suite passes unchanged; equivalence tests kept as guards
- [ ] Remove the duplicated code; `ShardedFrame` stays as it is for now

**Exit:** one engine, no change visible to `Robusta` users.

## Phase 7 (sketch): fully functional

A continuous row basis (for example 2-D Fourier on the sky), data without object rows, and
both steps coupled. The phases above should already allow it through `row_basis`; scope,
data and scaling to be decided after Phase 5.

## Not yet scheduled

Real-data application: SPHEREx spectral imaging (see below), regularisation / GP priors,
non-negativity,
line-spread functions, sharding of `FunctionalRobusta`.

## Real data: SPHEREx (target for the wavelength-continuous case)

SPHEREx measurements arrive as a flat list (sky position, wavelength, flux, variance), so
they need no binning into channels or sky pixels. Example access pattern: the
`katieclogston/rosette-nebula` notebook, which queries a `talltable` service for one HEALPix
patch, then bins to a 512 × 512 × 102 cube and runs `Robusta`. Points to settle: data
access (`talltable`), SPHEREx's resolution changing across the band (a resolution-uniform
column coordinate, or knot spacing for B-splines), and per-measurement bandpasses
(fit the spectrum at instrument resolution first). Scheduled after Phase 2.
