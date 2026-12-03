# test_functional_bspline.py
#
# The cubic B-spline basis, its block-banded solve, and FunctionalRobusta with a
# Discrete row basis and a BSpline column basis.

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.interpolate import BSpline as ScipyBSpline

from robusta_hmf.functional import BSpline, Discrete, FunctionalRobusta, Measurements
from robusta_hmf.functional import bases as bases_module
from robusta_hmf.functional.bases import DenseBound
from robusta_hmf.functional.solvers import banded_block_solve

jax.config.update("jax_enable_x64", True)

DOMAIN = (0.75, 5.0)


# ----------------------------
# The basis
# ----------------------------
def test_values_match_scipy():
    basis = BSpline(n=9, domain=DOMAIN)
    h, lo = basis.spacing, DOMAIN[0]
    knots = lo + h * (np.arange(basis.n + 4) - 3)
    x = np.linspace(*DOMAIN, 301)
    want = ScipyBSpline.design_matrix(x, knots, 3, extrapolate=True).toarray()
    np.testing.assert_allclose(basis.features(jnp.asarray(x)), want, atol=1e-12)


def test_partition_of_unity():
    x = jnp.asarray(np.random.default_rng(0).uniform(*DOMAIN, size=500))
    Phi = BSpline(n=12, domain=DOMAIN).features(x)
    np.testing.assert_allclose(Phi.sum(axis=1), 1.0, atol=1e-12)


@pytest.mark.parametrize("repeat", [False, True])
def test_adjoint_is_transpose_of_evaluate(repeat):
    rng = np.random.default_rng(1)
    x = rng.uniform(*DOMAIN, size=40)
    x = np.repeat(x, 6) if repeat else x
    op = BSpline(n=10, domain=DOMAIN).bind(jnp.asarray(x))
    assert (op.index is not None) == repeat
    c = jnp.asarray(rng.normal(size=(10, 3)))
    v = jnp.asarray(rng.normal(size=(x.size, 3)))
    assert abs(float(jnp.sum(op.evaluate(c) * v) - jnp.sum(c * op.adjoint(v)))) < 1e-10


@pytest.mark.parametrize("repeat", [False, True])
def test_bound_matches_dense(repeat):
    rng = np.random.default_rng(2)
    x = rng.uniform(*DOMAIN, size=50)
    x = jnp.asarray(np.repeat(x, 5) if repeat else x)
    basis = BSpline(n=11, domain=DOMAIN)
    local, dense = basis.bind(x), DenseBound(basis.features(x))
    c = jnp.asarray(rng.normal(size=(11, 3)))
    np.testing.assert_allclose(local.evaluate(c), dense.evaluate(c), atol=1e-12)
    np.testing.assert_allclose(local.design_rows(5, 17), dense.design()[5:17], atol=1e-14)


def test_gram_matches_quadrature():
    basis = BSpline(n=8, domain=DOMAIN)
    x = np.linspace(*DOMAIN, 400_001)
    Phi = np.asarray(basis.features(jnp.asarray(x)))
    S_quad = np.trapezoid(Phi[:, :, None] * Phi[:, None, :], x, axis=0)
    np.testing.assert_allclose(basis.gram(), S_quad, atol=1e-9)


def test_rejects_points_outside_the_domain():
    with pytest.raises(ValueError, match="domain"):
        BSpline(n=6, domain=DOMAIN).check_points(np.array([1.0, 5.5]))


@pytest.mark.parametrize("kw", [{"domain": (1.0, 1.0)}, {"n": 3}])
def test_rejects_bad_arguments(kw):
    with pytest.raises(ValueError):
        BSpline(**({"n": 6, "domain": DOMAIN} | kw))


# ----------------------------
# The block-banded solve
# ----------------------------
def dense_from_bands(D):
    n, _, K, _ = D.shape
    M = np.zeros((n * K, n * K))
    for b in range(n):
        for d in range(4):
            if b + d < n:
                M[b * K : (b + 1) * K, (b + d) * K : (b + d + 1) * K] = D[b, d]
                M[(b + d) * K : (b + d + 1) * K, b * K : (b + 1) * K] = D[b, d].T
    return M


@pytest.mark.parametrize("n", [4, 7, 9, 13])
def test_banded_block_solve_matches_dense(n):
    rng = np.random.default_rng(n)
    K = 3
    X = rng.normal(size=(5 * n * K, n * K))
    band = np.abs(np.subtract.outer(np.arange(n * K) // K, np.arange(n * K) // K)) <= 3
    M = np.where(band, X.T @ X, 0.0) + n * K * np.eye(n * K)
    D = np.zeros((n, 4, K, K))
    for b in range(n):
        for d in range(4):
            if b + d < n:
                D[b, d] = M[b * K : (b + 1) * K, (b + d) * K : (b + d + 1) * K]
    np.testing.assert_allclose(dense_from_bands(D), M)
    r = rng.normal(size=(n, K))
    x = banded_block_solve(jnp.asarray(D), jnp.asarray(r))
    np.testing.assert_allclose(np.asarray(x).ravel(), np.linalg.solve(M, r.ravel()), rtol=1e-9)


def test_banded_block_solve_untouched_function_gets_zero():
    rng = np.random.default_rng(5)
    n, K = 8, 2
    X = rng.normal(size=(60, n * K))
    X[:, 3 * K : 4 * K] = 0.0  # function 3 touched by nothing
    M = X.T @ X
    band = np.abs(np.subtract.outer(np.arange(n * K) // K, np.arange(n * K) // K)) <= 3
    M = np.where(band, M, 0.0)
    D = np.zeros((n, 4, K, K))
    for b in range(n):
        for d in range(4):
            if b + d < n:
                D[b, d] = M[b * K : (b + 1) * K, (b + d) * K : (b + d + 1) * K]
    r = rng.normal(size=(n, K))
    r[3] = 0.0
    x = np.asarray(banded_block_solve(jnp.asarray(D), jnp.asarray(r)))
    assert np.all(np.isfinite(x))
    np.testing.assert_allclose(x[3], 0.0)
    keep = np.r_[0 : 3 * K, 4 * K : n * K]
    want = np.linalg.solve(M[np.ix_(keep, keep)], r.ravel()[keep])
    np.testing.assert_allclose(x.ravel()[keep], want, rtol=1e-9)


@pytest.mark.parametrize("repeat", [False, True])
def test_bspline_solve_matches_generic(repeat, monkeypatch):
    monkeypatch.setattr(bases_module, "CHUNK", 64)  # several chunks in the unindexed path
    rng = np.random.default_rng(6)
    x = rng.uniform(*DOMAIN, size=60)
    x = jnp.asarray(np.repeat(x, 5) if repeat else np.concatenate([x, x[:200] + 0.01]))
    x = jnp.clip(x, *DOMAIN)
    fast = BSpline(n=12, domain=DOMAIN).bind(x)
    slow = BSpline(n=12, domain=DOMAIN, fast=False).bind(x)
    other = jnp.asarray(rng.normal(size=(x.size, 3)))
    y = jnp.asarray(rng.normal(size=x.size))
    w = jnp.asarray(rng.uniform(0.5, 2.0, size=x.size))
    np.testing.assert_allclose(
        fast.solve(other, y, w, 100), slow.solve(other, y, w, 100), rtol=1e-8, atol=1e-10
    )


# ----------------------------
# Fitting ragged data
# ----------------------------
def ragged_problem(seed=0, N=80, K=2, n=12, sigma=0.02):
    """Rows observed at their own random coordinates, from functions in the basis itself."""
    rng = np.random.default_rng(seed)
    basis = BSpline(n=n, domain=DOMAIN)
    G_true = rng.normal(size=(n, K))
    A_true = rng.normal(size=(N, K))
    rows, cols = [], []
    for i in range(N):
        n_i = rng.integers(20, 40)
        rows.append(np.full(n_i, i))
        cols.append(np.sort(rng.uniform(*DOMAIN, size=n_i)))
    rows, cols = np.concatenate(rows), np.concatenate(cols)
    Phi = np.asarray(basis.features(jnp.asarray(cols)))
    clean = np.sum(A_true[rows] * (Phi @ G_true), axis=1)
    y = clean + sigma * rng.normal(size=clean.size)
    data = Measurements(rows, cols, y, np.full(y.size, sigma**-2))
    return basis, data, A_true, G_true


def test_recovers_functions_from_ragged_data():
    basis, data, A_true, G_true = ragged_problem()
    model = FunctionalRobusta(2, Discrete(80), basis, robust_scale=5.0, conv_tol=1e-10)
    state, _ = model.fit(data, max_iter=500)
    assert model.fit_info.converged
    x = np.linspace(*DOMAIN, 400)
    Phi = np.asarray(basis.features(jnp.asarray(x)))
    truth = A_true @ (Phi @ G_true).T
    fit = np.asarray(state.row_coeffs) @ (Phi @ np.asarray(state.col_coeffs)).T
    assert np.sqrt(np.mean((fit - truth) ** 2)) < 0.01


@pytest.mark.filterwarnings("ignore::robusta_hmf.ConvergenceWarning")
def test_fast_fit_matches_generic_fit():
    basis, data, _, _ = ragged_problem(seed=3, N=30)
    kw = {"robust_scale": 5.0, "conv_tol": 1e-12}
    fast = FunctionalRobusta(2, Discrete(30), basis, **kw)
    slow = FunctionalRobusta(2, Discrete(30), BSpline(n=12, domain=DOMAIN, fast=False), **kw)
    s1, _ = fast.fit(data, max_iter=40, conv_check_cadence=1000)
    s2, _ = slow.fit(data, max_iter=40, conv_check_cadence=1000)
    x = jnp.asarray(np.linspace(*DOMAIN, 200))
    m1 = s1.row_coeffs @ (basis.features(x) @ s1.col_coeffs).T
    m2 = s2.row_coeffs @ (basis.features(x) @ s2.col_coeffs).T
    np.testing.assert_allclose(m1, m2, rtol=1e-7, atol=1e-8)


def test_knots_on_the_grid_reproduce_the_pixel_fit():
    """n = M + 2 splines with knots on an M-point grid span every vector on the grid, so
    with uniform weights the fit at the grid is the truncated SVD, as for a pixel basis."""
    rng = np.random.default_rng(7)
    N, M, K = 60, 25, 3
    grid = np.linspace(*DOMAIN, M)
    Y = rng.normal(size=(N, K)) @ rng.normal(size=(K, M)) + 0.1 * rng.normal(size=(N, M))
    rows, cols = np.meshgrid(np.arange(N), np.arange(M), indexing="ij")
    data = Measurements(rows.ravel(), grid[cols.ravel()], Y.ravel(), np.ones(N * M))
    basis = BSpline(n=M + 2, domain=DOMAIN, ridge=1e-10)
    model = FunctionalRobusta(K, Discrete(N), basis, robust=False, conv_tol=1e-10)
    state, _ = model.fit(data, max_iter=2000)
    assert model.fit_info.converged
    fit = np.asarray(state.row_coeffs) @ (basis.features(jnp.asarray(grid)) @ state.col_coeffs).T
    U, s, Vt = np.linalg.svd(Y, full_matrices=False)
    np.testing.assert_allclose(fit, (U[:, :K] * s[:K]) @ Vt[:K], atol=1e-6)


def test_rejects_negative_ridge():
    with pytest.raises(ValueError, match="ridge"):
        BSpline(n=6, domain=DOMAIN, ridge=-1.0)
