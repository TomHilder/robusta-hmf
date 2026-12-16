# test_functional_bspline2d.py
#
# The 2-D tensor-product B-spline basis (point values and box means), its block-tridiagonal
# column solve, and a ragged PSF-like toy fit with a Discrete row basis.

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.interpolate import BSpline as ScipyBSpline

from robusta_hmf.functional import (
    BSpline,
    BSpline2D,
    Discrete,
    FunctionalRobusta,
    Measurements,
    bspline2d,
)
from robusta_hmf.functional.bspline2d import cardinal_cubic, cardinal_cubic_integral

jax.config.update("jax_enable_x64", True)

DOMAIN = ((-3.0, 3.0), (-5.0, 4.0))


def uniform_points(rng, size, domain=DOMAIN):
    return np.stack([rng.uniform(*domain[a], size=size) for a in range(2)], axis=1)


def scipy_design(basis, x):
    """Dense tensor-product design from scipy's 1-D B-spline design matrices."""
    mats = []
    for a in range(2):
        ax = basis.axis(a)
        knots = ax.domain[0] + ax.spacing * (np.arange(ax.n + 4) - 3)
        mats.append(ScipyBSpline.design_matrix(x[:, a], knots, 3, extrapolate=True).toarray())
    return (mats[0][:, :, None] * mats[1][:, None, :]).reshape(x.shape[0], -1)


# ----------------------------
# The basis
# ----------------------------
def test_cardinal_integral_matches_quadrature():
    t = np.linspace(-1, 5, 601)
    fine = np.linspace(-1, 5, 600_001)
    cum = np.concatenate([[0], np.cumsum(np.asarray(cardinal_cubic(jnp.asarray(fine))))[:-1]])
    want = np.interp(t, fine, cum * (fine[1] - fine[0]))
    np.testing.assert_allclose(cardinal_cubic_integral(jnp.asarray(t)), want, atol=1e-5)


def test_point_values_match_scipy():
    basis = BSpline2D(n=(9, 7), domain=DOMAIN)
    x = uniform_points(np.random.default_rng(0), 300)
    op = basis.bind(jnp.asarray(x))
    assert op.P == (4, 4)
    np.testing.assert_allclose(op.design(), scipy_design(basis, x), atol=1e-12)


@pytest.mark.parametrize("box", [(0.4, 0.3), (1.6, 2.9)])
def test_box_means_match_quadrature(box):
    """Box means against a fine midpoint average of point values, also past the domain.

    (Point values are checked against scipy inside the domain; past it scipy extrapolates.)
    """
    basis = BSpline2D(n=(9, 7), domain=DOMAIN, box=box)
    rng = np.random.default_rng(1)
    x = uniform_points(rng, 40)
    x[0] = [DOMAIN[0][0], DOMAIN[1][1]]  # boxes reaching past the corner
    op = basis.bind(jnp.asarray(x))
    assert op.P == tuple(4 + int(np.ceil(box[a] / basis.axis(a).spacing)) for a in range(2))
    m = 200
    off = [(np.arange(m) + 0.5) / m * box[a] - box[a] / 2 for a in range(2)]
    grid = np.stack(np.meshgrid(*off, indexing="ij"), -1).reshape(-1, 2)
    point = basis.bind(jnp.asarray(x[:, None] + grid[None]).reshape(-1, 2), box=False).design()
    want = np.asarray(point).reshape(x.shape[0], grid.shape[0], -1).mean(1)
    np.testing.assert_allclose(op.design(), want, atol=2e-5)


def test_per_measurement_boxes():
    basis = BSpline2D(n=(9, 7), domain=DOMAIN)
    rng = np.random.default_rng(2)
    x = uniform_points(rng, 30)
    widths = np.tile([0.5, 1.2], (30, 1))
    widths[::3] = [1.1, 0.2]
    both = basis.bind(jnp.asarray(np.hstack([x, widths]))).design()
    for wid in ([0.5, 1.2], [1.1, 0.2]):
        sel = np.all(widths == wid, axis=1)
        one = BSpline2D(n=(9, 7), domain=DOMAIN, box=tuple(wid)).bind(jnp.asarray(x[sel]))
        np.testing.assert_allclose(both[sel], one.design(), atol=1e-12)


def test_adjoint_is_transpose_of_evaluate():
    rng = np.random.default_rng(3)
    op = BSpline2D(n=(8, 10), domain=DOMAIN, box=(1.0, 0.5)).bind(
        jnp.asarray(uniform_points(rng, 70))
    )
    c = jnp.asarray(rng.normal(size=(80, 3)))
    v = jnp.asarray(rng.normal(size=(70, 3)))
    assert abs(float(jnp.sum(op.evaluate(c) * v) - jnp.sum(c * op.adjoint(v)))) < 1e-10
    np.testing.assert_allclose(op.evaluate(c), op.design() @ c, atol=1e-12)


def test_gram_is_kronecker_of_axes():
    basis = BSpline2D(n=(6, 5), domain=DOMAIN)
    S = np.asarray(basis.gram())
    i, j, k, m = 7, 22, 3, 2  # (1, 2) with (4, 2) and (0, 3) with (0, 2)
    S0, S1 = (np.asarray(BSpline(n=basis.n[a], domain=DOMAIN[a]).gram()) for a in range(2))
    assert S[i, j] == pytest.approx(S0[1, 4] * S1[2, 2])
    assert S[k, m] == pytest.approx(S0[0, 0] * S1[3, 2])


def test_rejects_bad_points():
    basis = BSpline2D(n=(6, 6), domain=DOMAIN)
    with pytest.raises(ValueError, match="coordinates"):
        basis.check_points(np.zeros((5, 3)))
    with pytest.raises(ValueError, match="domain"):
        basis.check_points(np.array([[0.0, 4.5]]))


# ----------------------------
# The column step
# ----------------------------
@pytest.mark.parametrize("box", [None, (1.3, 0.7)])
def test_block_solve_matches_generic(box, monkeypatch):
    """The block-tridiagonal solve equals the dense minimum-norm solve on a full-rank system."""
    monkeypatch.setattr(bspline2d, "ASSEMBLY_CHUNK", 3000)  # several measurement chunks
    rng = np.random.default_rng(4)
    n_pts, K = 4000, 3
    points = jnp.asarray(uniform_points(rng, n_pts))
    op = BSpline2D(n=(11, 8), domain=DOMAIN, box=box).bind(points)
    dense = BSpline2D(n=(11, 8), domain=DOMAIN, box=box, fast=False).bind(points)
    other = jnp.asarray(rng.normal(size=(n_pts, K)))
    y, w = jnp.asarray(rng.normal(size=n_pts)), jnp.asarray(rng.uniform(0.1, 2, size=n_pts))
    fast, slow = op.solve(other, y, w, 100), dense.solve(other, y, w, 100)
    # Box means make some combinations weakly determined: coefficients agree to the
    # system's conditioning, the fitted values to round-off.
    scale = float(jnp.max(jnp.abs(slow)))
    np.testing.assert_allclose(fast, slow, rtol=0, atol=1e-6 * scale)
    fit = jnp.sum(other * op.evaluate(fast), 1)
    np.testing.assert_allclose(fit, jnp.sum(other * op.evaluate(slow), 1), atol=1e-9)


# ----------------------------
# A ragged PSF-like toy
# ----------------------------
PIX = (58.9, 176.8)  # pixel size (u, v)
WIN = (18, 12)  # window size in pixels
TOY_DOMAIN = ((-600.0, 600.0), (-1200.0, 1200.0))
COMPANION = (250.0, 500.0)  # offset of the faint companion from the star


def toy_functions(u, v):
    """Three true functions: a core, its u-derivative (a centroid shift), a broad halo."""
    core = np.exp(-0.5 * ((u / 50) ** 2 + (v / 150) ** 2))
    shift = -(u / 50) * core
    halo = (1 + (u / 150) ** 2 + (v / 400) ** 2) ** -1.5
    return np.stack([core, shift, halo], axis=-1)


def pixel_means(u, v, f=toy_functions, order=6):
    """Mean of ``f`` over pixels centred at ``(u, v)``, by Gauss–Legendre quadrature."""
    nodes, weights = np.polynomial.legendre.leggauss(order)
    du, dv = nodes * PIX[0] / 2, nodes * PIX[1] / 2
    out = 0.0
    for i in range(order):
        for j in range(order):
            out = out + weights[i] * weights[j] * f(u + du[i], v + dv[j])
    return out / 4


def psf_toy(n_windows=400, companion_frac=0.1, seed=0):
    """Windows of 18 × 12 pixels around stars at random sub-pixel phases.

    Pixel values are pixel means of ``Σₖ aₖ gₖ`` (fluxes over two decades), with
    Poisson-like noise (variance model + 10²). A fraction of the windows holds a faint
    companion (2% of the star's core flux) at `COMPANION`. Returns the measurements, the
    true row amplitudes, and a mask of the samples where the companion adds more than 5σ.
    """
    rng = np.random.default_rng(seed)
    iu = (np.arange(WIN[0]) - (WIN[0] - 1) / 2) * PIX[0]
    iv = (np.arange(WIN[1]) - (WIN[1] - 1) / 2) * PIX[1]
    gu, gv = (g.ravel() for g in np.meshgrid(iu, iv, indexing="ij"))
    phase = rng.uniform(-0.5, 0.5, size=(n_windows, 2)) * PIX
    u = (gu[None] - phase[:, :1]).ravel()
    v = (gv[None] - phase[:, 1:]).ravel()
    rows = np.repeat(np.arange(n_windows), gu.size)
    flux = 10 ** rng.uniform(3, 5, size=n_windows)
    A = flux[:, None] * np.stack(
        [
            np.ones(n_windows),
            np.clip(rng.normal(0, 0.2, n_windows), -0.5, 0.5),
            rng.uniform(0.02, 0.1, n_windows),
        ],
        axis=1,
    )
    clean = np.sum(A[rows] * pixel_means(u, v), axis=1)
    has_comp = rng.uniform(size=n_windows) < companion_frac
    comp = 0.02 * flux[rows] * has_comp[rows] * pixel_means(u, v, comp_f)[:, 0]
    var = np.maximum(clean, 0) + comp + 100.0
    y = clean + comp + np.sqrt(var) * rng.normal(size=u.size)
    data = Measurements(
        jnp.asarray(rows), jnp.asarray(np.stack([u, v], 1)), jnp.asarray(y), jnp.asarray(1 / var)
    )
    return data, A, comp > 5 * np.sqrt(var)


def comp_f(u, v):
    return toy_functions(u - COMPANION[0], v - COMPANION[1])[..., :1]


def toy_fit(data, n_windows, **kw):
    hu, hv = 40.0, 120.0
    n = tuple(round((hi - lo) / h) + 3 for (lo, hi), h in zip(TOY_DOMAIN, (hu, hv)))
    basis = BSpline2D(n=n, domain=TOY_DOMAIN, box=PIX, ridge=1e-8)
    model = FunctionalRobusta(
        rank=3, row_basis=Discrete(n_windows), col_basis=basis, robust_scale=3.0, **kw
    )
    model.fit(data, max_iter=300)
    return model, basis


def principal_angles_deg(X, Y):
    qx, _ = np.linalg.qr(X)
    qy, _ = np.linalg.qr(Y)
    s = np.clip(np.linalg.svd(qx.T @ qy, compute_uv=False), -1, 1)
    return np.degrees(np.arccos(s))


def test_psf_toy_recovers_functions_and_flags_companion():
    n_windows = 400
    data, _, comp_mask = psf_toy(n_windows)
    model, basis = toy_fit(data, n_windows)
    gu, gv = np.meshgrid(np.linspace(-500, 500, 81), np.linspace(-1000, 1000, 81), indexing="ij")
    grid = np.stack([gu.ravel(), gv.ravel()], 1)
    truth = toy_functions(grid[:, 0], grid[:, 1])
    fit = np.asarray(basis.point_values(model.state.col_coeffs, jnp.asarray(grid)))
    angles = principal_angles_deg(truth, fit)  # the halo direction is noise-limited
    assert angles[:2].max() < 2.0 and angles[2] < 8.0
    rw = np.asarray(model.robust_weights(data))
    assert comp_mask.sum() > 20
    assert np.median(rw[comp_mask]) < 0.3
    assert np.median(rw[~comp_mask]) > 0.9
