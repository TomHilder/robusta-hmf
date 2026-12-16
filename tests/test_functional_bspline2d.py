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
