"""Per-iteration cost of FunctionalRobusta with a box-integrated `BSpline2D` at Gaia PSF scale.

Windows of 18 × 12 pixels (58.9 × 176.8 mas) at random sub-pixel phases, knots every 20 mas in
u over |u| < 640 and every 60 mas in v over |v| < 1800 (67 × 63 = 4,221 functions, 7 × 7
non-zero per pixel mean), K functions, a `Discrete` row basis (one row per window). Each piece
of an iteration is jitted and timed on its own (median of a few calls after compilation); the
column step is split into the normal-matrix assembly and the block-tridiagonal solve.

    uv run python docs/functional/checks/time_bspline2d.py [n_measurements] [K]
"""

import resource
import sys
import time

import jax

jax.config.update("jax_enable_x64", True)

import equinox as eqx
import jax.numpy as jnp
import numpy as np
from robusta_hmf.functional import BSpline2D, Discrete, Measurements
from robusta_hmf.functional.engine import make_layout, rotate
from robusta_hmf.functional.solvers import banded_block_solve
from robusta_hmf.functional.state import FunctionalState
from robusta_hmf.likelihoods import StudentTLikelihood

N_MEAS = int(float(sys.argv[1])) if len(sys.argv) > 1 else 1_000_000
K = int(sys.argv[2]) if len(sys.argv) > 2 else 10
PIX = (58.9, 176.8)
WIN = (18, 12)
REPS = 2


def timed(f, *args):
    t0 = time.perf_counter()
    out = jax.block_until_ready(f(*args))
    first = time.perf_counter() - t0
    ts = []
    for _ in range(REPS):
        t0 = time.perf_counter()
        jax.block_until_ready(f(*args))
        ts.append(time.perf_counter() - t0)
    return out, float(np.median(ts)), first


def windows(n_windows, rng):
    iu = (np.arange(WIN[0]) - (WIN[0] - 1) / 2) * PIX[0]
    iv = (np.arange(WIN[1]) - (WIN[1] - 1) / 2) * PIX[1]
    gu, gv = (g.ravel() for g in np.meshgrid(iu, iv, indexing="ij"))
    phase = rng.uniform(-0.5, 0.5, size=(n_windows, 2)) * PIX
    u = (gu[None] - phase[:, :1]).ravel()
    v = (gv[None] - phase[:, 1:]).ravel()
    return np.repeat(np.arange(n_windows), gu.size), np.stack([u, v], 1)


def main():
    rng = np.random.default_rng(0)
    n_windows = N_MEAS // (WIN[0] * WIN[1])
    rows, col = windows(n_windows, rng)
    n = rows.size
    y = rng.normal(size=n)
    w = rng.uniform(0.5, 2.0, size=n)
    basis = BSpline2D(n=(67, 63), domain=((-640, 640), (-1800, 1800)), box=PIX, ridge=1e-8)
    print(f"{n / 1e6:.1f}M measurements, {n_windows} windows, M = {basis.n_coeffs}, K = {K}")

    t0 = time.perf_counter()
    data = Measurements(jnp.asarray(rows), jnp.asarray(col), jnp.asarray(y), jnp.asarray(w))
    layout = make_layout(data, Discrete(n_windows), basis)
    jax.block_until_ready(layout.col_op.vals0)
    t_bind = time.perf_counter() - t0
    op = layout.col_op
    print(f"bind {t_bind:.2f} s, P = {op.P}, cell table {op.cells.shape}")

    state = FunctionalState(
        jnp.asarray(rng.normal(size=(n_windows, K))),
        jnp.asarray(rng.normal(size=(basis.n_coeffs, K)) * 1e-2),
    )
    lik = StudentTLikelihood(nu=1.0, scale=3.0)
    gram = basis.gram()

    w_step = eqx.filter_jit(
        lambda lay, s: lay.w_data * lik.weights_from_residuals(lay.residuals(s), lay.w_data)
    )
    row_step = eqx.filter_jit(lambda lay, s, Wt: lay.row_step(s, Wt))
    assemble = eqx.filter_jit(
        lambda lay, s, Wt: lay.col_op.normal_blocks(lay.row_values(s), lay.y, Wt)
    )
    solve = jax.jit(banded_block_solve)
    rot = eqx.filter_jit(lambda s: rotate(s, gram))
    loss = eqx.filter_jit(lambda lay, s: lik.loss_from_residuals(lay.residuals(s), lay.w_data))

    res = {}
    Wt, res["w-step"], c_w = timed(w_step, layout, state)
    A, res["row step"], c_r = timed(row_step, layout, state, Wt)
    state = eqx.tree_at(lambda s: s.row_coeffs, state, A)
    (D, rhs), res["col assembly"], c_a = timed(assemble, layout, state, Wt)
    n0, n1 = basis.n
    x, res["col solve"], c_s = timed(solve, D, rhs.reshape(n0, n1 * K))
    state = eqx.tree_at(lambda s: s.col_coeffs, state, x.reshape(-1, K))
    state, res["rotate"], _ = timed(rot, state)
    _, res["loss"], _ = timed(loss, layout, state)
    total = sum(res.values())
    for k, v in res.items():
        print(f"  {k:13s} {v:8.3f} s")
    print(f"  {'total':13s} {total:8.3f} s")
    print(f"first calls (compile + run): row {c_r:.1f} s, assembly {c_a:.1f} s, solve {c_s:.1f} s")
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**30  # bytes on macOS
    print(f"peak RSS {peak:.1f} GB")


if __name__ == "__main__":
    main()
