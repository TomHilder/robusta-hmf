"""Where the time goes in one iteration of the 1-D B-spline path, against the dense pixel path.

Synthetic stand-in for the Gaia DR4 mean-spectrum fit: N rows × M pixels, K functions, knots on
the pixel grid (n = M + 2 B-splines), so every measurement's coordinate repeats N times and
`BSpline.bind` returns an indexed `LocalBound`. Each piece of `engine.step` is jitted and timed on
its own (median of a few calls after compilation).

    uv run python docs/functional/checks/profile_bspline1d.py [N] [M] [K]
"""

import sys
import time

import jax

jax.config.update("jax_enable_x64", True)

import equinox as eqx
import jax.numpy as jnp
import numpy as np
from robusta_hmf.functional import BSpline, Discrete, Measurements
from robusta_hmf.functional.engine import make_layout, rotate
from robusta_hmf.functional.state import FunctionalState
from robusta_hmf.likelihoods import StudentTLikelihood

N = int(sys.argv[1]) if len(sys.argv) > 1 else 10_000
M = int(sys.argv[2]) if len(sys.argv) > 2 else 929
K = int(sys.argv[3]) if len(sys.argv) > 3 else 10
REPS = 3


def timed(f, *args):
    out = f(*args)
    jax.block_until_ready(out)
    ts = []
    for _ in range(REPS):
        t0 = time.perf_counter()
        jax.block_until_ready(f(*args))
        ts.append(time.perf_counter() - t0)
    return out, float(np.median(ts))


def profile(name, layout, state, gram, lik):
    w_step = eqx.filter_jit(
        lambda lay, s: lay.w_data * lik.weights_from_residuals(lay.residuals(s), lay.w_data)
    )
    row_step = eqx.filter_jit(lambda lay, s, Wt: lay.row_step(s, Wt))
    col_step = eqx.filter_jit(lambda lay, s, Wt: lay.col_step(s, Wt))
    rot = eqx.filter_jit(lambda s: rotate(s, gram))
    loss = eqx.filter_jit(
        lambda lay, s: lik.loss_from_residuals(lay.residuals(s), lay.w_data)
    )
    Wt, t_w = timed(w_step, layout, state)
    A, t_r = timed(row_step, layout, state, Wt)
    state = eqx.tree_at(lambda s: s.row_coeffs, state, A)
    G, t_c = timed(col_step, layout, state, Wt)
    state = eqx.tree_at(lambda s: s.col_coeffs, state, G)
    state, t_rot = timed(rot, state)
    _, t_l = timed(loss, layout, state)
    total = t_w + t_r + t_c + t_rot + t_l
    print(
        f"{name:10s} w-step {t_w:7.3f}  row {t_r:7.3f}  col {t_c:7.3f}  "
        f"rotate {t_rot:7.3f}  loss {t_l:7.3f}  total {total:7.3f} s"
    )
    return {"w": t_w, "row": t_r, "col": t_c, "rot": t_rot, "loss": t_l}


def main():
    rng = np.random.default_rng(0)
    x = np.arange(M, dtype=float)
    Y = rng.normal(size=(N, M))
    W = rng.uniform(0.5, 2.0, size=(N, M))
    A0 = jnp.asarray(rng.normal(size=(N, K)))
    lik = StudentTLikelihood(nu=1.0, scale=5.0)
    print(f"N = {N}, M = {M}, K = {K}, {N * M / 1e6:.1f}M measurements, {jax.devices()}")

    dense = make_layout(Measurements.from_matrix(Y, W), Discrete(N), Discrete(M))
    profile("pixel", dense, FunctionalState(A0, jnp.asarray(rng.normal(size=(M, K)))), None, lik)

    basis = BSpline(n=M + 2, domain=(x[0], x[-1]), ridge=1e-8)
    rows = np.repeat(np.arange(N), M)
    data = Measurements(jnp.asarray(rows), jnp.asarray(np.tile(x, N)), Y.ravel(), W.ravel())
    flat = make_layout(data, Discrete(N), basis)
    state = FunctionalState(A0, jnp.asarray(rng.normal(size=(M + 2, K))))
    profile("bspline", flat, state, basis.gram(), lik)


if __name__ == "__main__":
    main()
