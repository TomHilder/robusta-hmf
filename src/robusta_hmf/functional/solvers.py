# solvers.py

"""Step solvers shared by every basis."""

import jax
import jax.numpy as jnp
from jaxtyping import Array

from ..als import _min_norm_solve


def generic_solve(design: Array, other: Array, y: Array, w: Array) -> Array:
    """Minimum-norm weighted least squares for one axis's coefficients, densely.

    The model at measurement ``j`` is ``Σₗₖ design[j, l] · c[l, k] · other[j, k]``,
    linear in ``c``. This builds the full ``(n_coeffs·K)²`` normal equations
    and solves them with an eigenvalue cut-off (`als._min_norm_solve`), so a
    singular system -- a basis function no measurement touches, or a
    combination of functions that vanishes on every measurement -- returns the
    minimum-norm minimiser instead of failing.

    Parameters
    ----------
    design : Array, shape (n_points, n_coeffs)
        This axis's basis functions evaluated at each measurement.
    other : Array, shape (n_points, K)
        The other axis's functions evaluated at each measurement.
    y, w : Array, shape (n_points,)
        Values and total weights.

    Returns
    -------
    coeffs : Array, shape (n_coeffs, K)
    """
    n_points, n_coeffs = design.shape
    K = other.shape[1]
    X = (design[:, :, None] * other[:, None, :]).reshape(n_points, n_coeffs * K)
    M = X.T @ (w[:, None] * X)
    b = X.T @ (w * y)
    return _min_norm_solve(M, b).reshape(n_coeffs, K)


def banded_block_solve(D: Array, r: Array) -> Array:
    """Solve a symmetric block-banded system with block bandwidth 3.

    The system has ``n`` coefficient blocks of size ``K``. ``D[b, d]`` is the
    ``K × K`` block coupling coefficients ``b`` and ``b + d`` (``d = 0..3``);
    the blocks below the diagonal are their transposes. Coefficients are
    grouped three at a time, which makes the system block tridiagonal in
    ``3K × 3K`` blocks, and it is solved by block elimination (the block Thomas
    algorithm) in one forward and one backward scan: the cost is linear in
    ``n``. A coefficient whose row of the system is entirely zero (a basis
    function no measurement touches) gets a unit diagonal and a zero solution,
    as `als.solve_normal_equations` does for an empty row.

    Parameters
    ----------
    D : Array, shape (n, 4, K, K)
    r : Array, shape (n, K)

    Returns
    -------
    x : Array, shape (n, K)
    """
    n, _, K, _ = D.shape
    pad = (-n) % 3
    D = jnp.concatenate([D, jnp.zeros((pad, 4, K, K), D.dtype)])
    r = jnp.concatenate([r, jnp.zeros((pad, K), r.dtype)])
    n_s = (n + pad) // 3
    Ds = D.reshape(n_s, 3, 4, K, K)
    zero = jnp.zeros((n_s, K, K), D.dtype)

    def at(p, d):
        """Block (3i + p, 3i + p + d) for every super-block i; zero beyond the band."""
        return zero if d > 3 else Ds[:, p, d]

    # Diagonal super-blocks: rows 3i+p, columns 3i+q.
    diag = [[None] * 3 for _ in range(3)]
    for p in range(3):
        for q in range(3):
            diag[p][q] = at(p, q - p) if q >= p else jnp.swapaxes(at(q, p - q), -1, -2)
    S = jnp.block([[diag[p][q] for q in range(3)] for p in range(3)])  # (n_s, 3K, 3K)
    # Upper super-blocks: rows 3i+p, columns 3(i+1)+q, offset d = 3 + q − p.
    U = jnp.block([[at(p, 3 + q - p) for q in range(3)] for p in range(3)])  # (n_s, 3K, 3K)

    # Empty rows (and the padding): unit diagonal, zero right-hand side.
    lower = jnp.concatenate([jnp.zeros((1, 3 * K, 3 * K), D.dtype), U[:-1]], axis=0)
    row_mass = (
        jnp.abs(S).sum(-1) + jnp.abs(U).sum(-1) + jnp.abs(jnp.swapaxes(lower, -1, -2)).sum(-1)
    )
    empty = row_mass == 0
    S = S + jnp.where(empty[..., None], 1.0, 0.0) * jnp.eye(3 * K, dtype=D.dtype)
    rs = jnp.where(empty, 0.0, r.reshape(n_s, 3 * K))

    def forward(carry, inp):
        S_prev, z_prev, U_prev = carry
        S_i, r_i, U_i = inp
        L = jnp.linalg.solve(S_prev, U_prev).T  # U_prevᵀ S_prev⁻¹ (S_prev symmetric)
        S_t = S_i - L @ U_prev
        z = r_i - L @ z_prev
        return (S_t, z, U_i), (S_t, z)

    first = (S[0], rs[0], U[0])
    _, (S_rest, z_rest) = jax.lax.scan(forward, first, (S[1:], rs[1:], U[1:]))
    S_t = jnp.concatenate([S[:1], S_rest])
    z = jnp.concatenate([rs[:1], z_rest])

    def backward(x_next, inp):
        S_i, z_i, U_i = inp
        x = jnp.linalg.solve(S_i, z_i - U_i @ x_next)
        return x, x

    x_last = jnp.linalg.solve(S_t[-1], z[-1])
    _, x_rest = jax.lax.scan(backward, x_last, (S_t[:-1], z[:-1], U[:-1]), reverse=True)
    x = jnp.concatenate([x_rest, x_last[None]]).reshape(n_s * 3, K)
    return x[:n]
