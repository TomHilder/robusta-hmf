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
    """Solve a symmetric block-banded system.

    The system has ``n`` coefficient blocks of size ``K``. ``D[b, d]`` is the
    ``K × K`` block coupling coefficients ``b`` and ``b + d`` (``d = 0..p``, so
    the block bandwidth is ``p = D.shape[1] − 1``); the blocks below the diagonal
    are their transposes. Coefficients are grouped ``p`` at a time, which makes
    the system block tridiagonal in ``pK × pK`` blocks, and it is solved by block
    elimination (the block Thomas algorithm) in one forward and one backward
    scan: the cost is linear in ``n``. A coefficient whose row of the system is
    entirely zero (a basis function no measurement touches) gets a unit diagonal
    and a zero solution, as `als.solve_normal_equations` does for an empty row.

    Parameters
    ----------
    D : Array, shape (n, p + 1, K, K)
    r : Array, shape (n, K)

    Returns
    -------
    x : Array, shape (n, K)
    """
    n, b, K, _ = D.shape
    g = max(b - 1, 1)
    pad = (-n) % g
    D = jnp.concatenate([D, jnp.zeros((pad, b, K, K), D.dtype)])
    r = jnp.concatenate([r, jnp.zeros((pad, K), r.dtype)])
    n_s = (n + pad) // g
    Ds = D.reshape(n_s, g, b, K, K)
    zero = jnp.zeros((n_s, K, K), D.dtype)

    def at(p, d):
        """Block (gi + p, gi + p + d) for every super-block i; zero beyond the band."""
        return zero if d >= b else Ds[:, p, d]

    # Diagonal super-blocks: rows gi+p, columns gi+q.
    diag = [[None] * g for _ in range(g)]
    for p in range(g):
        for q in range(g):
            diag[p][q] = at(p, q - p) if q >= p else jnp.swapaxes(at(q, p - q), -1, -2)
    S = jnp.block([[diag[p][q] for q in range(g)] for p in range(g)])  # (n_s, gK, gK)
    # Upper super-blocks: rows gi+p, columns g(i+1)+q, offset d = g + q − p.
    U = jnp.block([[at(p, g + q - p) for q in range(g)] for p in range(g)])  # (n_s, gK, gK)
    G = g * K

    # Empty rows (and the padding): unit diagonal, zero right-hand side.
    lower = jnp.concatenate([jnp.zeros((1, G, G), D.dtype), U[:-1]], axis=0)
    row_mass = (
        jnp.abs(S).sum(-1) + jnp.abs(U).sum(-1) + jnp.abs(jnp.swapaxes(lower, -1, -2)).sum(-1)
    )
    empty = row_mass == 0
    S = S + jnp.where(empty[..., None], 1.0, 0.0) * jnp.eye(G, dtype=D.dtype)
    rs = jnp.where(empty, 0.0, r.reshape(n_s, G))
    return block_tridiagonal_solve(S, U, rs).reshape(n_s * g, K)[:n]


def block_tridiagonal_solve(S: Array, U: Array, r: Array) -> Array:
    """Solve a symmetric block-tridiagonal system by block elimination (block Thomas).

    Parameters
    ----------
    S : Array, shape (n, B, B)
        Diagonal blocks.
    U : Array, shape (n, B, B)
        ``U[i]`` couples block ``i`` to block ``i + 1`` (``U[-1]`` is ignored); the
        blocks below the diagonal are their transposes.
    r : Array, shape (n, B)

    Returns
    -------
    x : Array, shape (n, B)
    """

    def forward(carry, inp):
        S_prev, z_prev, U_prev = carry
        S_i, r_i, U_i = inp
        L = jnp.linalg.solve(S_prev, U_prev).T  # U_prevᵀ S_prev⁻¹ (S_prev symmetric)
        S_t = S_i - L @ U_prev
        z = r_i - L @ z_prev
        return (S_t, z, U_i), (S_t, z)

    first = (S[0], r[0], U[0])
    _, (S_rest, z_rest) = jax.lax.scan(forward, first, (S[1:], r[1:], U[1:]))
    S_t = jnp.concatenate([S[:1], S_rest])
    z = jnp.concatenate([r[:1], z_rest])

    def backward(x_next, inp):
        S_i, z_i, U_i = inp
        x = jnp.linalg.solve(S_i, z_i - U_i @ x_next)
        return x, x

    x_last = jnp.linalg.solve(S_t[-1], z[-1])
    _, x_rest = jax.lax.scan(backward, x_last, (S_t[:-1], z[:-1], U[:-1]), reverse=True)
    return jnp.concatenate([x_rest, x_last[None]])
