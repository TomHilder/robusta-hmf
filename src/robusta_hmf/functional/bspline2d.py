"""Uniform cubic tensor-product B-splines on a 2-D domain, optionally averaged over a box.

The model value at a measurement is either the function at its coordinate or the function's
mean over a box (a detector pixel) centred there. Both are local: along each axis at most
``P = 4 + ceil(width / spacing)`` functions are non-zero at a measurement, so the column step of
the fit is block banded. Coefficients are ordered with axis 0 slow (index ``i₀ · n₁ + i₁``);
lines of axis 0 are grouped into super-blocks of ``P₀ − 1`` lines, which makes the normal
matrix block tridiagonal (`solvers.banded_block_solve`).
"""

import math

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jaxtyping import Array

from .bases import Basis, BoundBasis, BSpline, segment_table
from .solvers import banded_block_solve, generic_solve

#: Elements of the ``(cells, measurements, P₀P₁K)`` product the column-step assembly forms
#: at once; bounds its memory (2²⁴ doubles is 134 MB).
ASSEMBLY_CHUNK = 2**24


def cardinal_cubic(t: Array) -> Array:
    """The cardinal cubic B-spline on the knots 0, 1, 2, 3, 4; zero outside ``[0, 4]``."""
    j = jnp.floor(t)
    u = t - j
    u2, u3 = u * u, u * u * u
    piece = jnp.select(
        [j == 0, j == 1, j == 2, j == 3],
        [u3, -3 * u3 + 3 * u2 + 3 * u + 1, 3 * u3 - 6 * u2 + 4, (1 - u) ** 3],
        0.0,
    )
    return piece / 6


def cardinal_cubic_integral(t: Array) -> Array:
    """``∫₋∞ᵗ`` of `cardinal_cubic`: 0 below 0, 1 above 4, a quartic piece in between."""
    t = jnp.clip(t, 0.0, 4.0)
    j = jnp.clip(jnp.floor(t), 0, 3)
    u = t - j
    u2, u3, u4 = u * u, u * u * u, u * u * u * u
    return jnp.select(
        [j == 0, j == 1, j == 2],
        [
            u4 / 24,
            1 / 24 + (-0.75 * u4 + u3 + 1.5 * u2 + u) / 6,
            0.5 + (0.75 * u4 - 2 * u3 + 4 * u) / 6,
        ],
        23 / 24 + (1 - (1 - u) ** 4) / 24,
    )


def axis_values(x: Array, width: Array, lo: float, h: float, n: int, P: int):
    """First index and values of the ``P`` functions of one axis that can be non-zero.

    Function ``b`` is the cubic B-spline on the knots ``lo + (b − 3 + j) h``, ``j = 0..4``
    (as `BSpline`). With ``width > 0`` the value is the function's mean over
    ``[x − width/2, x + width/2]``, from the closed-form antiderivative; with ``width = 0``
    it is the value at ``x``. Indices outside ``[0, n)`` get the value zero.

    Returns
    -------
    first : Array, shape (n_points,), int32
        Index of the first of the ``P`` functions.
    vals : Array, shape (n_points, P)
    """
    s = (x - lo) / h
    ws = width / h
    first = jnp.floor(s - ws / 2)
    idx = first[:, None] + jnp.arange(P, dtype=x.dtype)[None, :]
    t = s[:, None] - idx + 3  # position within each function's support [0, 4]
    half = (ws / 2)[:, None] if jnp.ndim(ws) else ws / 2
    safe = jnp.where(half > 0, 2 * half, 1.0)
    box = (cardinal_cubic_integral(t + half) - cardinal_cubic_integral(t - half)) / safe
    vals = jnp.where(half > 0, box, cardinal_cubic(t))
    vals = jnp.where((idx >= 0) & (idx < n), vals, 0.0)
    return first.astype(jnp.int32), vals


class TensorBound(BoundBasis):
    """`BSpline2D` bound to its measurement coordinates.

    For each measurement and axis ``a``: ``first[a]``, the index of the first of the
    ``P[a]`` functions that can be non-zero there, and ``vals[a]``, their values.
    Coefficients are addressed on an extended grid padded by ``P[a]`` on each side, so
    indices that fall outside the basis need no masking (their values are zero).
    ``cells`` is a `segment_table` of the measurements by the cell ``(first₀, first₁)``:
    every measurement in a cell touches the same ``P₀ × P₁`` functions, which turns the
    normal-matrix assembly into dense batched products.
    """

    first0: Array
    first1: Array
    vals0: Array
    vals1: Array
    cells: Array | None
    n: tuple[int, int] = eqx.field(static=True)
    P: tuple[int, int] = eqx.field(static=True)
    fast: bool = eqx.field(static=True, default=True)
    ridge: float = eqx.field(static=True, default=0.0)

    @property
    def n_coeffs(self) -> int:
        return self.n[0] * self.n[1]

    @property
    def _ext(self) -> tuple[int, int]:
        return self.n[0] + 2 * self.P[0], self.n[1] + 2 * self.P[1]

    def _flat(self, p0: int, p1: int) -> Array:
        """Extended flat coefficient index of local function ``(p0, p1)`` per measurement."""
        E1 = self._ext[1]
        return (self.first0 + self.P[0] + p0) * E1 + (self.first1 + self.P[1] + p1)

    def _extend(self, coeffs: Array) -> Array:
        (n0, n1), (P0, P1) = self.n, self.P
        X = coeffs.reshape(n0, n1, -1)
        return jnp.pad(X, ((P0, P0), (P1, P1), (0, 0))).reshape(-1, coeffs.shape[1])

    def _crop(self, Xe: Array) -> Array:
        (n0, n1), (P0, P1), (E0, E1) = self.n, self.P, self._ext
        X = Xe.reshape(E0, E1, -1)[P0 : P0 + n0, P1 : P1 + n1]
        return X.reshape(n0 * n1, -1)

    def evaluate(self, coeffs: Array) -> Array:
        Xe = self._extend(coeffs)
        out = jnp.zeros((self.first0.shape[0], coeffs.shape[1]), coeffs.dtype)
        for p0 in range(self.P[0]):
            for p1 in range(self.P[1]):
                v = self.vals0[:, p0] * self.vals1[:, p1]
                out = out + v[:, None] * Xe[self._flat(p0, p1)]
        return out

    def adjoint(self, values: Array) -> Array:
        E0, E1 = self._ext
        out = jnp.zeros((E0 * E1, values.shape[1]), values.dtype)
        for p0 in range(self.P[0]):
            for p1 in range(self.P[1]):
                v = self.vals0[:, p0] * self.vals1[:, p1]
                out = out.at[self._flat(p0, p1)].add(v[:, None] * values)
        return self._crop(out)

    def design_rows(self, start: int, stop: int) -> Array:
        E0, E1 = self._ext
        rows = jnp.arange(stop - start)
        dense = jnp.zeros((stop - start, E0 * E1), self.vals0.dtype)
        for p0 in range(self.P[0]):
            for p1 in range(self.P[1]):
                v = self.vals0[start:stop, p0] * self.vals1[start:stop, p1]
                dense = dense.at[rows, self._flat(p0, p1)[start:stop]].add(v)
        return self._crop(dense.T).T

    def design(self) -> Array:
        return self.design_rows(0, self.first0.shape[0])

    def solve(self, other: Array, y: Array, w: Array, other_n: int) -> Array:
        """Block-tridiagonal least squares; the generic dense solve when ``fast`` is False.

        With ``ridge > 0``, ``ridge`` times the mean diagonal entry of the normal
        matrix is added to its diagonal.
        """
        if not self.fast or self.cells is None:
            return generic_solve(self.design(), other, y, w)
        (n0, n1), K = self.n, other.shape[1]
        D, rhs = self.normal_blocks(other, y, w)
        if self.ridge:
            diag = jnp.diagonal(D[:, 0], axis1=-2, axis2=-1)
            D = D.at[:, 0].add(self.ridge * jnp.mean(diag) * jnp.eye(n1 * K, dtype=D.dtype))
        x = banded_block_solve(D, rhs.reshape(n0, n1 * K))
        return x.reshape(n0 * n1, K)

    def normal_blocks(self, other: Array, y: Array, w: Array) -> tuple[Array, Array]:
        """Normal equations as line blocks for `solvers.banded_block_solve`.

        Returns ``D`` of shape ``(n₀, P₀, n₁K, n₁K)``, where ``D[i, d]`` couples the
        coefficients on line ``i`` of axis 0 with those on line ``i + d``, and the
        right-hand side ``(n₀, n₁, K)``.
        """
        (n0, n1), (P0, P1), (E0, E1) = self.n, self.P, self._ext
        K = other.shape[1]
        C0, C1, L = self.cells.shape
        Q = P0 * P1 * K
        n_pts = other.shape[0]
        Lc = int(max(1, min(L, ASSEMBLY_CHUNK // (C1 * Q))))
        padL = (-L) % Lc
        table = jnp.concatenate([self.cells, jnp.full((C0, C1, padL), n_pts, jnp.int32)], -1)
        table = table.reshape(C0, C1, -1, Lc).transpose(0, 2, 1, 3)  # (C0, nL, C1, Lc)

        def get(x, rows):
            return x.at[rows].get(mode="fill", fill_value=0)

        def chunk_products(acc, rows):
            a, ww, yy = get(other, rows), get(w, rows), get(y, rows)
            v0, v1 = get(self.vals0, rows), get(self.vals1, rows)
            Z = v0[..., :, None, None] * v1[..., None, :, None] * a[..., None, None, :]
            Z = Z.reshape(C1, Lc, Q)
            C = acc[0] + jnp.einsum("clq,clr->cqr", ww[..., None] * Z, Z)
            c = acc[1] + jnp.einsum("cl,clq->cq", ww * yy, Z)
            return (C, c), None

        def line(carry, inp):
            band, rhs = carry
            c0, rows = inp
            init = (jnp.zeros((C1, Q, Q), other.dtype), jnp.zeros((C1, Q), other.dtype))
            (C, c), _ = jax.lax.scan(chunk_products, init, rows)
            C = C.reshape(C1, P0, P1, K, P0, P1, K)
            c = c.reshape(C1, P0, P1, K)
            local = jnp.zeros((P0, 2 * P0 - 1, E1, 2 * P1 - 1, K, K), other.dtype)
            local_r = jnp.zeros((P0, E1, K), other.dtype)
            for p0 in range(P0):
                for p1 in range(P1):
                    blk = jnp.transpose(C[:, p0, p1], (2, 0, 3, 1, 4))  # (P0', C1, P1', K, K)
                    local = local.at[
                        p0,
                        P0 - 1 - p0 : 2 * P0 - 1 - p0,
                        p1 : p1 + C1,
                        P1 - 1 - p1 : 2 * P1 - 1 - p1,
                    ].add(blk)
                    local_r = local_r.at[p0, p1 : p1 + C1].add(c[:, p0, p1])
            start = (c0, 0, 0, 0, 0, 0)
            band = jax.lax.dynamic_update_slice(
                band, jax.lax.dynamic_slice(band, start, local.shape) + local, start
            )
            rhs = jax.lax.dynamic_update_slice(
                rhs, jax.lax.dynamic_slice(rhs, (c0, 0, 0), local_r.shape) + local_r, (c0, 0, 0)
            )
            return (band, rhs), None

        band = jnp.zeros((E0, 2 * P0 - 1, E1, 2 * P1 - 1, K, K), other.dtype)
        rhs = jnp.zeros((E0, E1, K), other.dtype)
        (band, rhs), _ = jax.lax.scan(line, (band, rhs), (jnp.arange(C0), table))
        band = band[P0 : P0 + n0, P0 - 1 :, P1 : P1 + n1]  # (n0, P0, n1, 2P1 − 1, K, K)
        rhs = rhs[P0 : P0 + n0, P1 : P1 + n1]

        # Line blocks: entry (v, v + e − (P1 − 1)) of D[i, d] is band[i, d, v, e].
        rows = jnp.arange(n1)[:, None]
        cols = rows + jnp.arange(2 * P1 - 1)[None, :]
        dense = jnp.zeros((n0, P0, n1, n1 + 2 * (P1 - 1), K, K), other.dtype)
        dense = dense.at[:, :, rows, cols].set(band)[:, :, :, P1 - 1 : P1 - 1 + n1]
        D = dense.transpose(0, 1, 2, 4, 3, 5).reshape(n0, P0, n1 * K, n1 * K)
        return D, rhs


class BSpline2D(Basis):
    """Uniform cubic tensor-product B-splines on a 2-D data domain.

    The functions are ``B⁰_i(x₀) B¹_j(x₁)``, with ``B^a`` the cubic B-splines of
    `BSpline` (``n[a]`` functions on ``domain[a]``), and coefficient ``i · n₁ + j``.
    Column coordinates are ``(n_points, 2)`` arrays ``(x₀, x₁)``.

    With ``box = (w₀, w₁)`` the value at a measurement is the function's **mean** over
    the box ``[x₀ ± w₀/2] × [x₁ ± w₁/2]`` (for example a detector pixel), exactly,
    from the B-splines' antiderivative. Per-measurement boxes are given as
    ``(n_points, 4)`` coordinates ``(x₀, x₁, w₀, w₁)`` instead (``box`` then fixes the
    largest width the basis expects, which sets the number of non-zero functions; it
    defaults to the widths of the bound coordinates). The box centres must lie in the
    domain; a box reaching past it sees only the functions that exist there.

    The column step is block tridiagonal in super-blocks of ``(P₀ − 1) · n₁ · K``
    unknowns (``P₀ = 4 + ceil(w₀ / h₀)``), so put the axis with fewer functions second.

    Parameters
    ----------
    n : (int, int)
        Number of functions on each axis (at least 4).
    domain : ((float, float), (float, float))
        The ranges the coordinates cover on each axis.
    box : (float, float) or None, default=None
        Box widths on each axis; None for point values.
    fast : bool, default=True
        Use the block-tridiagonal solve. With False the generic dense solver is used:
        for testing on small problems only.
    ridge : float, default=0.0
        Relative ridge of the block solve (see `TensorBound.solve`). Box averaging over
        about an integer number of knot spacings makes some coefficient combinations
        nearly invisible; use a small value (e.g. 1e-8) then.
    """

    n: tuple[int, int] = eqx.field(static=True, converter=lambda n: tuple(int(v) for v in n))
    domain: tuple[tuple[float, float], tuple[float, float]] = eqx.field(
        static=True, converter=lambda d: tuple((float(lo), float(hi)) for lo, hi in d)
    )
    box: tuple[float, float] | None = eqx.field(
        static=True,
        default=None,
        converter=lambda b: None if b is None else tuple(float(v) for v in b),
    )
    fast: bool = eqx.field(static=True, default=True)
    ridge: float = eqx.field(static=True, default=0.0)

    def __check_init__(self):
        for a in range(2):
            self.axis(a)  # validates
        if self.box is not None and not all(b >= 0 for b in self.box):
            raise ValueError(f"box widths must be >= 0, got {self.box}.")
        if not self.ridge >= 0:
            raise ValueError(f"ridge must be >= 0, got {self.ridge}.")

    def axis(self, a: int) -> BSpline:
        """The 1-D `BSpline` of axis ``a``."""
        return BSpline(n=self.n[a], domain=self.domain[a])

    @property
    def n_coeffs(self) -> int:
        return self.n[0] * self.n[1]

    def _widths(self, points: Array) -> tuple[Array, Array]:
        if points.shape[1] == 4:
            return points[:, 2], points[:, 3]
        w = (0.0, 0.0) if self.box is None else self.box
        zero = jnp.zeros((), points.dtype)
        return zero + w[0], zero + w[1]

    def _P(self, points: Array) -> tuple[int, int]:
        widths = self._widths(points)
        P = []
        for a in range(2):
            wmax = float(jnp.max(widths[a])) if points.shape[0] else 0.0
            if self.box is not None:
                wmax = max(wmax, float(self.box[a]))
            P.append(4 + math.ceil(wmax / self.axis(a).spacing - 1e-12))
        return P[0], P[1]

    def bind(self, points: Array, box: bool = True) -> TensorBound:
        """`TensorBound` for ``points``; with ``box=False`` point values (no box average)."""
        x = jnp.asarray(points)
        x = x.astype(x.dtype if jnp.issubdtype(x.dtype, jnp.floating) else jnp.zeros(()).dtype)
        if box:
            widths, P = self._widths(x), self._P(x)
        else:
            widths, P = (jnp.zeros((), x.dtype),) * 2, (4, 4)
        firsts, vals = [], []
        for a in range(2):
            ax = self.axis(a)
            f, v = axis_values(x[:, a], widths[a], ax.domain[0], ax.spacing, ax.n, P[a])
            firsts.append(f)
            vals.append(v)
        C1 = self.n[1] + P[1]
        cell = (np.asarray(firsts[0]) + P[0]) * C1 + (np.asarray(firsts[1]) + P[1])
        n_cells = (self.n[0] + P[0]) * C1
        cells = segment_table(cell, n_cells, max_pad=np.inf)
        if cells is not None:
            cells = cells.reshape(self.n[0] + P[0], C1, -1)
        n = (self.n[0], self.n[1])
        return TensorBound(*firsts, *vals, cells, n, P, self.fast, self.ridge)

    def point_values(self, coeffs: Array, points: Array) -> Array:
        """The expanded functions at ``points`` ``(n_points, 2)``, without box averaging."""
        return self.bind(jnp.asarray(points)[:, :2], box=False).evaluate(coeffs)

    def gram(self) -> Array:
        """``∫∫[domain] H_m H_m′``: the Kronecker product of the two axes' Gram matrices."""
        return jnp.kron(self.axis(0).gram(), self.axis(1).gram())

    def domain_values(self, coeffs: Array) -> Array:
        g0 = jnp.linspace(*self.domain[0], 2 * self.n[0], dtype=coeffs.dtype)
        g1 = jnp.linspace(*self.domain[1], 2 * self.n[1], dtype=coeffs.dtype)
        grid = jnp.stack([a.ravel() for a in jnp.meshgrid(g0, g1, indexing="ij")], axis=1)
        return self.point_values(coeffs, grid)

    def check_points(self, points) -> None:
        x = np.asarray(points)
        if x.ndim != 2 or x.shape[1] not in (2, 4):
            raise ValueError(
                "A BSpline2D axis needs (n, 2) coordinates (x0, x1) or (n, 4) "
                f"(x0, x1, w0, w1), got shape {x.shape}."
            )
        for a in range(2):
            lo, hi = self.domain[a]
            tol = 1e-9 * (hi - lo)
            if x.size and (x[:, a].min() < lo - tol or x[:, a].max() > hi + tol):
                raise ValueError(
                    f"Coordinates on axis {a} must lie in the BSpline2D domain [{lo}, {hi}], "
                    f"got range [{x[:, a].min()}, {x[:, a].max()}]."
                )
        if x.shape[1] == 4 and x.size and x[:, 2:].min() < 0:
            raise ValueError("Box widths must be >= 0.")
