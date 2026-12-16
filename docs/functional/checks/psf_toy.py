"""PSF-like toy for `BSpline2D`: ragged box-integrated windows, Poisson-like noise, companions.

Fits the toy of `tests/test_functional_bspline2d.py` (K = 3, 18 × 12-pixel windows at random
sub-pixel phases, pixel-mean measurements, a faint companion in 10% of the windows) and plots
(1) the true functions against the fitted ones, mapped onto the truth by the 3 × 3 linear map
that best matches them on a grid (the fit fixes the subspace, not the basis within it), and
(2) the robust weights in a window with a companion.

    uv run python docs/functional/checks/psf_toy.py [n_windows]
"""

import sys
from pathlib import Path

import jax

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LogNorm, SymLogNorm

sys.path.insert(0, str(Path(__file__).parents[3] / "tests"))
from test_functional_bspline2d import (  # noqa: E402
    principal_angles_deg,
    psf_toy,
    toy_fit,
    toy_functions,
)

OUT = Path(__file__).parent / "figs"
N_WINDOWS = int(sys.argv[1]) if len(sys.argv) > 1 else 400


def main():
    OUT.mkdir(exist_ok=True)
    data, A_true, comp_mask = psf_toy(N_WINDOWS)
    model, basis = toy_fit(data, N_WINDOWS)
    print(f"iterations {int(model.state.it)}, converged {model.fit_info.converged}")

    gu, gv = np.meshgrid(np.linspace(-520, 520, 105), np.linspace(-1040, 1040, 105), indexing="ij")
    grid = np.stack([gu.ravel(), gv.ravel()], 1)
    truth = toy_functions(grid[:, 0], grid[:, 1])
    fit = np.asarray(basis.point_values(model.state.col_coeffs, jnp.asarray(grid)))
    print("principal angles (deg):", principal_angles_deg(truth, fit))
    T, *_ = np.linalg.lstsq(fit, truth, rcond=None)
    mapped = fit @ T

    rw = np.asarray(model.robust_weights(data))
    print(
        f"median robust weight: companion samples {np.median(rw[comp_mask]):.3f} "
        f"({comp_mask.sum()}), others {np.median(rw[~comp_mask]):.3f}"
    )

    ext = [gv.min(), gv.max(), gu.min(), gu.max()]
    fig, axes = plt.subplots(3, 3, figsize=(9, 9), sharex=True, sharey=True)
    for k in range(3):
        peak = np.abs(truth[:, k]).max()
        norm = SymLogNorm(linthresh=1e-4 * peak, vmin=-peak, vmax=peak)
        for j, img in enumerate((truth[:, k], mapped[:, k], mapped[:, k] - truth[:, k])):
            im = axes[k, j].imshow(
                img.reshape(gu.shape),
                origin="lower",
                extent=ext,
                aspect="auto",
                cmap="RdBu_r",
                norm=norm,
            )
        fig.colorbar(im, ax=axes[k], shrink=0.8)
    for ax in axes[-1]:
        ax.set_xlabel("v (mas)")
    for ax in axes[:, 0]:
        ax.set_ylabel("u (mas)")
    fig.savefig(OUT / "psf_toy_functions.png", dpi=110)

    rows = np.asarray(data.row)
    w_comp = np.argmax(np.bincount(rows[comp_mask]))  # the most affected window
    sel = rows == w_comp
    col = np.asarray(data.col)[sel]
    fig, axes = plt.subplots(1, 2, figsize=(9, 4.2), sharey=True)
    sc = axes[0].scatter(
        col[:, 1],
        col[:, 0],
        c=np.asarray(data.y)[sel],
        s=40,
        marker="s",
        norm=LogNorm(vmin=10, vmax=np.asarray(data.y)[sel].max()),
        cmap="viridis",
    )
    fig.colorbar(sc, ax=axes[0], label="pixel value")
    sc = axes[1].scatter(
        col[:, 1], col[:, 0], c=rw[sel], s=40, marker="s", vmin=0, vmax=1, cmap="magma"
    )
    fig.colorbar(sc, ax=axes[1], label="robust weight")
    for ax in axes:
        ax.set_xlabel("v (mas)")
    axes[0].set_ylabel("u (mas)")
    fig.tight_layout()
    fig.savefig(OUT / "psf_toy_weights.png", dpi=110)


if __name__ == "__main__":
    main()
