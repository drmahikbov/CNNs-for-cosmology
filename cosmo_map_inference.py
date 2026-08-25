"""
Shared helpers for DarkMatterMaps: handcrafted summaries (NumPy vs TensorFlow),
Gaussian summary likelihood on a parameter grid, and posterior plotting.

**Two handcrafted summary implementations**

- ``summary_handcrafted_numpy``: pure NumPy, for Part 2 exploration and pedagogy.
- ``summary_handcrafted_tf``: ``@tf.function`` TensorFlow implementation — this is
  the **canonical** version for Part 3.2 / 3.3 (DeepGM) so band-powers and moments
  match what the mixture density trains on.

Use ``summary_handcrafted_tf_as_numpy`` for numpy map batches when feeding 3.2-style
loops or ``obs``. Pass ``summary_handcrafted_tf`` to ``DeepGM(..., summary_generator=...)``.

Run ``python cosmo_map_inference.py`` for a quick NumPy vs TF summary sanity check.
"""

from __future__ import annotations

import numpy as np
import tensorflow as tf
import tensorflow_probability as tfp
from tqdm import tqdm


def enable_gpu_memory_growth() -> list:
    """Colab/CUDA: let TF allocate GPU memory on demand instead of all at once.

    Call right after importing TF (before any op runs). Returns the visible GPUs.
    """
    gpus = tf.config.list_physical_devices("GPU")
    for gpu in gpus:
        try:
            tf.config.experimental.set_memory_growth(gpu, True)
        except (RuntimeError, ValueError):
            pass  # already initialized; growth can no longer be changed
    return gpus


def _check_grads(grads, variables, context: str = "") -> None:
    """Raise if any gradient is None instead of silently dropping variables.

    Runs at tf.function trace time (None-ness is structural), so it costs nothing
    per step.
    """
    missing = [v.name for g, v in zip(grads, variables) if g is None]
    if missing:
        raise ValueError(
            f"No gradient for {missing}"
            + (f" while training {context}" if context else "")
            + "; a silent skip here would fake successful training."
        )

# ---------------------------------------------------------------------------
# Prior / fiducial (same rectangle as the notebook)
# ---------------------------------------------------------------------------

PRIOR_LOW = np.array([0.1, 0.4], dtype=np.float32)
PRIOR_HIGH = np.array([0.5, 1.2], dtype=np.float32)
PARAM_FID = np.array([0.25, 0.84], dtype=np.float32)

# If False, ``plot_posterior_3d`` returns immediately (no figure). Set True in the
# notebook via ``cosmo_map_inference.SHOW_POSTERIOR_3D = True``, or pass ``show=True``.
SHOW_POSTERIOR_3D = False

N_BINS_HANDCRAFTED = 6
HANDCRAFTED_SUMMARY_DIM = N_BINS_HANDCRAFTED + 3
HANDCRAFTED_SUMMARY_NAMES = (
    [f"logP_bin_{i + 1}" for i in range(N_BINS_HANDCRAFTED)]
    + ["std", "skew", "excess_kurtosis"]
)


# ---------------------------------------------------------------------------
# Multipole grid + NumPy summaries (Part 2)
# ---------------------------------------------------------------------------


def ell_grid_rfft(npix: int = 64, angle: float = 50.0) -> np.ndarray:
    """Multipole grid matching np.fft.rfft2 layout: shape (npix, npix//2+1)."""
    lx = np.fft.rfftfreq(npix) * npix * (360.0 / angle)
    ly = np.fft.fftfreq(npix) * npix * (360.0 / angle)
    return np.sqrt(lx[None, :] ** 2 + ly[:, None] ** 2)


def as_batch_maps(fields) -> np.ndarray:
    """Convert maps to shape (n_maps, 64, 64). Handles TensorFlow tensors too."""
    if hasattr(fields, "numpy"):
        fields = fields.numpy()
    arr = np.asarray(fields)
    if arr.ndim == 2:
        arr = arr[None, :, :]
    if arr.ndim == 4 and arr.shape[-1] == 1:
        arr = arr[..., 0]
    if arr.ndim != 3:
        raise ValueError(
            f"Expected (64,64), (n,64,64), or (n,64,64,1); got {arr.shape}"
        )
    return arr


def summary_handcrafted_numpy(
    GRF_field,
    n_bins: int = N_BINS_HANDCRAFTED,
    angle: float = 50.0,
    eps: float = 1e-20,
) -> np.ndarray:
    """Compress maps into (n_maps, n_bins + 3) summaries — pure NumPy (Part 2)."""
    maps = as_batch_maps(GRF_field).astype(np.float64)
    n_maps, npix, _ = maps.shape

    ell = ell_grid_rfft(npix=npix, angle=angle)
    ft = np.fft.rfft2(maps, axes=(1, 2)) / (npix**2)
    power = np.abs(ft) ** 2

    positive = ell > 0
    edges = np.geomspace(ell[positive].min(), ell.max(), n_bins + 1)

    band_features = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        mask = (ell >= lo) & (ell < hi)
        band_power = power[:, mask].mean(axis=1)
        band_features.append(np.log(band_power + eps))
    band_features = np.vstack(band_features).T

    centered = maps - maps.mean(axis=(1, 2), keepdims=True)
    std = centered.std(axis=(1, 2)) + eps
    z = centered / std[:, None, None]
    skew = np.mean(z**3, axis=(1, 2))
    excess_kurtosis = np.mean(z**4, axis=(1, 2)) - 3.0

    return np.column_stack([band_features, std, skew, excess_kurtosis])


# ---------------------------------------------------------------------------
# TensorFlow summaries (DeepGM + canonical inference path)
# ---------------------------------------------------------------------------

NPIX_TF = 64
ANGLE_TF = 50.0
N_BINS_TF = N_BINS_HANDCRAFTED
EPS_TF = tf.constant(1e-20, dtype=tf.float32)

_ell_tf = ell_grid_rfft(NPIX_TF, ANGLE_TF)
_edges_tf = np.geomspace(_ell_tf[_ell_tf > 0].min(), _ell_tf.max(), N_BINS_TF + 1)
_band_masks_np = np.stack(
    [
        (_ell_tf >= lo) & (_ell_tf < hi)
        for lo, hi in zip(_edges_tf[:-1], _edges_tf[1:])
    ]
).astype(np.float32)

BAND_MASKS = tf.constant(_band_masks_np)
BAND_NORMS = tf.constant(_band_masks_np.sum(axis=(1, 2)), dtype=tf.float32)


@tf.function(
    input_signature=[tf.TensorSpec(shape=[None, 64, 64, 1], dtype=tf.float32)]
)
def summary_handcrafted_tf(maps: tf.Tensor) -> tf.Tensor:
    """Maps (N, 64, 64, 1) -> summaries (N, 9). Use with DeepGM / autograph."""
    m = tf.squeeze(maps, axis=-1)

    norm = tf.constant(float(NPIX_TF**2), dtype=tf.complex64)
    ft = tf.signal.rfft2d(m) / norm
    power = tf.abs(ft) ** 2

    masked = power[:, None, :, :] * BAND_MASKS[None, :, :, :]
    band_power = tf.reduce_sum(masked, axis=[2, 3]) / BAND_NORMS
    band_feat = tf.math.log(band_power + EPS_TF)

    mean_m = tf.reduce_mean(m, axis=[1, 2], keepdims=True)
    centered = m - mean_m
    std = tf.math.reduce_std(centered, axis=[1, 2]) + EPS_TF
    z = centered / std[:, None, None]
    skew = tf.reduce_mean(z**3, axis=[1, 2])
    kurt = tf.reduce_mean(z**4, axis=[1, 2]) - 3.0

    return tf.concat(
        [band_feat, std[:, None], skew[:, None], kurt[:, None]],
        axis=1,
    )


def summary_handcrafted_tf_as_numpy(maps_np) -> np.ndarray:
    """Numpy in/out wrapper around ``summary_handcrafted_tf`` (3.2, obs, etc.)."""
    t = tf.constant(np.asarray(maps_np, dtype=np.float32))
    if t.shape.ndims == 3:
        t = t[..., None]
    return summary_handcrafted_tf(t).numpy()


def compare_handcrafted_numpy_vs_tf(
    maps_np: np.ndarray, atol: float = 1e-4
) -> tuple[float, bool]:
    """Max absolute difference between NumPy and TF handcrafted summaries."""
    sn = summary_handcrafted_numpy(maps_np)
    st = summary_handcrafted_tf_as_numpy(maps_np)
    diff = float(np.max(np.abs(sn - st)))
    return diff, diff <= atol


# ---------------------------------------------------------------------------
# Parameter grid + posterior helpers
# ---------------------------------------------------------------------------


def make_param_grid(
    n: int = 90,
    low: np.ndarray | None = None,
    high: np.ndarray | None = None,
):
    """Returns omega, sigma8, O, S (meshgrid), grid (n*n, 2)."""
    if low is None:
        low = PRIOR_LOW
    if high is None:
        high = PRIOR_HIGH
    om = np.linspace(low[0], high[0], n)
    s8 = np.linspace(low[1], high[1], n)
    O, S = np.meshgrid(om, s8, indexing="xy")
    grid = np.column_stack([O.ravel(), S.ravel()]).astype(np.float32)
    return om, s8, O, S, grid


def normalize_logp(logp_grid: np.ndarray) -> np.ndarray:
    """log-sum-exp -> normalized prob mass per cell (NaN cells -> zero mass)."""
    logp_grid = np.where(np.isnan(logp_grid), -np.inf, logp_grid)
    p = np.exp(logp_grid - np.max(logp_grid))
    return p / p.sum()


def hpd_levels(prob: np.ndarray, masses=(0.95, 0.68)):
    flat = np.sort(prob.ravel())[::-1]
    cdf = np.cumsum(flat) / flat.sum()
    lvls = sorted(float(flat[np.searchsorted(cdf, m)]) for m in masses)
    # Strictly increasing: on coarse grids / sharp posteriors the levels can
    # collapse to the same value, which matplotlib's contour rejects.
    out: list[float] = []
    for lv in lvls:
        if out and lv <= out[-1]:
            lv = float(np.nextafter(out[-1], np.inf))
        out.append(lv)
    return out


def posterior_mean(O: np.ndarray, S: np.ndarray, prob: np.ndarray) -> np.ndarray:
    """Posterior mean (Omega_M, sigma_8); prob is mass per cell on the (O, S) grid."""
    return np.array([(O * prob).sum(), (S * prob).sum()])


def clabel_hpd_spaced(
    ax,
    cs,
    prefix: str,
    *,
    t95: float = 0.35,
    t68: float = 0.65,
    fontsize: float = 9,
) -> None:
    """
    Place the two HPD contour labels (95% / 68%) at distinct arc positions along
    the contour lines. Use different ``t95`` / ``t68`` per series when several
    posteriors are overlaid so labels do not stack in one corner.
    """
    manual: list[tuple[float, float]] = []
    for i, frac in enumerate((t95, t68)):
        if i >= len(cs.allsegs) or not cs.allsegs[i]:
            continue
        seg = max(cs.allsegs[i], key=len)
        if len(seg) < 2:
            continue
        j = int(np.clip(frac * (len(seg) - 1), 0, len(seg) - 1))
        manual.append((float(seg[j, 0]), float(seg[j, 1])))
    levels = [float(x) for x in cs.levels]
    fmt: dict[float, str] = {}
    if len(levels) >= 1:
        fmt[levels[0]] = f"{prefix} 95%"
    if len(levels) >= 2:
        fmt[levels[1]] = f"{prefix} 68%"
    if fmt and manual:
        ax.clabel(cs, fmt=fmt, manual=manual, inline=True, fontsize=fontsize)


def plot_posterior(
    O: np.ndarray,
    S: np.ndarray,
    prob: np.ndarray,
    title: str,
    ax=None,
    fid: np.ndarray | None = None,
):
    import matplotlib.pyplot as plt

    if fid is None:
        fid = PARAM_FID
    if ax is None:
        _, ax = plt.subplots(figsize=(7, 6))
    im = ax.contourf(O, S, prob, levels=40, cmap="viridis")
    lvls = hpd_levels(prob, (0.95, 0.68))
    cs = ax.contour(O, S, prob, levels=lvls, colors="white", linewidths=2)
    ax.clabel(cs, fmt={lvls[0]: "95%", lvls[1]: "68%"})
    ax.scatter(
        [fid[0]],
        [fid[1]],
        marker="*",
        s=180,
        color="red",
        edgecolor="black",
        zorder=10,
        label="fiducial",
    )
    ax.set_xlabel(r"$\Omega_M$")
    ax.set_ylabel(r"$\sigma_8$")
    ax.set_title(title)
    ax.legend(loc="upper right")
    plt.colorbar(im, ax=ax, label="posterior mass / cell")
    return ax


def _hpd_contour_line_segments(
    O: np.ndarray, S: np.ndarray, prob: np.ndarray, levels: list[float]
) -> list[np.ndarray]:
    """Matplotlib contour paths as (N, 2) arrays in (Omega_M, sigma_8), no display."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    fig = Figure(figsize=(4, 3))
    FigureCanvasAgg(fig)
    ax = fig.add_subplot(111)
    cs = ax.contour(np.asarray(O), np.asarray(S), np.asarray(prob), levels=levels)
    segs: list[np.ndarray] = []
    for level_segs in cs.allsegs:
        for seg in level_segs:
            if seg is not None and len(seg) >= 2:
                segs.append(np.asarray(seg, dtype=np.float64))
    return segs


def _show_plotly_figure(fig) -> None:
    """
    ``fig.show()`` for notebooks (VS Code, JupyterLab, classic). Tries renderers
    in a sensible order so the figure is not silently missing.
    """
    import plotly.io as pio

    order: list[str | None] = []
    for name in ("vscode", "jupyterlab", "notebook_connected", "notebook"):
        if name in pio.renderers:
            order.append(name)
    order.append(None)  # current default
    for name in ("browser", "json"):
        if name in pio.renderers:
            order.append(name)

    seen: set[str | None] = set()
    deduped = [x for x in order if x not in seen and not seen.add(x)]

    last_err: Exception | None = None
    for rnd in deduped:
        try:
            if rnd is None:
                fig.show()
            else:
                fig.show(renderer=rnd)
            return
        except Exception as e:
            last_err = e
    if last_err is not None:
        raise RuntimeError(
            "Plotly could not display the figure. Install `plotly` and `nbformat>=4.2` "
            "(see environment.yml). In VS Code, use the Jupyter/Notebook UI for outputs. "
            f"Last error: {last_err!r}"
        ) from last_err


def plot_posterior_3d(
    O: np.ndarray,
    S: np.ndarray,
    prob: np.ndarray,
    title: str,
    ax=None,
    fid: np.ndarray | None = None,
    *,
    elev: float = 28.0,
    azim: float = -58.0,
    figsize=(8, 6),
    interactive: bool = True,
    show: bool | None = None,
):
    """
    Same data as ``plot_posterior``: surface height is posterior mass per cell,
    with HPD contours on the z=0 plane and fiducial on the surface.

    **Interactive vs static:** With ``interactive=True`` (default), uses **Plotly**
    in the notebook so you can rotate and zoom in the cell (requires ``plotly``).
    With ``interactive=False``, uses Matplotlib 3D — typically a static PNG under
    the default ``inline`` backend.

    **On/off:** If ``show`` is None, uses module flag ``SHOW_POSTERIOR_3D`` (default
    False). Pass ``show=True`` to draw once regardless of the flag.
    """
    import warnings

    if show is None:
        show = SHOW_POSTERIOR_3D
    if not show:
        return None

    if fid is None:
        fid = PARAM_FID

    if interactive and ax is not None:
        raise ValueError("Pass ax=None when using interactive=True (Plotly).")

    if interactive:
        try:
            import plotly.graph_objects as go
        except ImportError:
            warnings.warn(
                "plotly is not installed; falling back to static Matplotlib 3D. "
                "Add plotly to your env (see environment.yml) for draggable 3D.",
                UserWarning,
                stacklevel=2,
            )
        else:
            return _plot_posterior_3d_plotly(
                O, S, prob, title, fid, elev=elev, azim=azim, figsize=figsize
            )

    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d import Axes3D  # noqa: F401 — registers 3d projection

    owned_fig = ax is None
    if ax is None:
        fig = plt.figure(figsize=figsize)
        ax = fig.add_subplot(111, projection="3d")
    else:
        fig = ax.figure

    lvls = hpd_levels(prob, (0.95, 0.68))
    surf = ax.plot_surface(
        O,
        S,
        prob,
        cmap="viridis",
        linewidth=0,
        antialiased=True,
        rstride=1,
        cstride=1,
        alpha=0.92,
    )
    ax.contour(
        O,
        S,
        prob,
        levels=lvls,
        colors="white",
        linewidths=1.8,
        zdir="z",
        offset=0.0,
    )

    d2 = (O - fid[0]) ** 2 + (S - fid[1]) ** 2
    idx = np.unravel_index(np.argmin(d2), prob.shape)
    om_f, s8_f = float(O[idx]), float(S[idx])
    z_fid = float(prob[idx])
    ax.scatter(
        [om_f],
        [s8_f],
        [z_fid],
        marker="*",
        s=200,
        color="red",
        edgecolor="black",
        depthshade=False,
        label="fiducial",
        zorder=20,
    )

    ax.set_xlabel(r"$\Omega_M$")
    ax.set_ylabel(r"$\sigma_8$")
    ax.set_zlabel("posterior mass / cell")
    ax.set_title(title + " (3D)")
    ax.view_init(elev=elev, azim=azim)
    ax.legend(loc="upper right")
    if owned_fig:
        fig.colorbar(
            surf, ax=ax, shrink=0.55, aspect=18, label="posterior mass / cell"
        )
    return ax


def _posterior_3d_scene_aspectratio(O: np.ndarray, S: np.ndarray, prob: np.ndarray):
    """
    Plotly ``aspectmode='data'`` makes Z almost invisible when ``ptp(prob)``
    is tiny compared to parameter ranges. Return (ar_x, ar_y, ar_z) for
    ``aspectmode='manual'`` so height is visible; axis ticks still use true Z.
    """
    dx = float(np.ptp(O)) or 1.0
    dy = float(np.ptp(S)) or 1.0
    dz = float(np.ptp(prob))
    if dz < 1e-20:
        dz = float(np.max(prob)) if float(np.max(prob)) > 0 else 1e-12
    horiz = max(dx, dy)
    # Target: Z occupies a similar fraction of the scene box as one horizontal span.
    ar_x = 1.0
    ar_y = max(0.25, min(3.0, dy / dx)) if dx > 0 else 1.0
    ar_z = max(0.25, min(20.0, 0.45 * horiz / max(dz, 1e-20)))
    return dict(x=ar_x, y=ar_y, z=ar_z)


def _plot_posterior_3d_plotly(
    O: np.ndarray,
    S: np.ndarray,
    prob: np.ndarray,
    title: str,
    fid: np.ndarray,
    *,
    elev: float,
    azim: float,
    figsize,
):
    """Interactive 3D banana: Plotly ``Surface`` + HPD lines on z=0 + fiducial."""
    import math

    import plotly.graph_objects as go

    lvls = hpd_levels(prob, (0.95, 0.68))
    w, h = figsize
    traces: list = [
        go.Surface(
            x=np.asarray(O),
            y=np.asarray(S),
            z=np.asarray(prob),
            colorscale="Viridis",
            showscale=True,
            colorbar=dict(title=dict(text="posterior mass / cell", side="right")),
            lighting=dict(ambient=0.65, diffuse=0.85, specular=0.2),
            name="posterior",
        )
    ]
    for seg in _hpd_contour_line_segments(O, S, prob, lvls):
        traces.append(
            go.Scatter3d(
                x=seg[:, 0],
                y=seg[:, 1],
                z=np.zeros(len(seg)),
                mode="lines",
                line=dict(color="white", width=6),
                showlegend=False,
                hoverinfo="skip",
            )
        )

    d2 = (O - fid[0]) ** 2 + (S - fid[1]) ** 2
    idx = np.unravel_index(np.argmin(d2), prob.shape)
    om_f, s8_f = float(O[idx]), float(S[idx])
    z_fid = float(prob[idx])
    traces.append(
        go.Scatter3d(
            x=[om_f],
            y=[s8_f],
            z=[z_fid],
            mode="markers",
            marker=dict(size=10, color="red", symbol="diamond", line=dict(color="black", width=2)),
            name="fiducial",
        )
    )

    er = math.radians(90.0 - elev)
    azr = math.radians(azim)
    r = 1.8
    aspect = _posterior_3d_scene_aspectratio(O, S, prob)
    fig = go.Figure(data=traces)
    fig.update_layout(
        title=title + " (3D, interactive)",
        width=int(80 * w),
        height=int(80 * h),
        margin=dict(l=0, r=0, t=50, b=0),
        scene=dict(
            xaxis_title=r"Ω<sub>M</sub>",
            yaxis_title=r"σ<sub>8</sub>",
            zaxis_title="posterior mass / cell",
            # "data" aspect squashes Z when p(θ) is narrow vs Ωm/σ8 span — looks like a flat
            # colored sheet. Manual aspect stretches the Z arm of the scene box only.
            aspectmode="manual",
            aspectratio=aspect,
            camera=dict(
                eye=dict(
                    x=r * math.sin(er) * math.cos(azr),
                    y=r * math.sin(er) * math.sin(azr),
                    z=r * math.cos(er),
                )
            ),
        ),
        annotations=[
            dict(
                text="Scene Z axis is stretched for visibility; tick values are exact.",
                xref="paper",
                yref="paper",
                x=0.5,
                y=-0.02,
                xanchor="center",
                yanchor="top",
                showarrow=False,
                font=dict(size=11, color="#555"),
            )
        ],
    )
    _show_plotly_figure(fig)
    return fig


# ---------------------------------------------------------------------------
# Summary whitening + Gaussian summary likelihood (3.2 + Part 4)
# ---------------------------------------------------------------------------


def fit_summary_whitener(
    S: np.ndarray, min_rel_eig: float = 1e-6
) -> tuple[np.ndarray, np.ndarray]:
    """Fit a ZCA whitener on summaries ``S`` of shape (n, d).

    Returns ``(mean, W)`` (float32) such that ``(s - mean) @ W.T`` has ~identity
    covariance. Eigenvalues of the sample covariance are floored at
    ``min_rel_eig * max_eig`` so collapsed/near-degenerate directions (typical for
    MSE-trained CNN latents, whose useful rank is ~dim(theta)) get *bounded*
    inverse weight instead of exploding.
    """
    S = np.asarray(S, dtype=np.float64)
    mean = S.mean(axis=0)
    cov = np.atleast_2d(np.cov(S, rowvar=False))
    w, V = np.linalg.eigh(cov)
    floor = max(float(w.max()), 0.0) * min_rel_eig + 1e-300
    w = np.maximum(w, floor)
    W = (V / np.sqrt(w)) @ V.T
    return mean.astype(np.float32), W.astype(np.float32)


def apply_whitener(s, mean: np.ndarray, W: np.ndarray) -> np.ndarray:
    """NumPy counterpart of the whitening transform: ``(s - mean) @ W.T``."""
    s = np.asarray(s, dtype=np.float64)
    return (np.atleast_2d(s) - mean) @ np.asarray(W, dtype=np.float64).T


def _floored_inverse(Sigma: np.ndarray, min_rel_eig: float = 1e-8) -> np.ndarray:
    """Symmetric inverse with eigenvalues floored at ``min_rel_eig * max_eig``.

    Safer than ``np.linalg.pinv`` for ill-conditioned covariances: instead of a
    hard rank cut, tiny (noise-dominated) directions get bounded weight.
    """
    Sigma = np.asarray(Sigma, dtype=np.float64)
    w, V = np.linalg.eigh(Sigma)
    floor = max(float(w.max()), 0.0) * min_rel_eig + 1e-300
    w = np.maximum(w, floor)
    return (V / w) @ V.T


def gaussian_summary_logp_grid(
    grid: np.ndarray,
    s_obs: np.ndarray,
    Sigma: np.ndarray,
    n_per: int,
    summary_fn,
    tqdm_desc: str = "mu(theta)",
    return_mu_grid: bool = False,
    n_cov: int | None = None,
    mc_mean_correction: bool = True,
):
    """
    For each theta on ``grid``, simulate ``n_per`` maps, average summary_fn(maps),
    return log N(s_obs | N(mu_hat, Sigma)) up to theta-independent constants.

    ``summary_fn(maps_np)`` must return shape (n_per, d) with d = len(s_obs).

    ``mc_mean_correction`` inflates Sigma by (1 + 1/n_per) to account for the
    Monte Carlo noise of the estimated mean mu_hat(theta). ``n_cov`` (number of
    sims used to estimate Sigma) applies the Hartlap debiasing factor
    (n_cov - d - 2)/(n_cov - 1) to the inverse covariance.

    If ``return_mu_grid`` is True, return ``(logp, mu_grid)`` with ``mu_grid`` of
    shape ``(len(grid), d)`` (same Monte Carlo means used in the likelihood).
    """
    from GRF_gen import GRF_generator

    s_obs = np.asarray(s_obs, dtype=np.float64).reshape(-1)
    d = len(s_obs)
    Sigma_eff = np.asarray(Sigma, dtype=np.float64)
    if mc_mean_correction:
        Sigma_eff = Sigma_eff * (1.0 + 1.0 / n_per)
    inv_Sigma = _floored_inverse(Sigma_eff)
    if n_cov is not None and n_cov > d + 2:
        inv_Sigma = inv_Sigma * (n_cov - d - 2.0) / (n_cov - 1.0)
    mu_grid = np.empty((len(grid), d))
    for i, theta in enumerate(tqdm(grid, desc=tqdm_desc)):
        rep = np.repeat(theta[None, :], n_per, axis=0).astype(np.float32)
        maps = GRF_generator(tf.constant(rep)).numpy()
        mu_grid[i] = np.asarray(summary_fn(maps)).mean(axis=0)
    diff = mu_grid - s_obs[None, :]
    logp = -0.5 * np.einsum("ij,jk,ik->i", diff, inv_Sigma, diff)
    if return_mu_grid:
        return logp, mu_grid
    return logp


def logp_summary_grid(
    grid: np.ndarray,
    s_obs: np.ndarray,
    Sigma: np.ndarray,
    n_per: int = 1000,
    summary_fn=None,
    return_mu_grid: bool = False,
    **kwargs,
):
    """Backward-compatible name: defaults to TF handcrafted summaries (dim 9).

    Extra kwargs (e.g. ``n_cov``, ``mc_mean_correction``) are forwarded to
    ``gaussian_summary_logp_grid``.
    """
    if summary_fn is None:
        summary_fn = summary_handcrafted_tf_as_numpy
    return gaussian_summary_logp_grid(
        grid,
        s_obs,
        Sigma,
        n_per,
        summary_fn,
        tqdm_desc="3.2 mu(theta)",
        return_mu_grid=return_mu_grid,
        **kwargs,
    )


# ---------------------------------------------------------------------------
# Part 4 SBI: latent geometry, NLE on CNN z, Fisher diagnostics (Spring 2026)
# ---------------------------------------------------------------------------

FIG_SBI_DIR = "figures/sbi"


def ensure_sbi_fig_dir() -> str:
    import os

    os.makedirs(FIG_SBI_DIR, exist_ok=True)
    return FIG_SBI_DIR


def uniform_prior_logp_theta(
    theta: np.ndarray,
    low: np.ndarray | None = None,
    high: np.ndarray | None = None,
) -> np.ndarray:
    """Log uniform density on the prior rectangle (0 outside)."""
    if low is None:
        low = PRIOR_LOW
    if high is None:
        high = PRIOR_HIGH
    low = np.asarray(low, dtype=np.float64)
    high = np.asarray(high, dtype=np.float64)
    theta = np.asarray(theta, dtype=np.float64)
    if theta.ndim == 1:
        theta = theta.reshape(1, -1)
    inside = np.all((theta >= low) & (theta <= high), axis=1)
    vol = float(np.prod(high - low))
    log_u = -np.log(vol)
    out = np.full(theta.shape[0], -np.inf, dtype=np.float64)
    out[inside] = log_u
    return out


def _pca_project_xy(
    mu_grid: np.ndarray,
    z_obs: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """PCA on mu_grid rows; return (mu_xy, z_obs_xy, mean, components)."""
    X = np.asarray(mu_grid, dtype=np.float64)
    z_obs = np.asarray(z_obs, dtype=np.float64).reshape(-1)
    m = X.shape[1]
    if m < 2:
        raise ValueError("mu_grid must have at least 2 columns for PCA projection")
    mean = X.mean(axis=0)
    Xc = X - mean
    _, _, vt = np.linalg.svd(Xc, full_matrices=False)
    comps = vt[:2, :]
    mu_xy = Xc @ comps.T
    zc = z_obs - mean
    z_xy = zc @ comps.T
    return mu_xy, z_xy, mean, comps


def plot_latent_mu_geometry(
    mu_grid: np.ndarray,
    theta_grid: np.ndarray,
    z_obs: np.ndarray,
    method: str = "pca",
    z_cloud_fid: np.ndarray | None = None,
    z_cloud_alt: np.ndarray | None = None,
    theta_alt: np.ndarray | None = None,
    grid_n: int | None = None,
    figsize: tuple[float, float] = (11.0, 4.5),
):
    """Visualize E[z|theta] vs theta; 2D native or PCA projection for m>2.

    ``theta_grid`` rows must align with ``mu_grid`` (same order as ``make_param_grid``).
    Optional clouds are single-map z samples at fiducial / alt theta (already in z-space).
    """
    import matplotlib.pyplot as plt

    mu_grid = np.asarray(mu_grid, dtype=np.float64)
    theta_grid = np.asarray(theta_grid, dtype=np.float64)
    z_obs = np.asarray(z_obs, dtype=np.float64).reshape(-1)
    m = mu_grid.shape[1]
    if method.lower() != "pca":
        raise ValueError("Only method='pca' is supported")

    if m == 2:
        mu_xy = mu_grid
        z_xy = z_obs.reshape(1, 2)
        pca_mean = None
        pca_comps = None
    else:
        mu_xy, z_xy, pca_mean, pca_comps = _pca_project_xy(mu_grid, z_obs)
        z_xy = z_xy.reshape(1, 2)

    def _proj_cloud(zc: np.ndarray) -> np.ndarray:
        zc = np.asarray(zc, dtype=np.float64)
        if m == 2:
            return zc
        return (zc - pca_mean) @ pca_comps.T

    fig, axes = plt.subplots(1, 2, figsize=figsize)
    titles = (r"color: $\Omega_M$", r"color: $\sigma_8$")
    colorings = (theta_grid[:, 0], theta_grid[:, 1])
    for ax, color_by, tit in zip(axes, colorings, titles):
        sc = ax.scatter(
            mu_xy[:, 0],
            mu_xy[:, 1],
            c=color_by,
            cmap="viridis",
            s=12,
            alpha=0.85,
            edgecolors="none",
        )
        plt.colorbar(sc, ax=ax, shrink=0.85)
        ax.scatter(
            z_xy[0, 0],
            z_xy[0, 1],
            marker="*",
            s=220,
            c="red",
            edgecolors="black",
            zorder=10,
            label=r"$z_{\mathrm{obs}}$",
        )
        if z_cloud_fid is not None and len(z_cloud_fid):
            cxy = _proj_cloud(z_cloud_fid)
            ax.scatter(
                cxy[:, 0],
                cxy[:, 1],
                s=8,
                alpha=0.18,
                c="#888888",
                label="z cloud (fid)",
            )
        if z_cloud_alt is not None and len(z_cloud_alt):
            cxy = _proj_cloud(z_cloud_alt)
            ax.scatter(
                cxy[:, 0],
                cxy[:, 1],
                s=8,
                alpha=0.18,
                c="#ff7f00",
                label="z cloud (alt θ)",
            )
        if grid_n is not None and len(mu_grid) == grid_n * grid_n:
            mu_nn = mu_grid.reshape(grid_n, grid_n, m)
            if m > 2:
                flat = mu_nn.reshape(-1, m)
                mu_nn_xy = ((flat - pca_mean) @ pca_comps.T).reshape(
                    grid_n, grid_n, 2
                )
            else:
                mu_nn_xy = mu_nn
            for i in range(grid_n):
                ax.plot(
                    mu_nn_xy[i, :, 0],
                    mu_nn_xy[i, :, 1],
                    "-",
                    color="#cccccc",
                    lw=0.6,
                    zorder=1,
                )
            for j in range(grid_n):
                ax.plot(
                    mu_nn_xy[:, j, 0],
                    mu_nn_xy[:, j, 1],
                    "-",
                    color="#dddddd",
                    lw=0.6,
                    zorder=1,
                )
        ax.set_xlabel("latent dim 1" if m == 2 else "PC1 of μ(θ)")
        ax.set_ylabel("latent dim 2" if m == 2 else "PC2 of μ(θ)")
        ax.set_title(tit)
        ax.legend(loc="best", fontsize=8)
    fig.suptitle(
        "Latent geometry: μ(θ) in z-space"
        + (" (PCA when m>2)" if m > 2 else ""),
        fontsize=12,
    )
    fig.tight_layout()
    return fig, axes


def reshape_mu_grid_to_nn(
    mu_ravel: np.ndarray,
    grid_n: int,
) -> np.ndarray:
    """Ravel order from ``make_param_grid`` (xy meshgrid C-order) -> (n, n, m)."""
    mu_ravel = np.asarray(mu_ravel, dtype=np.float64)
    ntot, m = mu_ravel.shape
    if ntot != grid_n * grid_n:
        raise ValueError(f"len(mu)={ntot} is not n*n={grid_n**2}")
    return mu_ravel.reshape(grid_n, grid_n, m)


def fisher_information_summary_table(
    mu_nn: np.ndarray,
    om: np.ndarray,
    s8: np.ndarray,
    Sigma: np.ndarray,
    fid_theta: np.ndarray,
    prob: np.ndarray,
    O: np.ndarray,
    S: np.ndarray,
    labels: tuple[str, str] = ("fiducial (grid nearest)", "posterior argmax"),
    smooth_sigma: float = 1.5,
) -> dict[str, dict[str, float]]:
    """Finite-difference Fisher I ≈ J.T @ Sigma^-1 @ J on a regular (om, s8) grid.

    ``mu_nn`` entries are Monte Carlo estimates; raw ``np.gradient`` on them is a
    finite difference of noise. ``smooth_sigma`` (grid cells) Gaussian-smooths each
    latent component before differentiating; set 0 to disable.
    """
    mu_nn = np.asarray(mu_nn, dtype=np.float64)
    n_om, n_s8, m = mu_nn.shape
    if len(om) != n_om or len(s8) != n_s8:
        raise ValueError("om/s8 length must match mu_nn axes")
    if smooth_sigma and smooth_sigma > 0:
        try:
            from scipy.ndimage import gaussian_filter

            mu_nn = gaussian_filter(
                mu_nn, sigma=(smooth_sigma, smooth_sigma, 0), mode="nearest"
            )
        except ImportError:
            pass  # no scipy: fall back to raw (noisier) finite differences
    d_om = float(om[1] - om[0])
    d_s8 = float(s8[1] - s8[0])
    g0 = np.gradient(mu_nn, d_om, axis=0)
    g1 = np.gradient(mu_nn, d_s8, axis=1)
    Sig_p = _floored_inverse(np.asarray(Sigma, dtype=np.float64))

    def _report_at(i: int, j: int) -> dict[str, float]:
        J = np.column_stack([g0[i, j, :], g1[i, j, :]])
        I2 = J.T @ Sig_p @ J
        w, _ = np.linalg.eigh(I2)
        w = np.sort(w)[::-1]
        lam_max = float(w[0]) if len(w) else float("nan")
        lam_min = float(w[-1]) if len(w) else float("nan")
        cond = lam_max / max(lam_min, 1e-30)
        return {
            "lambda_max": lam_max,
            "lambda_min": lam_min,
            "condition_number": float(cond),
            "det": float(np.linalg.det(I2)),
            "trace": float(np.trace(I2)),
        }

    fid_theta = np.asarray(fid_theta, dtype=np.float64).reshape(2,)
    i_f = int(np.argmin(np.abs(om - fid_theta[0])))
    j_f = int(np.argmin(np.abs(s8 - fid_theta[1])))
    prob = np.asarray(prob, dtype=np.float64)
    flat = np.argmax(prob)
    i_p, j_p = np.unravel_index(flat, prob.shape)
    return {
        labels[0]: _report_at(i_f, j_f),
        labels[1]: _report_at(int(i_p), int(j_p)),
    }


def format_fisher_table(rows: dict[str, dict[str, float]]) -> str:
    keys = ["lambda_max", "lambda_min", "condition_number", "det", "trace"]
    header = f"{'label':<28}" + "".join(f"{k:>16}" for k in keys)
    lines = [header, "-" * (28 + 16 * len(keys))]
    for lab, d in rows.items():
        lines.append(lab[:28].ljust(28) + "".join(f"{d[k]:>16.6g}" for k in keys))
    return "\n".join(lines)


class NeuralLikelihoodEstimatorZ(tf.keras.Model):
    """Conditional Gaussian q_phi(z | theta): theta in R^2 -> mu(theta), Sigma(theta).

    ``covariance="full"`` (default) parametrizes a full Cholesky factor per theta.
    This matters: MSE-trained CNN latents are strongly correlated (often nearly
    collapsed onto a line), and a *diagonal* Gaussian fitting a slanted-line
    distribution can only inflate its marginal variances until the box covers the
    line — destroying most of the likelihood-ratio information and producing the
    near-flat "blob" posterior. ``covariance="diag"`` keeps the old behavior.
    """

    def __init__(
        self,
        z_dim: int,
        hidden_units: tuple[int, ...] = (128, 128),
        jitter: float = 1e-5,
        covariance: str = "full",
        name: str = "nle_z",
    ):
        super().__init__(name=name)
        if covariance not in ("full", "diag"):
            raise ValueError("covariance must be 'full' or 'diag'")
        self.z_dim = int(z_dim)
        self.jitter = float(jitter)
        self.covariance = covariance
        n_scale = self.z_dim * (self.z_dim + 1) // 2 if covariance == "full" else self.z_dim
        layers_list: list[tf.keras.layers.Layer] = []
        for h in hidden_units:
            layers_list.append(tf.keras.layers.Dense(h, activation="relu"))
        layers_list.append(tf.keras.layers.Dense(self.z_dim + n_scale))
        self._net = tf.keras.Sequential(layers_list)

    def call(self, theta, training=False):
        h = self._net(theta, training=training)
        mu = h[:, : self.z_dim]
        raw_scale = h[:, self.z_dim :]
        return mu, raw_scale

    def log_prob(self, z: tf.Tensor, theta: tf.Tensor, training: bool = False) -> tf.Tensor:
        """z, theta shape (batch, m) and (batch, 2)."""
        mu, raw_scale = self(theta, training=training)
        diff = z - mu
        if self.covariance == "full":
            L = tfp.math.fill_triangular(raw_scale)  # lower triangular (batch, m, m)
            diag = tf.nn.softplus(tf.linalg.diag_part(L)) + self.jitter
            L = tf.linalg.set_diag(L, diag)
            y = tf.linalg.triangular_solve(L, diff[..., None], lower=True)[..., 0]
            quad = tf.reduce_sum(tf.square(y), axis=-1)
            half_log_det = tf.reduce_sum(tf.math.log(diag), axis=-1)
        else:
            log_std = tf.math.log(tf.nn.softplus(raw_scale) + self.jitter)
            quad = tf.reduce_sum(tf.exp(-2.0 * log_std) * tf.square(diff), axis=-1)
            half_log_det = tf.reduce_sum(log_std, axis=-1)
        d = float(self.z_dim)
        return -0.5 * quad - half_log_det - 0.5 * d * np.log(2.0 * np.pi)


def train_nle_on_cnn_z(
    nle_model: NeuralLikelihoodEstimatorZ,
    cnn_encoder: tf.keras.Model,
    param_prior,
    grf_generator_tf,
    *,
    n_steps: int = 2000,
    batch_size: int = 128,
    learning_rate: float = 1e-3,
    lr_decay: bool = True,
    clip_norm: float = 5.0,
    z_transform=None,
    cnn_trainable: bool = False,
    progress: bool = True,
    val_every: int = 50,
    val_batch_size: int = 256,
) -> dict[str, list]:
    """Train q_phi(z | theta) on fresh simulations, entirely in graph mode.

    Simulation, encoding, and the optimizer step run inside ``tf.function`` (no
    per-step ``.numpy()`` roundtrips), so a Colab GPU is actually used. Gradients
    are globally clipped, the LR follows a cosine decay by default, and any None
    gradient raises instead of being silently dropped. This function no longer
    calls ``tf.random.set_seed`` (seed once at the top of the notebook instead —
    a library reseeding the global stream mid-run made results depend on cell
    execution order).

    ``z_transform``: optional TF-compatible callable applied to the encoder output
    (e.g. a whitening transform); apply the identical transform to ``z_obs``
    before ``nle_logp_grid``.
    """
    schedule = (
        tf.keras.optimizers.schedules.CosineDecay(learning_rate, n_steps, alpha=0.05)
        if lr_decay
        else learning_rate
    )
    opt = tf.keras.optimizers.Adam(schedule, global_clipnorm=clip_norm)
    history: dict[str, list] = {"step": [], "train_nll": [], "val_nll": []}

    def _simulate(n: int):
        th = tf.cast(param_prior.sample(n), tf.float32)
        maps = grf_generator_tf(th)
        if maps.shape.ndims == 3:
            maps = maps[..., None]
        return th, maps

    def _encode(maps):
        z = cnn_encoder(maps, training=False)
        if z_transform is not None:
            z = z_transform(z)
        return z

    if not nle_model.built:
        nle_model(tf.zeros((1, 2)))
    train_vars = list(nle_model.trainable_variables)
    if cnn_trainable:
        train_vars += list(cnn_encoder.trainable_variables)

    @tf.function
    def _train_step():
        th, maps = _simulate(batch_size)
        with tf.GradientTape() as tape:
            z = _encode(maps)
            if not cnn_trainable:
                z = tf.stop_gradient(z)
            nll = -tf.reduce_mean(nle_model.log_prob(z, th, training=True))
        grads = tape.gradient(nll, train_vars)
        _check_grads(grads, train_vars, "NLE q(z|theta)")
        opt.apply_gradients(zip(grads, train_vars))
        return nll

    @tf.function
    def _val_step():
        th, maps = _simulate(val_batch_size)
        z = _encode(maps)
        return -tf.reduce_mean(nle_model.log_prob(z, th, training=False))

    it = tqdm(range(n_steps), desc="NLE train") if progress else range(n_steps)
    for step in it:
        nll = _train_step()
        if step % val_every == 0 or step == n_steps - 1:
            history["step"].append(step)
            history["train_nll"].append(float(nll.numpy()))
            history["val_nll"].append(float(_val_step().numpy()))
            if progress:
                it.set_postfix(train_nll=history["train_nll"][-1], val_nll=history["val_nll"][-1])
    return history


def nle_logp_grid(
    grid: np.ndarray,
    z_obs: np.ndarray,
    nle_model: NeuralLikelihoodEstimatorZ,
    *,
    batch_size: int = 1024,
    low: np.ndarray | None = None,
    high: np.ndarray | None = None,
) -> np.ndarray:
    """log prior(theta) + log q(z_obs | theta) for each theta on grid (unnormalized log post)."""
    grid = np.asarray(grid, dtype=np.float32)
    z_obs = np.asarray(z_obs, dtype=np.float32).reshape(1, -1)
    log_prior = uniform_prior_logp_theta(grid, low=low, high=high)
    log_like = np.empty(len(grid), dtype=np.float64)
    zt = tf.constant(z_obs, dtype=tf.float32)
    for start in range(0, len(grid), batch_size):
        end = min(start + batch_size, len(grid))
        th = tf.constant(grid[start:end], dtype=tf.float32)
        nb = end - start
        zrep = tf.tile(zt, [nb, 1])
        ll = nle_model.log_prob(zrep, th, training=False)
        log_like[start:end] = ll.numpy().astype(np.float64)
    return log_prior + log_like


def plot_nle_vs_gaussian_on_z(
    O: np.ndarray,
    S: np.ndarray,
    prob_gaussian: np.ndarray,
    prob_nle: np.ndarray,
    *,
    titles: tuple[str, str] = (
        "Gaussian on z (fixed Σ, MC μ)",
        "NLE q(z|θ) + uniform prior",
    ),
    fid: np.ndarray | None = None,
    figsize: tuple[float, float] = (13.0, 5.0),
):
    import matplotlib.pyplot as plt

    if fid is None:
        fid = PARAM_FID
    fig, axes = plt.subplots(1, 2, figsize=figsize)
    for ax, prob, tit in zip(axes, (prob_gaussian, prob_nle), titles):
        plot_posterior(O, S, prob, tit, ax=ax, fid=fid)
    fig.tight_layout()
    return fig, axes


class CNNLatentRegressor(tf.keras.Model):
    """CNN backbone -> z in R^m -> small MLP -> theta_hat (regression head).

    ``input_scale``: multiplies the maps at the input. Raw GRF maps have std
    ~4e-3; unscaled, the signal pathway is tiny relative to O(1) regression
    targets and He-initialized weights, which slows and destabilizes training.
    Pass ~1/std(fiducial maps).

    ``predict_uncertainty``: the head outputs (mu, log_var) per parameter (4
    outputs) for a heteroscedastic Gaussian NLL loss instead of plain MSE. With
    plain MSE, z converges to E[theta|x], which for a degenerate banana posterior
    collapses onto a ~1-D ridge; forcing the head to also predict its uncertainty
    makes z retain information beyond the posterior mean.
    """

    def __init__(
        self,
        latent_dim: int,
        input_scale: float = 1.0,
        predict_uncertainty: bool = False,
        name: str = "cnn_latent_regressor",
    ):
        super().__init__(name=name)
        self.latent_dim = int(latent_dim)
        self.input_scale = tf.constant(float(input_scale), dtype=tf.float32)
        self.predict_uncertainty = bool(predict_uncertainty)
        self.conv1 = tf.keras.layers.Conv2D(
            64, 3, strides=1, padding="same", activation="relu"
        )
        self.pool1 = tf.keras.layers.MaxPool2D(2)
        self.conv2 = tf.keras.layers.Conv2D(
            128, 3, strides=1, padding="same", activation="relu"
        )
        self.pool2 = tf.keras.layers.MaxPool2D(2)
        self.conv3 = tf.keras.layers.Conv2D(
            128, 3, strides=1, padding="same", activation="relu"
        )
        self.gap = tf.keras.layers.GlobalAveragePooling2D()
        self.dense_mid = tf.keras.layers.Dense(64, activation="relu")
        self.z_out = tf.keras.layers.Dense(self.latent_dim, name="z_latent")
        self.head_h = tf.keras.layers.Dense(64, activation="relu")
        head_dim = 4 if self.predict_uncertainty else 2
        self.theta_hat = tf.keras.layers.Dense(head_dim, name="theta_hat")

    def backbone_features(self, x, training=False):
        x = x * self.input_scale
        x = self.conv1(x, training=training)
        x = self.pool1(x, training=training)
        x = self.conv2(x, training=training)
        x = self.pool2(x, training=training)
        x = self.conv3(x, training=training)
        x = self.gap(x, training=training)
        x = self.dense_mid(x, training=training)
        return x

    def call(self, inputs, training=False):
        feat = self.backbone_features(inputs, training=training)
        z = self.z_out(feat, training=training)
        h = self.head_h(z, training=training)
        return self.theta_hat(h, training=training)

    def summaries_tf(self, x, training=False):
        feat = self.backbone_features(x, training=training)
        return self.z_out(feat, training=training)

    def summaries_np(self, maps_np) -> np.ndarray:
        t = tf.constant(np.asarray(maps_np, dtype=np.float32))
        if t.shape.ndims == 3:
            t = t[..., None]
        return self.summaries_tf(t, training=False).numpy()

    def predict_theta_np(self, maps_np) -> np.ndarray:
        """Predicted theta (first two head outputs; log-variances dropped if present).

        Note: if the head was trained against *normalized* targets (recommended),
        denormalize with the same ThetaNormalizer used in training.
        """
        t = tf.constant(np.asarray(maps_np, dtype=np.float32))
        if t.shape.ndims == 3:
            t = t[..., None]
        return self(t, training=False).numpy()[:, :2]


# ---------------------------------------------------------------------------
# CNN-conditioned posterior normalizing flow (Part 5)
# ---------------------------------------------------------------------------


class ThetaNormalizer:
    """Affine map between physical parameters and roughly standardized coords.

    By default, the prior rectangle maps to [-1, 1]^2:
        y = (theta - center) / half_width

    The flow is trained in y-space for numerical stability. Its physical
    log-density includes the constant change-of-variables correction.
    """

    def __init__(
        self,
        low: np.ndarray | None = None,
        high: np.ndarray | None = None,
        eps: float = 1e-6,
    ):
        if low is None:
            low = PRIOR_LOW
        if high is None:
            high = PRIOR_HIGH
        self.low = tf.constant(np.asarray(low, dtype=np.float32), dtype=tf.float32)
        self.high = tf.constant(np.asarray(high, dtype=np.float32), dtype=tf.float32)
        self.loc = 0.5 * (self.low + self.high)
        self.scale = tf.maximum(0.5 * (self.high - self.low), eps)

    def normalize(self, theta) -> tf.Tensor:
        theta = tf.convert_to_tensor(theta, dtype=tf.float32)
        return (theta - self.loc) / self.scale

    def denormalize(self, theta_norm) -> tf.Tensor:
        theta_norm = tf.convert_to_tensor(theta_norm, dtype=tf.float32)
        return theta_norm * self.scale + self.loc

    def log_abs_det_scale(self) -> tf.Tensor:
        return tf.reduce_sum(tf.math.log(self.scale))


def make_cnn_context_encoder(
    context_dim: int = 32,
    input_shape: tuple[int, int, int] = (64, 64, 1),
    input_scale: float = 1.0,
    name: str = "cnn_context_encoder",
) -> tf.keras.Model:
    """CNN map encoder x -> z(x), matching the notebook's Part 4 style.

    ``input_scale``: multiplies the maps at the input (use ~1/std of fiducial
    maps; raw GRF maps have std ~4e-3, far too small for default weight inits).
    """

    return tf.keras.Sequential(
        [
            tf.keras.layers.Input(shape=input_shape),
            tf.keras.layers.Rescaling(float(input_scale)),
            tf.keras.layers.Conv2D(64, 3, padding="same", activation="relu"),
            tf.keras.layers.MaxPool2D(2),
            tf.keras.layers.Conv2D(128, 3, padding="same", activation="relu"),
            tf.keras.layers.MaxPool2D(2),
            tf.keras.layers.Conv2D(128, 3, padding="same", activation="relu"),
            tf.keras.layers.GlobalAveragePooling2D(),
            tf.keras.layers.Dense(64, activation="relu"),
            tf.keras.layers.Dense(context_dim, name="z_context"),
        ],
        name=name,
    )


def _as_flow_maps(x) -> tf.Tensor:
    """Convert map batches to float32 shape (batch, 64, 64, 1)."""

    x = tf.convert_to_tensor(x, dtype=tf.float32)
    if x.shape.ndims == 2:
        x = x[None, :, :, None]
    elif x.shape.ndims == 3:
        x = x[..., None]
    if x.shape.ndims != 4:
        raise ValueError(f"Expected map tensor with rank 2, 3, or 4; got {x.shape}")
    return x


class ConditionalAffineCoupling(tf.keras.layers.Layer):
    """One conditional RealNVP affine coupling transform in 2D theta-space."""

    def __init__(
        self,
        mask,
        context_dim: int,
        hidden_units: tuple[int, ...] = (64, 64),
        scale_clip: float = 2.0,
        name: str | None = None,
    ):
        super().__init__(name=name)
        self.mask = tf.constant(mask, dtype=tf.float32)
        self.context_dim = context_dim
        self.scale_clip = float(scale_clip)

        layers = [tf.keras.layers.Input(shape=(2 + context_dim,))]
        for units in hidden_units:
            layers.append(tf.keras.layers.Dense(units, activation="relu"))
        layers.append(tf.keras.layers.Dense(4, kernel_initializer="zeros"))
        self.conditioner = tf.keras.Sequential(layers)

    def _shift_and_log_scale(self, theta_masked: tf.Tensor, context: tf.Tensor):
        st = self.conditioner(tf.concat([theta_masked, context], axis=-1))
        shift, log_scale = tf.split(st, 2, axis=-1)
        log_scale = self.scale_clip * tf.tanh(log_scale / self.scale_clip)
        inv_mask = 1.0 - self.mask
        return shift * inv_mask, log_scale * inv_mask

    def forward(self, u: tf.Tensor, context: tf.Tensor):
        """Base u -> normalized theta, returning log |d theta / d u|."""

        u_masked = u * self.mask
        shift, log_scale = self._shift_and_log_scale(u_masked, context)
        theta = u_masked + (1.0 - self.mask) * (u * tf.exp(log_scale) + shift)
        log_det = tf.reduce_sum(log_scale, axis=-1)
        return theta, log_det

    def inverse(self, theta: tf.Tensor, context: tf.Tensor):
        """Normalized theta -> base u, returning log |d u / d theta|."""

        theta_masked = theta * self.mask
        shift, log_scale = self._shift_and_log_scale(theta_masked, context)
        u = theta_masked + (1.0 - self.mask) * (
            (theta - shift) * tf.exp(-log_scale)
        )
        inv_log_det = -tf.reduce_sum(log_scale, axis=-1)
        return u, inv_log_det


class CNNConditionalFlowPosterior(tf.keras.Model):
    """CNN-conditioned RealNVP posterior q_phi(theta | z(x)).

    Mathematical distinction from the mixture head:

    CNN+MDN:
        q(theta | x) = sum_k w_k(z(x)) N(theta; mu_k(z), Sigma_k(z))

    CNN+Flow:
        u ~ N(0, I), theta = f_phi(u; z(x)),
        q(theta | x) is evaluated by the change-of-variables formula.

    The flow acts only on theta=(Omega_M, sigma_8). It never flows the 64x64 map.

    ``bounded=True`` (default) inserts a tanh squash between the coupling stack and
    normalized theta-space, so q(theta | x) has support exactly on the prior
    rectangle: no probability mass ever leaks outside the box, and no sample ever
    needs clamping. ``bounded=False`` restores the old unbounded behavior.
    """

    param_dim = 2

    def __init__(
        self,
        context_dim: int = 32,
        n_transforms: int = 6,
        encoder: tf.keras.Model | None = None,
        hidden_units: tuple[int, ...] = (64, 64),
        normalizer: ThetaNormalizer | None = None,
        bounded: bool = True,
        name: str = "cnn_conditional_flow_posterior",
    ):
        super().__init__(name=name)
        if n_transforms < 1:
            raise ValueError("n_transforms must be >= 1")
        self.context_dim = int(context_dim)
        self.n_transforms = int(n_transforms)
        self.bounded = bool(bounded)
        self._atanh_eps = 1e-5
        self.encoder = encoder or make_cnn_context_encoder(context_dim=context_dim)
        self.normalizer = normalizer or ThetaNormalizer()
        # Context standardization (identity until set_context_normalization is
        # called). Raw encoder outputs have arbitrary scale/offset; standardized
        # context conditions the coupling MLPs far better.
        self._ctx_mean = tf.constant(np.zeros((context_dim,), np.float32))
        self._ctx_std = tf.constant(np.ones((context_dim,), np.float32))
        masks = ([1.0, 0.0], [0.0, 1.0])
        self.transforms = [
            ConditionalAffineCoupling(
                masks[i % 2],
                context_dim=context_dim,
                hidden_units=hidden_units,
                name=f"coupling_{i + 1}",
            )
            for i in range(n_transforms)
        ]

    @property
    def flow_trainable_variables(self) -> list:
        """Trainable variables of the coupling stack only (excludes the encoder).

        Use this to train the flow head on a frozen encoder *without* mutating the
        encoder's ``trainable`` flag — flipping that flag on a shared Part-4 model
        silently freezes it for every later notebook cell that retrains it.
        """
        return [v for t in self.transforms for v in t.trainable_variables]

    def set_context_normalization(self, mean, std, eps: float = 1e-6) -> None:
        """Standardize encoder outputs: context = (z - mean) / max(std, eps)."""
        mean = np.asarray(mean, dtype=np.float32).reshape(-1)
        std = np.maximum(np.asarray(std, dtype=np.float32).reshape(-1), eps)
        if mean.shape != (self.context_dim,) or std.shape != (self.context_dim,):
            raise ValueError(f"mean/std must have shape ({self.context_dim},)")
        self._ctx_mean = tf.constant(mean)
        self._ctx_std = tf.constant(std)

    def context(self, x, training: bool = False) -> tf.Tensor:
        z = self.encoder(_as_flow_maps(x), training=training)
        return (z - self._ctx_mean) / self._ctx_std

    def _inverse(self, theta_norm: tf.Tensor, context: tf.Tensor):
        u = theta_norm
        log_det = tf.zeros(tf.shape(theta_norm)[0], dtype=tf.float32)
        for transform in reversed(self.transforms):
            u, inc = transform.inverse(u, context)
            log_det += inc
        return u, log_det

    def _forward(self, u: tf.Tensor, context: tf.Tensor):
        theta_norm = u
        log_det = tf.zeros(tf.shape(u)[0], dtype=tf.float32)
        for transform in self.transforms:
            theta_norm, inc = transform.forward(theta_norm, context)
            log_det += inc
        return theta_norm, log_det

    def log_prob_from_context(self, theta, context, training: bool = False) -> tf.Tensor:
        """Physical log q_phi(theta | context), shape (batch,).

        Split out from ``log_prob`` so a frozen-encoder training loop can compute
        the context once outside the gradient tape (or under tf.stop_gradient).
        """
        theta_norm = self.normalizer.normalize(theta)
        if self.bounded:
            tn = tf.clip_by_value(
                theta_norm, -1.0 + self._atanh_eps, 1.0 - self._atanh_eps
            )
            w = tf.atanh(tn)
            # theta_norm = tanh(w)  =>  log |dw/dtheta_norm| = -log(1 - tn^2)
            log_jac_squash = -tf.reduce_sum(tf.math.log1p(-tf.square(tn)), axis=-1)
        else:
            w = theta_norm
            log_jac_squash = tf.zeros(tf.shape(theta_norm)[0], dtype=tf.float32)
        u, inv_log_det = self._inverse(w, context)
        base_log_prob = -0.5 * tf.reduce_sum(
            tf.square(u) + tf.math.log(tf.constant(2.0 * np.pi, dtype=tf.float32)),
            axis=-1,
        )
        return (
            base_log_prob
            + inv_log_det
            + log_jac_squash
            - self.normalizer.log_abs_det_scale()
        )

    def log_prob(self, theta, x, training: bool = False) -> tf.Tensor:
        """Physical log q_phi(theta | x), shape (batch,)."""

        context = self.context(x, training=training)
        return self.log_prob_from_context(theta, context, training=training)

    def nll(self, theta, x, training: bool = False) -> tf.Tensor:
        return -tf.reduce_mean(self.log_prob(theta, x, training=training))

    def sample(self, x, num_samples: int) -> tf.Tensor:
        """Draw posterior samples. Returns shape (batch, num_samples, 2)."""

        context = self.context(x, training=False)
        batch_size = tf.shape(context)[0]
        u = tf.random.normal((num_samples, batch_size, self.param_dim))
        u_flat = tf.reshape(u, (-1, self.param_dim))
        context_rep = tf.repeat(context[None, :, :], num_samples, axis=0)
        context_flat = tf.reshape(context_rep, (-1, self.context_dim))
        w_flat, _ = self._forward(u_flat, context_flat)
        theta_norm_flat = tf.tanh(w_flat) if self.bounded else w_flat
        theta_flat = self.normalizer.denormalize(theta_norm_flat)
        theta = tf.reshape(theta_flat, (num_samples, batch_size, self.param_dim))
        return tf.transpose(theta, perm=[1, 0, 2])

    def posterior_samples(self, x_obs, num_samples: int) -> np.ndarray:
        samples = self.sample(x_obs, num_samples)
        return samples[0].numpy() if samples.shape[0] == 1 else samples.numpy()

    def predict_mean(self, x, num_samples: int = 2048) -> tf.Tensor:
        return tf.reduce_mean(self.sample(x, num_samples), axis=1)


def train_conditional_flow_posterior(
    flow_model: CNNConditionalFlowPosterior,
    param_prior,
    data_simulator,
    n_steps: int = 4000,
    batch_size: int = 128,
    learning_rate: float = 1e-3,
    lr_decay: bool = True,
    clip_norm: float = 5.0,
    freeze_encoder: bool = True,
    val_batch_size: int = 256,
    val_every: int = 100,
    progress: bool = True,
) -> dict[str, list[float]]:
    """Train q_phi(theta | x) with NLL: -flow.log_prob(theta, x).mean().

    Fixes over the original version:
    - The whole step (prior sample -> simulator -> encoder -> flow -> optimizer)
      runs inside ``tf.function``, so a Colab GPU is actually kept busy.
    - lr 1e-3 with cosine decay (the old 1e-4 constant left the zero-initialized
      couplings near the identity => posterior ~ base Gaussian blob).
    - ``freeze_encoder=True`` trains only the coupling stack via
      ``flow_model.flow_trainable_variables`` + ``tf.stop_gradient`` on the
      context. It does NOT touch ``encoder.trainable``, so a shared Part-4
      encoder is never silently frozen for later cells.
    - Missing gradients raise instead of being silently dropped.
    """

    # Build all variables before collecting them.
    theta0 = tf.cast(param_prior.sample(2), tf.float32)
    maps0 = data_simulator(theta0)
    flow_model.nll(theta0, maps0, training=False)

    schedule = (
        tf.keras.optimizers.schedules.CosineDecay(learning_rate, n_steps, alpha=0.05)
        if lr_decay
        else learning_rate
    )
    optimizer = tf.keras.optimizers.Adam(schedule, global_clipnorm=clip_norm)
    train_vars = (
        flow_model.flow_trainable_variables
        if freeze_encoder
        else list(flow_model.trainable_variables)
    )
    history: dict[str, list[float]] = {"step": [], "train_nll": [], "val_nll": []}

    @tf.function
    def _train_step():
        theta = tf.cast(param_prior.sample(batch_size), tf.float32)
        maps = data_simulator(theta)
        with tf.GradientTape() as tape:
            context = flow_model.context(maps, training=not freeze_encoder)
            if freeze_encoder:
                context = tf.stop_gradient(context)
            loss = -tf.reduce_mean(
                flow_model.log_prob_from_context(theta, context, training=True)
            )
        grads = tape.gradient(loss, train_vars)
        _check_grads(grads, train_vars, "CNN+Flow posterior")
        optimizer.apply_gradients(zip(grads, train_vars))
        return loss

    @tf.function
    def _val_step():
        theta = tf.cast(param_prior.sample(val_batch_size), tf.float32)
        maps = data_simulator(theta)
        return flow_model.nll(theta, maps, training=False)

    iterator = tqdm(range(n_steps), desc="CNN+Flow train") if progress else range(n_steps)
    for step in iterator:
        loss = _train_step()
        if step % val_every == 0 or step == n_steps - 1:
            history["step"].append(step)
            history["train_nll"].append(float(loss.numpy()))
            history["val_nll"].append(float(_val_step().numpy()))
            if progress:
                iterator.set_postfix(
                    train_nll=history["train_nll"][-1],
                    val_nll=history["val_nll"][-1],
                    refresh=False,
                )

    return history


class ConditionalScoreDiffusionPosterior(tf.keras.Model):
    """Score-based diffusion posterior q_phi(theta | z(x)) — NPSE-style (Part 6).

    Instead of an invertible flow, a small MLP learns the *score* of the
    posterior under a variance-preserving noising process ("epsilon-prediction",
    DDPM-style, trigonometric schedule alpha=cos(pi t/2), sigma=sin(pi t/2)):

        w_t = alpha_t * w_0 + sigma_t * eps,   eps ~ N(0, I),
        loss = E || eps_hat(w_t, t, z(x)) - eps ||^2.

    Like the bounded flow, the model lives in w = atanh(theta_norm) space, so
    q(theta | x) has support exactly on the prior rectangle.

    Sampling and log-density use the probability-flow ODE
        dw/dt = -(pi/2) tan(phi) w + (pi/2) sec(phi) eps_hat,  phi = pi t / 2,
    integrated with RK4. theta is 2-D, so the instantaneous change-of-variables
    term uses the EXACT divergence (2x2 Jacobian trace of eps_hat) — no
    Hutchinson estimator — making the grid log-density exact up to ODE error.
    """

    param_dim = 2

    def __init__(
        self,
        context_dim: int = 32,
        hidden_units: tuple[int, ...] = (128, 128, 128),
        encoder: tf.keras.Model | None = None,
        normalizer: ThetaNormalizer | None = None,
        n_fourier: int = 8,
        t_min: float = 1e-3,
        t_max: float = 0.9999,
        n_ode_steps: int = 96,
        name: str = "score_diffusion_posterior",
    ):
        super().__init__(name=name)
        self.context_dim = int(context_dim)
        self.t_min = float(t_min)
        self.t_max = float(t_max)
        self.n_ode_steps = int(n_ode_steps)
        self._atanh_eps = 1e-5
        self.encoder = encoder or make_cnn_context_encoder(context_dim=context_dim)
        self.normalizer = normalizer or ThetaNormalizer()
        self._ctx_mean = tf.constant(np.zeros((context_dim,), np.float32))
        self._ctx_std = tf.constant(np.ones((context_dim,), np.float32))
        # log-spaced Fourier time features: sin/cos(f * t)
        self._freqs = tf.constant(
            (np.pi * 2.0 ** np.arange(n_fourier)).astype(np.float32)
        )
        layers = [tf.keras.layers.Input(shape=(2 + 2 * n_fourier + context_dim,))]
        for h in hidden_units:
            layers.append(tf.keras.layers.Dense(h, activation="gelu"))
        # Zero-init the head: eps_hat = sigma_t * w + NN(...) then starts as the
        # EXACT solution for w ~ N(0, I) (the ODE's stationary point), so the
        # untrained posterior is a clean squashed Gaussian and — crucially — the
        # tails stay Gaussian wherever the residual net is small. Without this,
        # uncontrolled score extrapolation at |w| ~ 6 gets amplified by the
        # tanh-squash Jacobian (~e^21 at box corners) into fake boundary mass.
        layers.append(tf.keras.layers.Dense(self.param_dim, kernel_initializer="zeros"))
        self._net = tf.keras.Sequential(layers, name="score_net")

    # -- context handling (same pattern as the flow) ---------------------------
    @property
    def score_trainable_variables(self) -> list:
        """Trainable variables of the score net only (excludes the encoder)."""
        return list(self._net.trainable_variables)

    def set_context_normalization(self, mean, std, eps: float = 1e-6) -> None:
        mean = np.asarray(mean, dtype=np.float32).reshape(-1)
        std = np.maximum(np.asarray(std, dtype=np.float32).reshape(-1), eps)
        if mean.shape != (self.context_dim,) or std.shape != (self.context_dim,):
            raise ValueError(f"mean/std must have shape ({self.context_dim},)")
        self._ctx_mean = tf.constant(mean)
        self._ctx_std = tf.constant(std)

    def context(self, x, training: bool = False) -> tf.Tensor:
        z = self.encoder(_as_flow_maps(x), training=training)
        return (z - self._ctx_mean) / self._ctx_std

    # -- schedule + network ----------------------------------------------------
    @staticmethod
    def _alpha_sigma(t: tf.Tensor):
        phi = 0.5 * np.pi * t
        return tf.cos(phi), tf.sin(phi)

    def _time_embed(self, t: tf.Tensor) -> tf.Tensor:
        # t shape (batch, 1) -> (batch, 2 * n_fourier)
        ang = t * self._freqs[None, :]
        return tf.concat([tf.sin(ang), tf.cos(ang)], axis=-1)

    def eps_hat(self, w: tf.Tensor, t: tf.Tensor, context: tf.Tensor) -> tf.Tensor:
        # Residual (EDM-style) parameterization around the N(0, I) solution:
        # for w ~ N(0, I), the ideal prediction is eps_hat = sigma_t * w.
        h = tf.concat([w, self._time_embed(t), context], axis=-1)
        sigma_t = tf.sin(0.5 * np.pi * t)
        return sigma_t * w + self._net(h)

    def call(self, inputs, training=False):  # build hook
        w, t, context = inputs
        return self.eps_hat(w, t, context)

    def _theta_to_w(self, theta) -> tuple[tf.Tensor, tf.Tensor]:
        """Physical theta -> w space; also return the log |dw/dtheta| Jacobian."""
        theta_norm = self.normalizer.normalize(theta)
        tn = tf.clip_by_value(theta_norm, -1.0 + self._atanh_eps, 1.0 - self._atanh_eps)
        w = tf.atanh(tn)
        log_jac = -tf.reduce_sum(tf.math.log1p(-tf.square(tn)), axis=-1) - \
            self.normalizer.log_abs_det_scale()
        return w, log_jac

    def _w_to_theta(self, w: tf.Tensor) -> tf.Tensor:
        return self.normalizer.denormalize(tf.tanh(w))

    # -- training loss ---------------------------------------------------------
    def dsm_loss(self, theta, context) -> tf.Tensor:
        """Denoising score matching loss, mean over batch."""
        w0, _ = self._theta_to_w(theta)
        n = tf.shape(w0)[0]
        t = tf.random.uniform((n, 1), self.t_min, self.t_max)
        eps = tf.random.normal(tf.shape(w0))
        a, s = self._alpha_sigma(t)
        w_t = a * w0 + s * eps
        pred = self.eps_hat(w_t, t, context)
        return tf.reduce_mean(tf.reduce_sum(tf.square(pred - eps), axis=-1))

    # -- probability-flow ODE in log-SNR time ----------------------------------
    # In plain t the velocity carries a sec(pi t/2) factor that blows up as
    # t -> 1, and uniform-step RK4 in the stiff region wrecks normalization.
    # Substituting lambda = log tan(pi t / 2) (log noise-to-signal, DPM-Solver
    # style) gives  dw/dlambda = -sin^2(phi) w + sin(phi) eps_hat,  with all
    # coefficients bounded in [0, 1] — uniform steps in lambda are accurate.

    def _lambda_bounds(self) -> tuple[float, float]:
        lam_min = float(np.log(np.tan(0.5 * np.pi * self.t_min)))
        lam_max = float(np.log(np.tan(0.5 * np.pi * self.t_max)))
        return lam_min, lam_max

    @staticmethod
    def _phi_of_lambda(lam: float) -> tuple[float, float]:
        """Return (sin phi, physical t) for lambda = log tan(phi)."""
        phi = float(np.arctan(np.exp(lam)))
        return float(np.sin(phi)), float(2.0 * phi / np.pi)

    def _velocity(self, w: tf.Tensor, lam: float, context: tf.Tensor) -> tf.Tensor:
        s, t_phys = self._phi_of_lambda(lam)
        tt = tf.fill((tf.shape(w)[0], 1), tf.constant(t_phys, tf.float32))
        e = self.eps_hat(w, tt, context)
        return -(s * s) * w + s * e

    def _velocity_and_div(self, w, lam: float, context):
        """Velocity in lambda-time and its EXACT divergence (2-D Jacobian trace)."""
        s, t_phys = self._phi_of_lambda(lam)
        tt = tf.fill((tf.shape(w)[0], 1), tf.constant(t_phys, tf.float32))
        with tf.GradientTape() as tape:
            tape.watch(w)
            e = self.eps_hat(w, tt, context)
        jac = tape.batch_jacobian(e, w)  # (batch, 2, 2)
        tr = tf.linalg.trace(jac)
        v = -(s * s) * w + s * e
        div = -(s * s) * 2.0 + s * tr
        return v, div

    def sample(self, x, num_samples: int) -> tf.Tensor:
        """Posterior samples via the probability-flow ODE (RK4 in lambda-time).

        Returns shape (batch, num_samples, 2), inside the prior box by
        construction (tanh squash).
        """
        context = self.context(x, training=False)
        batch_size = tf.shape(context)[0]
        ctx = tf.reshape(
            tf.repeat(context[None, :, :], num_samples, axis=0),
            (-1, self.context_dim),
        )
        w = tf.random.normal((num_samples * batch_size, self.param_dim))
        lam_min, lam_max = self._lambda_bounds()
        lams = np.linspace(lam_max, lam_min, self.n_ode_steps + 1)
        for i in range(self.n_ode_steps):
            l0, l1 = float(lams[i]), float(lams[i + 1])
            h = l1 - l0  # negative
            k1 = self._velocity(w, l0, ctx)
            k2 = self._velocity(w + 0.5 * h * k1, 0.5 * (l0 + l1), ctx)
            k3 = self._velocity(w + 0.5 * h * k2, 0.5 * (l0 + l1), ctx)
            k4 = self._velocity(w + h * k3, l1, ctx)
            w = w + (h / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        theta = tf.reshape(
            self._w_to_theta(w), (num_samples, batch_size, self.param_dim)
        )
        return tf.transpose(theta, perm=[1, 0, 2])

    def posterior_samples(self, x_obs, num_samples: int) -> np.ndarray:
        samples = self.sample(x_obs, num_samples)
        return samples[0].numpy() if samples.shape[0] == 1 else samples.numpy()

    def log_prob_from_context(self, theta, context) -> tf.Tensor:
        """Exact-divergence probability-flow log q(theta | context), shape (batch,)."""
        w, log_jac_squash = self._theta_to_w(theta)
        logp_acc = tf.zeros(tf.shape(w)[0], dtype=tf.float32)
        lam_min, lam_max = self._lambda_bounds()
        lams = np.linspace(lam_min, lam_max, self.n_ode_steps + 1)
        for i in range(self.n_ode_steps):
            l0, l1 = float(lams[i]), float(lams[i + 1])
            h = l1 - l0
            k1, d1 = self._velocity_and_div(w, l0, context)
            k2, d2 = self._velocity_and_div(w + 0.5 * h * k1, 0.5 * (l0 + l1), context)
            k3, d3 = self._velocity_and_div(w + 0.5 * h * k2, 0.5 * (l0 + l1), context)
            k4, d4 = self._velocity_and_div(w + h * k3, l1, context)
            w = w + (h / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
            logp_acc += (h / 6.0) * (d1 + 2.0 * d2 + 2.0 * d3 + d4)
        # log p_{lam_min}(w_0) = log p_{lam_max}(w_T) + int div v dlambda
        base = -0.5 * tf.reduce_sum(
            tf.square(w) + tf.math.log(tf.constant(2.0 * np.pi, tf.float32)), axis=-1
        )
        return base + logp_acc + log_jac_squash

    def log_prob(self, theta, x, training: bool = False) -> tf.Tensor:
        context = self.context(x, training=training)
        return self.log_prob_from_context(theta, context)


def train_score_diffusion_posterior(
    diff_model: ConditionalScoreDiffusionPosterior,
    param_prior,
    data_simulator,
    n_steps: int = 6000,
    batch_size: int = 128,
    learning_rate: float = 1e-3,
    lr_decay: bool = True,
    clip_norm: float = 5.0,
    freeze_encoder: bool = True,
    val_batch_size: int = 256,
    val_every: int = 100,
    progress: bool = True,
) -> dict[str, list[float]]:
    """Train the diffusion posterior with denoising score matching.

    Same conventions as ``train_conditional_flow_posterior``: fully graph-mode
    steps (prior sample -> simulator -> encoder -> DSM loss -> optimizer),
    cosine LR decay, global gradient clipping, ``freeze_encoder`` keeps the
    encoder untouched via variable selection + stop_gradient (never by mutating
    ``encoder.trainable``), and missing gradients raise.
    """

    # Build all variables before collecting them.
    theta0 = tf.cast(param_prior.sample(2), tf.float32)
    maps0 = data_simulator(theta0)
    ctx0 = diff_model.context(maps0, training=False)
    diff_model.dsm_loss(theta0, ctx0)

    schedule = (
        tf.keras.optimizers.schedules.CosineDecay(learning_rate, n_steps, alpha=0.05)
        if lr_decay
        else learning_rate
    )
    optimizer = tf.keras.optimizers.Adam(schedule, global_clipnorm=clip_norm)
    train_vars = (
        diff_model.score_trainable_variables
        if freeze_encoder
        else list(diff_model.trainable_variables)
    )
    history: dict[str, list[float]] = {"step": [], "train_loss": [], "val_loss": []}

    @tf.function
    def _train_step():
        theta = tf.cast(param_prior.sample(batch_size), tf.float32)
        maps = data_simulator(theta)
        with tf.GradientTape() as tape:
            context = diff_model.context(maps, training=not freeze_encoder)
            if freeze_encoder:
                context = tf.stop_gradient(context)
            loss = diff_model.dsm_loss(theta, context)
        grads = tape.gradient(loss, train_vars)
        _check_grads(grads, train_vars, "score diffusion posterior")
        optimizer.apply_gradients(zip(grads, train_vars))
        return loss

    @tf.function
    def _val_step():
        theta = tf.cast(param_prior.sample(val_batch_size), tf.float32)
        maps = data_simulator(theta)
        context = diff_model.context(maps, training=False)
        return diff_model.dsm_loss(theta, context)

    iterator = tqdm(range(n_steps), desc="Diffusion train") if progress else range(n_steps)
    for step in iterator:
        loss = _train_step()
        if step % val_every == 0 or step == n_steps - 1:
            history["step"].append(step)
            history["train_loss"].append(float(loss.numpy()))
            history["val_loss"].append(float(_val_step().numpy()))
            if progress:
                iterator.set_postfix(
                    train=history["train_loss"][-1],
                    val=history["val_loss"][-1],
                    refresh=False,
                )
    return history


def prior_bounds_diagnostic(
    theta_samples: np.ndarray,
    low: np.ndarray | None = None,
    high: np.ndarray | None = None,
    atol: float = 1e-6,
) -> dict[str, float]:
    """Return simple fractions of samples outside the physical prior rectangle.

    ``atol`` absorbs float32 rounding at the box boundary: tanh-squashed
    samplers can emit values ~1e-8 past the edge purely from
    ``tanh(w) * scale + loc`` rounding, which is not a genuine support leak.
    """

    if low is None:
        low = PRIOR_LOW
    if high is None:
        high = PRIOR_HIGH
    samples = np.asarray(theta_samples, dtype=np.float32)
    low = np.asarray(low, dtype=np.float32)
    high = np.asarray(high, dtype=np.float32)
    below = samples < (low[None, :] - atol)
    above = samples > (high[None, :] + atol)
    outside = np.any(below | above, axis=1)
    return {
        "frac_outside": float(np.mean(outside)),
        "frac_omega_m_outside": float(np.mean(below[:, 0] | above[:, 0])),
        "frac_sigma8_outside": float(np.mean(below[:, 1] | above[:, 1])),
    }


def plot_flow_posterior_samples(
    theta_samples: np.ndarray,
    title: str = "CNN+Flow posterior samples",
    ax=None,
    fid: np.ndarray | None = None,
    low: np.ndarray | None = None,
    high: np.ndarray | None = None,
    clamp_for_plot: bool = True,
):
    """Scatter plot for posterior samples in physical (Omega_M, sigma_8)."""

    import matplotlib.pyplot as plt

    if fid is None:
        fid = PARAM_FID
    if low is None:
        low = PRIOR_LOW
    if high is None:
        high = PRIOR_HIGH
    samples = np.asarray(theta_samples, dtype=np.float32)
    if clamp_for_plot:
        samples = np.clip(samples, low, high)
    if ax is None:
        _, ax = plt.subplots(figsize=(7, 6))
    ax.scatter(samples[:, 0], samples[:, 1], s=6, alpha=0.18, label="CNN+Flow")
    ax.scatter(fid[0], fid[1], marker="*", s=180, color="red", edgecolor="black", label="fiducial")
    ax.set_xlim(float(low[0]), float(high[0]))
    ax.set_ylim(float(low[1]), float(high[1]))
    ax.set_xlabel(r"$\Omega_M$")
    ax.set_ylabel(r"$\sigma_8$")
    ax.set_title(title)
    ax.legend()
    return ax


def plot_cnn_posterior_comparison(
    flow_samples: np.ndarray,
    comparison_grids: list[tuple[np.ndarray, np.ndarray, np.ndarray, str]] | None = None,
    title: str = "CNN posterior comparison",
    ax=None,
    fid: np.ndarray | None = None,
    low: np.ndarray | None = None,
    high: np.ndarray | None = None,
):
    """Overlay CNN+Flow samples with available posterior grids (CNN+MDN/true/etc.)."""

    import matplotlib.pyplot as plt

    if fid is None:
        fid = PARAM_FID
    if low is None:
        low = PRIOR_LOW
    if high is None:
        high = PRIOR_HIGH
    if ax is None:
        _, ax = plt.subplots(figsize=(7, 6))

    samples = np.asarray(flow_samples, dtype=np.float32)
    ax.scatter(samples[:, 0], samples[:, 1], s=5, alpha=0.14, color="#984ea3", label="CNN+Flow samples")

    if comparison_grids:
        linestyles = ["-", "--", ":", "-."]
        colors = ["#377eb8", "#e41a1c", "#4daf4a", "#ff7f00"]
        for i, (O, S, prob, label) in enumerate(comparison_grids):
            lvls = hpd_levels(prob, (0.95, 0.68))
            cs = ax.contour(
                O,
                S,
                prob,
                levels=lvls,
                colors=[colors[i % len(colors)]] * len(lvls),
                linestyles=[linestyles[i % len(linestyles)]] * len(lvls),
                linewidths=2,
            )
            ax.clabel(cs, fmt={lvls[0]: f"{label} 95%", lvls[1]: f"{label} 68%"})

    ax.scatter(fid[0], fid[1], marker="*", s=180, color="red", edgecolor="black", zorder=10, label="fiducial")
    ax.set_xlim(float(low[0]), float(high[0]))
    ax.set_ylim(float(low[1]), float(high[1]))
    ax.set_xlabel(r"$\Omega_M$")
    ax.set_ylabel(r"$\sigma_8$")
    ax.set_title(title)
    ax.legend()
    return ax


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    maps = rng.standard_normal((4, 64, 64)).astype(np.float32) * 0.01
    diff, ok = compare_handcrafted_numpy_vs_tf(maps, atol=1e-3)
    print("max|numpy - tf|:", diff, "ok:", ok)
    if not ok:
        print(
            "(Use TF path for Parts 3–4 if differences matter; see module docstring.)"
        )
