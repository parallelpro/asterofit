"""Corner plots, echelle diagrams and HR diagrams.

Figures are created without pyplot, so they need no display, never touch the
caller's current figure, and are freed without an explicit close. In a notebook,
returning one from a cell displays it.
"""

import corner
import matplotlib as mpl
import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from .summary import QUANTILES, quantile

__all__ = ["echelle", "plot_parameter_distributions", "plot_HR_diagrams", "plot_seis_echelles"]

MARKERS = ("o", "^", "s", "v")  # l = 0, 1, 2, 3
COLORS = ("blue", "red", "green", "orange")


def _new_figure(figsize):
    figure = Figure(figsize=figsize)
    FigureCanvasAgg(figure)
    return figure


def plot_parameter_distributions(samples, estimates, probs):
    """Corner plot of parameter samples weighted by ``probs``.

    Parameters
    ----------
    samples : (Nsample, Nparam) array
        Parameters without any finite value are left out.
    estimates : sequence of str, the parameter names
    probs : (Nsample,) array
    """
    samples = np.asarray(samples, dtype=float)
    shown = np.any(np.isfinite(samples), axis=0)
    samples = samples[:, shown]
    labels = [name for name, show in zip(estimates, shown) if show]
    ranges = []
    for low, high in zip(np.nanmin(samples, axis=0), np.nanmax(samples, axis=0)):
        ranges.append((low, high) if low < high else (low - 1, high + 1))

    n_param = len(labels)
    size = 2 * (0.7 + n_param + 0.05 * (n_param - 1))  # corner's own proportions
    figure = corner.corner(samples, range=ranges, labels=labels, weights=probs,
                           fig=_new_figure((size, size)))
    # draw the quantiles here so that they are the ones in the summary tables
    axes = np.reshape(figure.axes, (n_param, n_param))
    for i, values in enumerate(quantile(samples, QUANTILES, probs).T):
        for value in values:
            axes[i, i].axvline(value, ls="dashed", color="k")
    return figure


def plot_seis_echelles(obs_freq, obs_e_freq, obs_l, mod_freq, model_chi2, Dnu, mod_freq_sc=None):
    """Echelle diagram of observed modes (filled) and several models (open symbols).

    Darker models have a lower chi2. With ``mod_freq_sc``, a second panel shows the
    surface-corrected frequencies.

    Parameters
    ----------
    obs_freq, obs_l : (Nmode,) arrays
    obs_e_freq : (Nmode,) array, not used
    mod_freq, mod_freq_sc : (Nmodel, Nmode) arrays, matched to ``obs_freq``
    model_chi2 : (Nmodel,) array
    Dnu : float
    """
    panels = {"Before correction": mod_freq}
    if mod_freq_sc is not None:
        panels["After correction"] = mod_freq_sc
    figure = _new_figure((6 * len(panels), 5))
    axes = figure.subplots(1, len(panels), squeeze=False)[0]
    colors = mpl.cm.ScalarMappable(mpl.colors.Normalize(np.min(model_chi2), np.max(model_chi2)), "gray")

    def draw(ax, freq, l, **style):
        ax.scatter(np.concatenate([freq % Dnu, freq % Dnu + Dnu]), np.tile(freq, 2),
                   marker=MARKERS[l], **style)

    worst_first = np.argsort(model_chi2)[::-1]
    for ax, (title, frequencies) in zip(axes, panels.items()):
        for l in range(len(MARKERS)):
            mask = obs_l == l
            draw(ax, obs_freq[mask], l, color=COLORS[l], zorder=1)
            for model in worst_first:
                draw(ax, frequencies[model][mask], l, facecolors="none",
                     edgecolors=[colors.to_rgba(model_chi2[model])], zorder=2)
        ax.set(xlim=(0, 2 * Dnu), ylim=(np.min(obs_freq) - 4 * Dnu, np.max(obs_freq) + 4 * Dnu),
               xlabel=f"Frequency mod Dnu {Dnu:0.3f}", ylabel="Frequency", title=title)

    figure.subplots_adjust(right=0.8)
    figure.colorbar(colors, cax=figure.add_axes([0.85, 0.15, 0.02, 0.7]), label="chi2")
    return figure


def plot_HR_diagrams(samples, estimates, zvals=None,
                     Teff=("Teff", "log_Teff"), lum=("luminosity", "log_L", "lum"),
                     delta_nu=("delta_nu", "delta_nu_scaling", "delta_nu_freq", "dnu"),
                     nu_max=("nu_max", "numax"), log_g=("log_g", "logg")):
    """Scatter plots of luminosity, Dnu, numax and log g against Teff.

    Not used by the pipeline. The keyword arguments list the column names accepted
    for each quantity; every one present in ``estimates`` gets a panel.

    Parameters
    ----------
    samples : (Nsample, Nparam) array
    estimates : sequence of str, the parameter names
    zvals : (Nsample,) array, optional
        Colour of each sample, e.g. its log-likelihood.

    Returns
    -------
    Figure, or None if there is no Teff or nothing to plot against it.
    """
    names = list(estimates)
    x_name = next((name for name in Teff if name in names), None)
    y_names = [name for name in (*lum, *delta_nu, *nu_max, *log_g) if name in names]
    if x_name is None or not y_names:
        return None

    n_col = int(np.ceil(len(y_names) ** 0.5))
    n_row = int(np.ceil(len(y_names) / n_col))
    figure = _new_figure((2.6 * n_col + 1.2, 2.6 * n_row + 0.6))
    axes = figure.subplots(n_row, n_col, squeeze=False).ravel()
    x = samples[:, names.index(x_name)]
    for ax, name in zip(axes, y_names):
        y = samples[:, names.index(name)]
        points = ax.scatter(x, y, marker=".", c=zvals, cmap="jet", s=1)
        limits = quantile(y, (0.002, 0.998))
        ax.set(xlabel=x_name, ylabel=name, xlim=quantile(x, (0.998, 0.002)),
               ylim=limits if name in lum else limits[::-1])
    for ax in axes[len(y_names):]:
        ax.set_visible(False)

    figure.subplots_adjust(right=0.85, wspace=0.35, hspace=0.35)
    if zvals is not None:
        figure.colorbar(points, cax=figure.add_axes([0.88, 0.15, 0.02, 0.7]), label="Log(likelihood)")
    return figure


def echelle(freq, power, period, fmin=None, fmax=None, echelletype="single", offset=0.0):
    """Fold a power spectrum into an echelle map. Not used by the pipeline.

    Parameters
    ----------
    freq, power : (N,) arrays
    period : float, the large separation to fold by
    fmin, fmax : float, optional, frequency range
    echelletype : 'single', or 'replicated' for two periods side by side
    offset : float, horizontal shift

    Returns
    -------
    x, y : 1-d arrays
    z : 2-d array, to be drawn with e.g. ``ax.contourf(x, y, z)``
    """
    if echelletype not in ("single", "replicated"):
        raise ValueError("echelletype must be 'single' or 'replicated'")
    if len(freq) != len(power):
        raise ValueError("freq and power must have equal size")

    fmin = (0.0 if fmin is None else fmin) - offset
    fmax = (np.nanmax(freq) if fmax is None else fmax) - offset
    freq = np.asarray(freq) - offset
    fmin = 0.0 if fmin <= 0 else fmin - fmin % period

    step = np.median(np.diff(freq)) * 0.1
    n_stack = int((fmax - fmin) / period)
    n_element = int(period / step)
    n_period = 1 if echelletype == "single" else 2

    # one row per order, sampled at the same phases in each
    phase = np.arange(n_element * n_period) * step
    rows = np.interp(fmin + np.arange(n_stack)[:, None] * period + phase, freq, power)
    x = np.arange(1, n_element * n_period + 1) / n_element * period
    # each order is drawn as a flat band: its row appears at both of its edges
    edges = fmin + np.arange(n_stack + 1) * period
    y = np.column_stack([edges[:-1], edges[1:]]).ravel()
    return x, y, np.repeat(rows, 2, axis=0)
