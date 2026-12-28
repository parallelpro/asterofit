"""The figures of a star, and an HR diagram and echelle map for use in notebooks."""

import numpy as np
from matplotlib import rc_context
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from scipy.ndimage import gaussian_filter, gaussian_filter1d

from .chi2 import common_function, mode_variance, seismic_parts
from .config import read_labels
from .sheet import (
    BLUE,
    DATA,
    DEGREES,
    DPI,
    GREEN,
    INK,
    LIGHT,
    MUTED,
    PURPLE,
    RED,
    STYLE,
    interval,
    number,
    sheet,
)
from .summary import median_and_errors, model_weights, quantile

__all__ = ["plot_posterior", "plot_echelle", "plot_constraints", "plot_HR_diagrams", "echelle"]

MU = r"$\mu$Hz"
# The posterior from all constraints is filled; those from one kind of constraints are lines.
PARTS = {"chi2_classical": ("classical only", GREEN), "chi2_seismic": ("seismic only", PURPLE)}
# Parts of the seismic chi2 that are not a degree.
PART_LABELS = {"ratios": "ratios", "epsilon": r"$\epsilon$", "lowest": r"lowest $\ell=0$"}
SHARES = 0.95, 0.68  # of the weight inside of a contour
CELLS, BLUR = 40, 1.5  # cells per axis of a distribution, and its smoothing in cells
N_MODELS = 10  # most probable models shown in the echelle


def _label(name, values, labels):
    """How a column is called in a figure, and the factor its values are multiplied by."""
    if name in labels:
        return labels[name]["label"], labels[name]["factor"]
    size = np.max(np.abs(values), initial=0, where=np.isfinite(values))
    if size == 0 or 1e-3 <= size < 1e5:
        return name, 1
    power = 3 * int(np.floor(np.log10(size) / 3))
    return rf"{name} ($10^{{{power}}}$)".replace("-", "−"), 10.0**-power


def _name(star, config):
    return f"{config.star_id_column} {star.star_id}"


def _results(row, names, columns, table, labels):
    """The column of results that is common to all figures, with ``table`` in the middle."""
    flags = dict.fromkeys(row["flag"].split(";"), "") if row["flag"] else {"none": ""}
    best = {"total": "chi2", "classical": "chi2_classical", "seismic": "chi2_seismic"}
    result = {"Flags": flags}
    if names:
        lines = result["Median and 68% interval"] = {}
        for name in names:
            label, factor = _label(name, columns[name], labels)
            lines[label] = interval(*(row[name + end] * factor for end in ("", "_minus", "_plus")))
    return result | table | {
        r"$\chi^2$ of the best model": {k: number(row[v]) for k, v in best.items() if v in row},
        "Models": {"kept": number(row["n_models"]), "effective number": f"{row['n_effective']:.0f}"}}


def plot_posterior(star, columns, row, config, path=None):
    """Corner plot of the columns in ``config.corner``.

    Filled contours enclose 68 and 95% of the weight. If there are both classical and
    seismic constraints, lines enclose 68% of the weight that each gives alone. Red lines
    mark the model with the lowest chi2.

    Parameters
    ----------
    star : StarObs
    columns : dict of arrays, the kept models as in data.h5
    row : dict, the results of the star from :func:`asterofit.summary.summary_row`
    config : Config
    path : optional, where to save the figure
    """
    names = [name for name in config.corner if np.any(np.isfinite(columns[name]))]
    weights = model_weights(columns)
    parts = {name: model_weights(columns, name) for name in PARTS if name in columns}
    if len(parts) < 2:
        parts = {}
    best = int(np.argmin(columns["chi2"]))
    values, labels, ranges = [], [], []
    for name in names:
        label, factor = _label(name, columns[name], config.labels)
        values.append(columns[name] * factor)
        labels.append(label)
        ranges.append(_range(values[-1], weights, parts.values()))

    n = max(1, len(names))
    results = _results(row, config.summary_columns, columns, {}, config.labels)
    with sheet(_name(star, config), "Posterior of the parameters", results, (6.4 / n,) * n, (n,) * n, path,
               gap=0.06, between=0.06) as (figure, axes):
        for i, ax in enumerate(axes):
            down, right = divmod(i, n)
            if right > down or not names:
                ax.set_axis_off()
                continue
            x = values[right]
            if right < down:
                y = values[down]
                _joint(ax, x, y, weights, ranges[right], ranges[down])
                for name, part in parts.items():
                    _joint(ax, x, y, part, ranges[right], ranges[down], color=PARTS[name][1])
                ax.axhline(y[best], color=RED, lw=0.8)
                ax.set_ylim(ranges[down])
            else:
                _marginal(ax, x, weights, ranges[right])
                for name, part in parts.items():
                    _marginal(ax, x, part, ranges[right], color=PARTS[name][1])
                ax.set_title(labels[right], loc="left", pad=3)
                ax.set_ylim(0, None)
            ax.axvline(x[best], color=RED, lw=0.8)
            ax.set_xlim(ranges[right])
            ax.locator_params(nbins=3)
            ax.tick_params(axis="x", labelrotation=45, labelbottom=down == n - 1)
            ax.tick_params(axis="y", labelleft=right == 0 < down, left=right < down)
            ax.ticklabel_format(useOffset=False)
            if right == 0 < down:
                ax.set_ylabel(labels[down])
                ax.yaxis.set_label_coords(-0.53 * n / 6.4, 0.5)  # in inches, whatever the size of the panels
        keys = [("all constraints", dict(color=BLUE, lw=5, solid_capstyle="butt"))]
        keys += [(PARTS[name][0], dict(color=PARTS[name][1])) for name in parts]
        keys += [("best model", dict(color=RED, lw=0.8))]
        lines = [axes[0].plot([], [], **style)[0] for _, style in keys]
        figure.legend(lines, [key for key, _ in keys], loc="upper right", frameon=False, borderaxespad=0, borderpad=0,
                      bbox_to_anchor=(7.1 / figure.get_figwidth(), 1 - 0.85 / figure.get_figheight()))
    return figure


def _range(x, weights, parts):
    """The interval that holds nearly all of the weight, and 68% of that of every part."""
    ends = [quantile(x, q, np.where(np.isfinite(x), w, 0)).ravel()
            for q, w in (((0.002, 0.998), weights), *(((0.16, 0.84), part) for part in parts))]
    low, high = np.min(ends), np.max(ends)
    room = 0.08 * (high - low) or 0.01 * abs(low) or 1.0
    return low - room, high + room


def _marginal(ax, x, weights, limits, color=None):
    use = np.isfinite(x)
    counts, edges = np.histogram(x[use], CELLS, limits, weights=weights[use])
    counts = gaussian_filter1d(counts, BLUR, mode="constant") / max(weights[use].sum(), 1e-300)
    if color is None:
        ax.stairs(counts, edges, fill=True, color=LIGHT)
    ax.stairs(counts, edges, color=color or BLUE, baseline=None)


def _joint(ax, x, y, weights, x_range, y_range, color=None):
    """Contours that enclose given shares of the weight."""
    use = np.isfinite(x) & np.isfinite(y)
    counts, *edges = np.histogram2d(x[use], y[use], CELLS, (x_range, y_range), weights=weights[use])
    counts = gaussian_filter(counts, BLUR, mode="constant").T
    fall = np.sort(counts.ravel())[::-1]
    if not fall[0] > 0:
        return
    # shares of all the weight, also of what is outside of the panel
    inside = np.cumsum(fall) / weights[use].sum()
    levels = [fall[min(np.searchsorted(inside, share), len(fall) - 1)] for share in SHARES]
    middle = [0.5 * (e[1:] + e[:-1]) for e in edges]
    if color is not None:
        if 0 < levels[1] < fall[0]:
            ax.contour(*middle, counts, [levels[1]], colors=[color], linewidths=1)
    elif 0 < levels[0] < levels[1] < fall[0]:
        ax.contourf(*middle, counts, [*levels, fall[0]], colors=[LIGHT, BLUE])


def plot_echelle(star, columns, row, config, path=None):
    """Echelle diagram, and the differences between model and observed frequencies.

    Open symbols are observed modes, dots those of the best model and, paler, of the ten most
    probable ones. The panel on the right shows the mean difference and its scatter over the
    models, by weight. With surface_method "marginalized", the offsets allowed for are shaded.
    With "ratios" and "epsilon", a third panel shows what is compared instead of frequencies.

    See :func:`plot_posterior` for the parameters.
    """
    weights = model_weights(columns)
    probable = np.argsort(-weights, kind="stable")[:N_MODELS]
    probable = probable[weights[probable] > 0]
    best = int(np.argmin(columns["chi2"]))
    corrected = config.correct_surface
    freq = columns["mod_freq_sc" if corrected else "mod_freq"]

    radial = star.freq[star.l == 0] / star.Dnu
    # epsilon is only known up to an integer; it is between 0.6 and 1.6 in most stars
    eps = (np.angle(np.mean(np.exp(2j * np.pi * radial))) / (2 * np.pi) - 0.6) % 1 + 0.6
    left = eps - 0.25

    def phase(nu):
        return (nu / star.Dnu - left) % 1 + left

    total = weights.sum()
    mean = weights @ freq / total
    scatter = np.sqrt(weights @ (freq - mean) ** 2 / total)
    names = [name for name in config.derived_columns if name in columns]
    seismic = {}
    for part in seismic_parts(star, config):
        name = PART_LABELS.get(part) or rf"$\ell={part[1:]}$"
        seismic[rf"$\chi^2$, {name}"] = number(columns[f"chi2_seismic_{part}"][best])
    table = {
        "Observed": {rf"$\nu_{{\rm max}}$ ({MU})": number(star.numax), rf"$\Delta\nu$ ({MU})": number(star.Dnu),
                     r"$\epsilon$": number(round(eps, 3))},
        "Modes and errors": {rf"$\ell={l:.0f}$": f"{np.sum(star.l == l)},  {np.median(star.freq_err[star.l == l]):.3f} {MU}"
                             for l in star.degrees}
        | ({"error of the models": f"{star.model_freq_err:.3f} {MU}"} if star.model_freq_err is not None else {}),
        "Surface effect": {"method": config.surface_method},
        "Seismic fit of the best model": seismic}

    room = 0.6 * star.Dnu
    limits = star.freq.min() - room, star.freq.max() + room
    results = _results(row, names, columns, table, config.labels)
    with sheet(_name(star, config), "Echelle, and differences to the models", results, (6.3,),
               (3 if config.compare_phases else 2,), path) as (figure, (ax, right, *third)):
        right.axvline(0, color=INK, lw=0.8)
        if config.marginalize_surface:
            nu = np.linspace(*limits, 200)
            allowed = config.surface_max_offset * star.Dnu * (nu / star.numax) ** config.surface_offset_exponent
            right.fill_betweenx(nu, 0, allowed, color=LIGHT, alpha=0.5, lw=0, label="allowed offset")
        reach = [0.0]
        keys = right if third else ax  # where there is room for the legend
        for l in star.degrees:
            marker, color = DEGREES.get(int(l), ("D", MUTED))
            mask = star.l == l
            nu = star.freq[mask]
            models = freq[probable][:, mask].ravel()
            ax.plot(phase(models), models, ".", color=color, ms=4, mew=0, alpha=0.45)
            ax.plot(phase(freq[best, mask]), freq[best, mask], ".", color=color, ms=5)
            ax.plot(phase(nu), nu, marker, mfc="none", mec=color, ms=5, mew=1.1)
            keys.plot([], [], marker, mfc="none", mec=color, ms=5, mew=1.1, label=rf"$\ell={l:.0f}$")
            error = np.hypot(scatter[mask], star.freq_err[mask])
            right.errorbar(mean[mask] - nu, nu, xerr=error, fmt=marker, mfc="none", mec=color, ecolor=color, ms=5,
                           mew=1.1, elinewidth=0.8)
            reach += [*(mean[mask] - nu - error), *(mean[mask] - nu + error)]
            if corrected:
                before = (weights @ columns["mod_freq"] / total)[mask] - nu
                right.plot(before, nu, ".", color=color, ms=4)
                reach += [*before]
        ax.plot([], [], ".", color=INK, ms=5, label="best model")
        ax.plot([], [], ".", color=INK, ms=4, mew=0, alpha=0.45, label="others")
        if corrected:
            right.plot([], [], "o", mfc="none", mec=MUTED, ms=5, mew=1.1, label="corrected")
            right.plot([], [], ".", color=MUTED, ms=4, label="not corrected")
        low, high = min(reach), max(reach)
        margin = 0.12 * (high - low) or 1.0
        ax.set(xlim=(left, left + 1), ylim=limits, xlabel=r"$\nu/\Delta\nu$ $-$ order", ylabel=f"Frequency ({MU})")
        right.set(xlim=(low - margin, high + margin), ylim=limits, yticklabels=[], xlabel=f"Model $-$ observed ({MU})")
        for panel in third:
            _phases(panel, star, columns, probable, best, config)
            panel.set(ylim=limits, yticklabels=[])
    return figure


def _phases(ax, star, columns, probable, best, config):
    """What surface_method "ratios" or "epsilon" compares, against frequency."""
    variance = mode_variance(columns["mod_freq"] - star.freq, star, config)
    if config.surface_method == "ratios":
        ratios = star.ratios
        error = np.sqrt(ratios.gradient**2 @ variance)
        for kind in ratios.kinds:
            marker, color = DEGREES[2 if kind == "r02" else 1]
            use = ratios.kind == kind
            nu, models = ratios.freq[use], columns["mod_ratios"][:, use]
            ax.plot(models[probable].T, nu, "-", color=color, lw=0.6, alpha=0.3)
            ax.plot(models[best], nu, "-", color=color, lw=1.2)
            ax.errorbar(ratios.value[use], nu, xerr=error[use], fmt=marker, mfc="none", mec=color, ecolor=color, ms=5,
                        mew=1.1, elinewidth=0.8, label=f"$r_{{{kind[1:]}}}$")
        ax.set_xlabel("Ratio (lines: models)")
        return
    difference = columns["diff_eps"][best]
    for l in star.degrees:
        marker, color = DEGREES.get(int(l), ("D", MUTED))
        mask = star.l == l
        ax.errorbar(difference[mask], star.freq[mask], xerr=np.sqrt(variance[mask]) / star.Dnu, fmt=marker, mfc="none",
                    mec=color, ecolor=color, ms=5, mew=1.1, elinewidth=0.8)
    nu = np.linspace(star.freq.min(), star.freq.max(), 200)
    ax.plot(common_function(difference[None], variance, star, config, nu)[0], nu, color=INK, lw=0.8,
            label="common function")
    ax.set_xlabel(r"$\epsilon$, best model $-$ observed")


def plot_constraints(star, columns, row, config, path=None):
    """The observables with their posterior, and the chi2 of the kept models.

    The upper panels compare the observed value of each observable (black) with what the
    models prefer. The lower panels show chi2 against the parameters in ``config.corner``,
    with the models that carry 95% of the weight in blue: a few isolated ones mean that the
    grid is too coarse for the star.

    See :func:`plot_posterior` for the parameters.
    """
    weights = model_weights(columns)
    parts = {name: model_weights(columns, name) for name in PARTS if name in columns}
    if len(parts) < 2:
        parts = {}
    observed = []
    if config.use_classical:
        errors = star.params_err
        if errors is None:
            errors = np.sqrt(np.diag(np.linalg.inv(star.params_cov_inv)))
        observed = [o for o in zip(config.observables, star.params, errors) if o[0] in columns]
    names = [name for name in config.corner if np.any(np.isfinite(columns[name])) and not name.startswith("chi2")]

    table = {}
    if observed:
        table["Observed"], table["Posterior"] = {}, {}
        for name, value, error in observed:
            label, factor = _label(name, columns[name], config.labels)
            table["Observed"][label] = number(value * factor, error * factor)
            table["Posterior"][label] = interval(*(x * factor for x in median_and_errors(columns[name], weights)))
    counts = [n for n in (len(observed), len(names)) if n]
    results = _results(row, [], columns, table, config.labels)
    with sheet(_name(star, config), "Constraints, and the models that satisfy them", results,
               (2.4,) * len(counts), counts, path) as (figure, axes):
        for ax, (name, value, error) in zip(axes, observed):
            label, factor = _label(name, columns[name], config.labels)
            x, value, error = columns[name] * factor, value * factor, error * factor
            low, high = _range(x, weights, parts.values())
            limits = min(low, value - 3 * error), max(high, value + 3 * error)
            _marginal(ax, x, weights, limits)
            for part, w in parts.items():
                _marginal(ax, x, w, limits, color=PARTS[part][1])
            t = np.linspace(*limits, 200)
            density = np.exp(-(((t - value) / error) ** 2) / 2) / (error * np.sqrt(2 * np.pi))
            ax.plot(t, density * (limits[1] - limits[0]) / CELLS, color=INK, lw=0.8, ls="--")
            ax.set(xlim=limits, ylim=(0, None), yticks=[], xlabel=label)
            ax.locator_params(axis="x", nbins=4)
        if observed:
            axes[0].set_ylabel("Weight")
            last = axes[len(observed) - 1]
            last.plot([], [], color=INK, lw=0.8, ls="--", label="observed")
            last.plot([], [], color=LIGHT, lw=5, solid_capstyle="butt", label="posterior")
            for part in parts:
                last.plot([], [], color=PARTS[part][1], label=PARTS[part][0])

        excess = columns["chi2"] - np.min(columns["chi2"])
        order = np.argsort(-weights, kind="stable")
        needed = np.searchsorted(np.cumsum(weights[order]), 0.95 * weights.sum()) + 1
        for i, (ax, name) in enumerate(zip(axes[len(observed):], names)):
            label, factor = _label(name, columns[name], config.labels)
            x = columns[name] * factor
            ax.plot(x, excess, ".", color=DATA, ms=1.5, rasterized=True, label="kept models" if i == len(names) - 1 else None)
            ax.plot(x[order[:needed]], excess[order[:needed]], ".", color=BLUE, ms=3,
                    label="with 95% of the weight" if i == len(names) - 1 else None)
            shown = excess < 25
            low, high = np.nanmin(x[shown]), np.nanmax(x[shown])
            margin = 0.05 * (high - low) or 1.0
            ax.set(xlim=(low - margin, high + margin), ylim=(-1, 25), xlabel=label)
            ax.locator_params(axis="x", nbins=4)
            if i:
                ax.set_yticklabels([])
            else:
                ax.set_ylabel(r"$\chi^2$ $-$ lowest $\chi^2$")
    return figure


def plot_HR_diagrams(samples, estimates, zvals=None,
                     Teff=("Teff", "log_Teff"), lum=("luminosity", "log_L", "lum"),
                     delta_nu=("delta_nu", "delta_nu_scaling", "delta_nu_freq", "dnu"),
                     nu_max=("nu_max", "numax"), log_g=("log_g", "logg"), labels=None):
    """Scatter plots of luminosity, Dnu, numax and log g against Teff.

    Not used by the pipeline. ``Teff`` to ``log_g`` list the column names accepted
    for each quantity; every one present in ``estimates`` gets a panel.

    Parameters
    ----------
    samples : (Nsample, Nparam) array
    estimates : sequence of str, the parameter names
    zvals : (Nsample,) array, optional
        Shade of each sample, e.g. its log-likelihood. The highest are darkest.
    labels : dict, optional
        Labels to use instead of the default ones, like the option ``labels``.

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
    with rc_context(STYLE):
        figure = Figure(figsize=(2.6 * n_col + 1.2, 2.6 * n_row + 0.6), dpi=DPI)
        FigureCanvasAgg(figure)
        axes = figure.subplots(n_row, n_col, squeeze=False).ravel()
        labels = read_labels(labels or {})
        x_label, factor = _label(x_name, samples[:, names.index(x_name)], labels)
        x = samples[:, names.index(x_name)] * factor
        order = np.arange(len(x)) if zvals is None else np.argsort(zvals)
        color = dict(color=BLUE) if zvals is None else dict(c=np.asarray(zvals)[order], cmap="Blues")
        for ax, name in zip(axes, y_names):
            label, factor = _label(name, samples[:, names.index(name)], labels)
            y = samples[:, names.index(name)] * factor
            points = ax.scatter(x[order], y[order], marker=".", s=2, **color)
            limits = quantile(y, (0.002, 0.998))
            ax.set(xlabel=x_label, ylabel=label, xlim=quantile(x, (0.998, 0.002)),
                   ylim=limits if name in lum else limits[::-1])
        for ax in axes[len(y_names):]:
            ax.set_visible(False)
        figure.subplots_adjust(right=0.85, wspace=0.35, hspace=0.35)
        if zvals is not None:
            figure.colorbar(points, cax=figure.add_axes([0.88, 0.15, 0.02, 0.7]), label="ln(likelihood)")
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
