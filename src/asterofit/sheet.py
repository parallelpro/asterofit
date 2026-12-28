"""The common layout of all figures, taken from soloist (soloist/sheet.py).

The star and the content are on top, the panels on the left, and the column on the right
lists the results. Fonts, colours and markers are the same everywhere. The fonts come with
matplotlib, so no LaTeX is needed. Figures are made without pyplot, so they need no display
and never touch the caller's current figure; in a notebook, returning one displays it.
"""

from contextlib import contextmanager

import numpy as np
from matplotlib import rc_context
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

STYLE = {
    "font.family": "STIXGeneral", "mathtext.fontset": "stix", "font.size": 9, "axes.titlesize": 9,
    "axes.labelsize": 9, "xtick.labelsize": 9, "ytick.labelsize": 9, "legend.fontsize": 9,
    "axes.linewidth": 0.7, "lines.linewidth": 1.0, "xtick.major.size": 3, "ytick.major.size": 3,
    "xtick.minor.size": 2, "ytick.minor.size": 2,
}
BLUE, RED, SALMON, GREEN, LILAC, PURPLE = "#2166AC", "#B2182B", "#EF8A62", "#4D9221", "#C2A5CF", "#762A83"
LIGHT = "#A6C5DE"  # of filled areas that go with BLUE
INK, MUTED, DATA = "#191919", "0.45", "0.8"  # text and best model, labels, other models
DEGREES = {0: ("o", BLUE), 1: ("^", RED), 2: ("s", SALMON), 3: ("v", LILAC)}  # marker and colour of a mode
DPI = 150

# Inches. The panels end at PANELS[1], the column of results spans COLUMN.
WIDTH, PANELS, COLUMN = 10.2, (0.7, 7.1), (7.5, 9.95)
HEAD, FOOT, GAP, BETWEEN = 0.85, 0.5, 0.7, 0.25  # above, below, between rows and between columns of panels
LINE = 0.2  # height of a line of the results


@contextmanager
def sheet(star, title, results, heights, columns, path=None, gap=GAP, between=BETWEEN):
    """Open a page; yield the figure and the axes of its panels, row by row.

    Parameters
    ----------
    star, title : str, the lines at the top
    results : dict
        The column on the right: {heading: {label: text}}. Lines below "Flags" are red.
    heights : sequence of float
        Height of each row of panels in inches. They grow if the column needs more space.
    columns : sequence of int, the number of panels in each row
    path : optional, where to save the page

    A panel with labelled artists gets a legend above it.
    """
    need = LINE * sum(len(lines) + 1.8 for lines in results.values())
    free = sum(heights) + gap * (len(heights) - 1)
    heights = [h + max(0, need - free) * h / sum(heights) for h in heights]
    height = HEAD + sum(heights) + gap * (len(heights) - 1) + FOOT
    with rc_context(STYLE):
        figure = Figure(figsize=(WIDTH, height), dpi=DPI)
        FigureCanvasAgg(figure)
        left = PANELS[0] / WIDTH
        figure.text(left, 1 - 0.3 / height, star, size=14, weight="bold", color=INK, va="baseline")
        figure.text(left, 1 - 0.48 / height, title, color=MUTED, va="baseline")
        _column(figure, results, height)
        axes, top = [], height - HEAD
        for h, n in zip(heights, columns):
            wide = (PANELS[1] - PANELS[0] - between * (n - 1)) / n
            for k in range(n):
                left = PANELS[0] + k * (wide + between)
                axes.append(figure.add_axes((left / WIDTH, (top - h) / height, wide / WIDTH, h / height)))
            top -= h + gap
        yield figure, axes
        for ax in axes:
            handles, labels = ax.get_legend_handles_labels()
            if labels:
                ax.legend(handles, labels, loc="lower right", bbox_to_anchor=(1, 1), ncols=len(labels),
                          frameon=False, borderaxespad=0.2, borderpad=0, handlelength=1.8, handletextpad=0.4,
                          columnspacing=1.2)
        if path is not None:
            figure.savefig(path)


def _column(figure, results, height):
    left, right = (x / WIDTH for x in COLUMN)
    y = height - HEAD
    for head, lines in results.items():
        figure.text(left, y / height, head, weight="bold", color=INK, va="top")
        y -= 0.25 * LINE
        for label, value in lines.items():
            y -= LINE
            flagged = head == "Flags" and label != "none"
            base = (y - 0.12) / height  # a common baseline, whatever the height of the value
            figure.text(left, base, label, color=RED if flagged else MUTED, va="baseline")
            figure.text(right, base, value, color=INK, va="baseline", ha="right")
        y -= 1.55 * LINE


def number(value, error=None):
    """A value as it is printed, with its error to two digits; "–" if it is missing."""
    if value is None or not np.isfinite(value):
        return "–"
    if error is not None and np.isfinite(error) and error > 0:
        digits = max(0, 1 - int(np.floor(np.log10(error))))
        text = f"{value:.{digits}f} ± {error:.{digits}f}"
    elif value == round(value) or abs(value) >= 1000:
        text = f"{value:.0f}"
    else:
        text = f"{value:.4g}"
    return text.replace("-", "−")


def interval(low, median, high):
    """A median with its distances to the ends of the interval, to two digits of the smaller one."""
    if not np.all(np.isfinite([low, median, high])):
        return "–"
    up, down = high - median, median - low
    smallest = min([d for d in (up, down) if d > 0], default=0)
    if smallest == 0:
        return number(median)
    digits = max(0, 1 - int(np.floor(np.log10(smallest))))
    return rf"${median:.{digits}f}^{{+{up:.{digits}f}}}_{{-{down:.{digits}f}}}$"
