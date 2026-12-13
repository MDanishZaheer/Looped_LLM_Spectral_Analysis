"""Shared typography, colors and visual guides for project figures."""

import os
from contextlib import contextmanager
from functools import lru_cache
from pathlib import Path

import numpy as np
from cycler import cycler
from matplotlib import font_manager, rc_context
from matplotlib.text import Text


FONT_FAMILY = "Times New Roman"
FONT_SIZE = 10
FONT_DIRECTORY_ENV = "ATML_FIGURE_FONT_DIR"
FONT_FILES = ("times.ttf", "timesbd.ttf", "timesi.ttf", "timesbi.ttf")

BASE_COLOR = "#1764a0"
THINKING_COLOR = "#bc4b16"
DEPTH_COLORS = (BASE_COLOR, THINKING_COLOR, "#008269", "#6948a0", "#9a6800", "#a53363", "#527987", "#424b60")
FIGURE_STYLE = {
    "font.family": [FONT_FAMILY],
    "font.serif": [FONT_FAMILY],
    "font.size": FONT_SIZE,
    "axes.titlesize": FONT_SIZE,
    "axes.labelsize": FONT_SIZE,
    "figure.titlesize": FONT_SIZE,
    "figure.labelsize": FONT_SIZE,
    "xtick.labelsize": FONT_SIZE,
    "ytick.labelsize": FONT_SIZE,
    "legend.fontsize": FONT_SIZE,
    "legend.title_fontsize": FONT_SIZE,
    "legend.frameon": False,
    "figure.facecolor": "#ffffff",
    "figure.titleweight": "bold",
    "axes.titleweight": "bold",
    "axes.facecolor": "#fbfcfe",
    "axes.edgecolor": "#9ba8b9",
    "axes.labelcolor": "#213044",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.prop_cycle": cycler(color=DEPTH_COLORS),
    "axes.grid": True,
    "axes.grid.axis": "y",
    "axes.axisbelow": True,
    "grid.color": "#c5cfdd",
    "grid.linestyle": "--",
    "grid.linewidth": .55,
    "grid.alpha": .78,
    "lines.linewidth": 1.45,
    "lines.markersize": 4,
    "xtick.color": "#334155",
    "ytick.color": "#334155",
    "text.color": "#213044",
    "text.usetex": False,
    "mathtext.fontset": "custom",
    "mathtext.rm": FONT_FAMILY,
    "mathtext.it": f"{FONT_FAMILY}:style=italic",
    "mathtext.bf": f"{FONT_FAMILY}:weight=bold",
    "mathtext.bfit": f"{FONT_FAMILY}:style=italic:weight=bold",
    "mathtext.sf": FONT_FAMILY,
    "mathtext.tt": FONT_FAMILY,
    "mathtext.cal": f"{FONT_FAMILY}:style=italic",
    "mathtext.fallback": None,
}


@lru_cache(maxsize=1)
def require_figure_font():
    directory = os.environ.get(FONT_DIRECTORY_ENV)
    if directory:
        for name in FONT_FILES:
            path = Path(directory) / name
            if path.is_file():
                font_manager.fontManager.addfont(path)
    try:
        return font_manager.findfont(
            font_manager.FontProperties(family=[FONT_FAMILY]), fallback_to_default=False,
        )
    except ValueError as error:
        raise RuntimeError(f"{FONT_FAMILY} is required to render project figures.") from error


@contextmanager
def figure_style():
    require_figure_font()
    with rc_context(FIGURE_STYLE):
        yield


def depth_color(depth):
    return DEPTH_COLORS[(depth - 1) % len(DEPTH_COLORS)]


def layer_ticks(layers):
    return sorted({layers[0], layers[-1], *(layer for layer in layers if layer % 4 == 0)})


def annotate_heatmap(ax, image):
    """Draw cell boundaries and label every finite value in the image."""
    ax.grid(False)
    values = np.ma.asarray(image.get_array(), dtype=float).filled(np.nan)
    rows, columns = values.shape
    left, right, bottom, top = image.get_extent()
    width, height = (right - left) / columns, (top - bottom) / rows
    for index in range(1, rows):
        ax.axhline(bottom + height * index, color="white", linewidth=.5, alpha=.27)
    for index in range(1, columns):
        ax.axvline(left + width * index, color="white", linewidth=.5, alpha=.27)

    rgb = image.to_rgba(values)[..., :3]
    linear = np.where(rgb <= .04045, rgb / 12.92, ((rgb + .055) / 1.055) ** 2.4)
    luminance = linear @ np.array([.2126, .7152, .0722])
    for row, column in zip(*np.nonzero(np.isfinite(values)), strict=True):
        value = values[row, column]
        label = f"{value:.2e}".replace("e-0", "e-") if 0 < abs(value) < .01 else f"{value:.3g}"
        color = "#111827" if luminance[row, column] > .18 else "white"
        ax.text(left + (column + .5) * width, bottom + (row + .5) * height,
                label.replace("-", "−"), ha="center", va="center", color=color, clip_on=True)


def save_figure(figure, destination, **options):
    """Enforce the font on every text artist, including annotations and colorbars."""
    with figure_style():
        for artist in figure.findobj(Text):
            artist.set_fontfamily(FONT_FAMILY)
            artist.set_fontsize(FONT_SIZE)
        figure.savefig(destination, **options)
