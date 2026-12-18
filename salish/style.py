"""One plotting style for every figure on the site (plain matplotlib, runs on GitHub Actions)."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RED = "#b2182b"      # 2026 / event year
BLUE = "#2166ac"     # seaward outflow, surface
GREEN = "#1b7837"    # 116 m / AS04
PURPLE = "#762a83"   # 190 m / JF2C, tides
ORANGE = "#b35806"   # wind
GREY = "#6b6b6b"
BAND = "#d9d9d9"     # climatology 10-90 % band
CLIM = "#4d4d4d"     # climatology mean


def apply():
    plt.rcParams.update({
        "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8, "xtick.labelsize": 7,
        "ytick.labelsize": 7, "legend.fontsize": 7, "axes.spines.top": False,
        "axes.spines.right": False, "axes.titlelocation": "left", "legend.frameon": False,
        "savefig.dpi": 200, "savefig.bbox": "tight", "xtick.direction": "out", "ytick.direction": "out",
        "figure.dpi": 100, "axes.linewidth": 0.8,
    })


def letter(ax, s, dx=-0.08, dy=1.04):
    ax.text(dx, dy, s, transform=ax.transAxes, fontweight="bold", fontsize=9.5, va="bottom", ha="right")


def save(fig, path):
    fig.savefig(path)
    plt.close(fig)
