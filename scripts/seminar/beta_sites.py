"""ITI seminar (2026-12-14): reported front exponents beta (ell ~ t^beta) per site.

One row per site, one dot per study (overlapping values darken); the point is
only that beta is not unique. Values from the migration-observations table of
the manuscript.
"""

import matplotlib.pyplot as plt

from fracinj import paths

TOL_RED = "#EE6677"  # Paul Tol bright red, the deck's seismicity colour
OUT = paths.ROOT / "tex" / "2026-12-14_iti_seminar" / "figures"

BETA = {
    "Soultz 1993": [0.5, 0.5, 0.65, 1, 1],
    "Basel 2006": [0.49, 1, 0.7, 1],
    "Cooper Basin": [0.5, 0.28, 0.5],
    "Fenton Hill 1983": [0.5, 0.5, 0.5],
    "Rittershoffen": [1, 0.5],
    "KTB 1997": [0.5],
    "Barnett Shale": [1 / 3],
    "LSBB": [0],
    "St. Gallen": [1],
    "Paralana": [1],
    "Landau": [0],
    "Paradox": [1],
    "Oklahoma": [0],
}

plt.style.use("default")  # undo the global style set in fracinj/__init__.py
plt.rcParams.update(
    {
        "font.size": 9,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "savefig.dpi": 300,
    }
)

fig, ax = plt.subplots(figsize=(2.6, 2.6), layout="constrained")
for i, values in enumerate(BETA.values()):
    ax.plot(values, [i] * len(values), "o", ms=5, color=TOL_RED, alpha=0.5, mec="none")
ax.set(
    yticks=range(len(BETA)),
    yticklabels=BETA.keys(),
    ylim=(len(BETA) - 0.5, -0.5),
    xlim=(-0.1, 1.1),
    xticks=[0, 0.5, 1],
    xlabel=r"$\beta$",
)
ax.tick_params(axis="y", length=0)
ax.spines["left"].set_visible(False)
ax.grid(axis="y", color="0.9", lw=0.5)

fig.savefig(OUT / "beta-sites.pdf")
