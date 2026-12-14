"""ITI seminar (2026-12-14): aperture profiles under constant injection pressure.

3DEC runs in ``results/3dec/constant-pressure`` (plane strain, Delta P = 9 MPa),
one panel per fracture: rigid (k_n = 2000 GPa/m) and soft (k_n = 30 GPa/m).
Written once per slide build: cp-aperture-<name>-<b>.pdf with
  b = 0  profiles + dashed initial aperture
  b = 1  + red double arrow on the right: maximum opening
  b = 2  + "smooth decay" (rigid) / front tips marked "sharp fronts" (soft)
The axes have a fixed position so the builds overlay exactly.
"""

import matplotlib.pyplot as plt
import numpy as np

from fracinj import io, paths

TIMES = (1.0, 15.0, 40.0)  # s
SHADES = ("0.75", "0.45", "0.0")  # early -> late
TOL_RED = "#EE6677"
RESULTS = paths.results_dir("3dec", "constant-pressure")
OPENING = {}  # max opening per run, mm (rigid is drawn first)
OUT = paths.ROOT / "tex" / "2026-12-14_iti_seminar" / "figures"

plt.style.use("default")  # undo the global style set in fracinj/__init__.py
plt.rcParams.update(
    {
        "font.size": 9,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "savefig.dpi": 300,
    }
)


def panel(name, build):
    run = io.read_pickle(RESULTS / f"{name}.pkl")
    x, w = io.sort_fields(run.x_sc, run.w)
    rows = [w[np.argmin(np.abs(run.t - t))] * 1e3 for t in TIMES]  # mm
    w_i = run.params.w_i * 1e3
    w_max = max(r.max() for r in rows)

    fig = plt.figure(figsize=(2.55, 2.1))
    ax = fig.add_axes((0.27, 0.195, 0.59, 0.68))  # room for the arrow label
    ax.axhline(w_i, color="0.6", lw=0.8, ls="--")
    for t, c, r in zip(TIMES, SHADES, rows):
        ax.plot(x, r, color=c, lw=1.5, label=f"{t:g} s")
    ax.set(xlabel="Distance (m)", ylabel="Aperture (mm)", xlim=(0, 100),
           xticks=(0, 25, 50, 75, 100))
    ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.0),
              ncols=3, handlelength=1.0, columnspacing=0.8)

    if build >= 1:  # maximum opening, just right of the axes
        tr = ax.get_yaxis_transform()  # x in axes fraction, y in data
        ax.annotate("", xy=(1.05, w_max), xytext=(1.05, w_i), xycoords=tr,
                    arrowprops=dict(arrowstyle="<->", color=TOL_RED, lw=1.5,
                                    shrinkA=0, shrinkB=0))
        dw = OPENING[name] = w_max - w_i
        if name == "rigid":
            label = rf"{dw * 1e3:.1f} $\mu$m"
        else:
            label = rf"{dw:.2f} mm ($\approx${dw / OPENING['rigid']:.0f}$\times$)"
        ax.text(1.09, (w_i + w_max) / 2, label, transform=tr, color=TOL_RED,
                rotation=90, va="center", fontsize=10, fontweight="bold")

    if build >= 2 and name == "rigid":
        ax.text(30, w_i + 0.15 * (w_max - w_i), "smooth decay", color=TOL_RED,
                fontsize=10)
    if build >= 2 and name == "soft":
        for r in rows:  # tip: first point back within 3% of the far field
            k = np.argmax(r < r[-1] + 0.03 * (r[0] - r[-1]))
            ax.plot(x[k], r[k], "o", ms=5, mfc=TOL_RED, mec="white", zorder=5)
        ax.text(20, 0.17, "sharp\nfronts", color=TOL_RED, fontsize=10,
                va="center")

    fig.savefig(OUT / f"cp-aperture-{name}-{build}.pdf")
    plt.close(fig)


for name in ("rigid", "soft"):
    for build in range(3):
        panel(name, build)
