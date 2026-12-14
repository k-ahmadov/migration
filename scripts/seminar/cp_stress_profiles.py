"""ITI seminar (2026-12-14): pressure and induced normal stress, constant pressure.

3DEC runs in ``results/3dec/constant-pressure`` (plane strain, Delta P = 9 MPa):
rigid (k_n = 2000 GPa/m) left, soft (k_n = 30 GPa/m) right, at the same two
times. Pressure on the left axis (blue), induced normal-stress change on the
twin right axis (red, tensile stress -Delta sigma_n, tension > 0;
compression near the well is clipped). Both axes are shared by
the two panels, and their zeros are aligned.

Usage: python scripts/seminar/cp_stress_profiles.py [out_dir]  (default: deck figures/)
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from fracinj import io, paths

TIMES = (2.0, 10.0)  # s; rigid pressure reaches x = 100 m at ~4 s
ALPHAS = (0.4, 1.0)  # early -> late
TOL_BLUE = "#4477AA"
TOL_RED = "#EE6677"
RESULTS = paths.results_dir("3dec", "constant-pressure")
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else (
    paths.ROOT / "tex" / "2026-12-14_iti_seminar" / "figures")
P_LIM = (-3.2, 9.6)  # MPa; stress limits are P_LIM / GAIN, so the zeros align
GAIN = 32.0  # MPa of pressure per MPa of stress; compression near the well is clipped

plt.style.use("default")  # undo the global style set in fracinj/__init__.py
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "savefig.dpi": 300})

fig, axes = plt.subplots(1, 2, figsize=(4.4, 2.1), sharey=True, layout="constrained")
for ax, name in zip(axes, ("rigid", "soft")):
    run = io.read_pickle(RESULTS / f"{name}.pkl")
    x, p = io.sort_fields(run.x_sc, run.p)
    _, sn = io.sort_fields(run.x_sc, run.sn)
    tw = ax.twinx()
    for t, a in zip(TIMES, ALPHAS):
        i = np.argmin(np.abs(run.t - t))
        ax.plot(x, p[i] / 1e6, color=TOL_BLUE, alpha=a, lw=1.5)
        tw.plot(x, -sn[i] / 1e6, color=TOL_RED, alpha=a, lw=1.5)
    ax.axhline(0, color="0.6", lw=0.6)
    ax.set(xlim=(0, 100), xticks=(0, 50, 100), xlabel="Distance (m)", ylim=P_LIM,
           yticks=(0, 3, 6, 9))
    ax.set_title(name.capitalize(), fontsize=9, pad=2)
    tw.set_ylim(P_LIM[0] / GAIN, P_LIM[1] / GAIN)
    tw.tick_params(axis="y", colors=TOL_RED, labelright=name == "soft")
    tw.spines["right"].set_color(TOL_RED)
    ax.tick_params(axis="y", colors=TOL_BLUE)
    ax.spines["left"].set_color(TOL_BLUE)
    if name == "soft":
        tw.set_ylabel(r"Tensile stress $-\Delta\sigma_n$ (MPa)", color=TOL_RED)

axes[0].set_ylabel("Pressure (MPa)", color=TOL_BLUE)
for t, a in zip(TIMES, ALPHAS):  # time legend, in gray
    axes[1].plot([], [], color="k", alpha=a, lw=1.5, label=f"{t:g} s")
axes[1].legend(frameon=False, loc="upper right", handlelength=1.2)
fig.savefig(OUT / "cp-stress-profiles.pdf")
