"""ITI seminar (2026-12-14): constant-pressure aperture profiles in similarity variables.

The 3DEC runs (rigid k_n = 2000 GPa/m, soft k_n = 30 GPa/m) collapse onto the
similarity solution of  dw/dt = d/dx[(k_n w^3 / 12 mu) dw/dx],  w(0, t) = w_inj:

    zeta = x / sqrt(D t),   theta = (w - w_0) / (w_inj - w_0),
    D = k_n w_inj^3 / (12 mu),   w_inj = w_0 + Delta P / k_n.

The ODE solution depends only on w_0 / w_inj (fracinj.solvers.similarity,
n = 3, Dirichlet, theta_inf = w_0 / w_inj).

Left: collapse of all profiles. Right: the same profiles in dimensional space,
one small panel per run, with an arrow from each collapsed curve. Times are
taken before each front reaches the far boundary (x = 100 m).

Usage: python scripts/seminar/cp_similarity.py [out_dir]  (default: deck figures/)
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import ConnectionPatch

from fracinj import io, paths
from fracinj.solvers import similarity

RUNS = {"rigid": (0.1, 2.0), "soft": (0.5, 20.0)}  # time window (s)
N_TIMES = 6
TOL_BLUE = "#4477AA"
SHADES = [str(g) for g in np.linspace(0.8, 0.25, N_TIMES)]  # early -> late
RESULTS = paths.results_dir("3dec", "constant-pressure")
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else (
    paths.ROOT / "tex" / "2026-12-14_iti_seminar" / "figures")

plt.style.use("default")  # undo the global style set in fracinj/__init__.py
plt.rcParams.update(
    {
        "font.size": 9,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "savefig.dpi": 300,
    }
)

fig = plt.figure(figsize=(4.3, 2.3), layout="constrained")
left, right = fig.subfigures(1, 2, width_ratios=(1.7, 1))
ax = left.subplots()
small = dict(zip(RUNS, right.subplots(2, 1)))

ARROW_ZETA = {"rigid": 1.9, "soft": 1.15}  # where each arrow leaves its curve
for name, window in RUNS.items():
    run = io.read_pickle(RESULTS / f"{name}.pkl")
    p = run.params
    x, w = io.sort_fields(run.x_sc, run.w)
    w_inj = p.w_i + p.DP / p.k_n
    D = p.k_n * w_inj**3 / (12 * p.mu)

    for t, c in zip(np.geomspace(*window, N_TIMES), SHADES):
        it = np.argmin(np.abs(run.t - t))
        zeta = x / np.sqrt(D * run.t[it])
        theta = (w[it] - p.w_i) / (w_inj - p.w_i)
        ax.plot(zeta[::6], theta[::6], "o", ms=2, color=c, mew=0)
        small[name].plot(x[::6], w[it, ::6] * 1e3, "o", ms=2, color=c, mew=0)

    f_inf = p.w_i / w_inj
    sol = similarity.solve(3, "dirichlet", theta_inf=f_inf, zeta_max=4)
    theta_ode = (sol.theta - f_inf) / (1 - f_inf)
    ax.plot(sol.zeta, theta_ode, color=TOL_BLUE, lw=1.5)

    # small dimensional panel + arrow from the collapsed curve
    s = small[name]
    s.set_title(name, fontsize=8, pad=2)
    s.set(xlim=(0, 100), xticks=(0, 50, 100))
    s.tick_params(labelsize=7)
    z0 = ARROW_ZETA[name]
    xy = (z0, float(np.interp(z0, sol.zeta, theta_ode)))
    fig.add_artist(ConnectionPatch(
        xyA=xy, coordsA=ax.transData, xyB=(0, 0.5), coordsB=s.transAxes,
        arrowstyle="->", color="0.3", lw=0.8, shrinkA=2, shrinkB=4))

small["soft"].set_xlabel("x (m)", fontsize=8, labelpad=1)
small["rigid"].set_xticklabels([])
for s in small.values():  # w(x) shape only: values are on the previous slide
    s.set_yticks([])

ax.text(1.6, 0.33, "rigid", ha="left")
ax.text(0.3, 0.2, "soft", ha="left")
ax.plot([], [], "o", ms=3, color="0.65", label="3DEC")
ax.plot([], [], color=TOL_BLUE, lw=1.5, label="ODE")
ax.legend(frameon=False, loc="upper right")
ax.set(xlabel=r"$\zeta = x / \sqrt{D_1 t}$",
       ylabel=r"$\theta = (w - w_0) / (w_1 - w_0)$",
       xlim=(0, 3), ylim=(0, 1.05))
fig.savefig(OUT / "cp-similarity.pdf")
