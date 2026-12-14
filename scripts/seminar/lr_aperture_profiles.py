"""ITI seminar (2026-12-14): aperture profiles under a linearly increasing rate.

Pure-Python half-space run ``results/halfspace/ramp/long/m_q-1e-13.hdf5``
(q = m_q t). Slide version of scripts/jgr/fig2_aperture.py: profiles on the left,
early-time collapse onto the rigid (linear diffusion) solution and late-time
collapse onto the soft (n = 3) similarity solution on the right.
Written once per slide build: lr-aperture-profiles-<b>.pdf, b = 0, 1, 2.

Usage: python scripts/seminar/lr_aperture_profiles.py [out_dir]
"""

import sys
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import BoundaryNorm, ListedColormap

from fracinj import analysis, io, paths, physics
from fracinj.solvers import similarity
from fracinj.solvers.closed_form import solve_linear_diffusion_ramp_flux

DAYS = 86_400
OUT = (Path(sys.argv[1]) if len(sys.argv) > 1
       else paths.ROOT / "tex" / "2026-12-14_iti_seminar" / "figures")

plt.style.use("default")  # undo the global style set in fracinj/__init__.py
plt.rcParams.update(
    {
        "font.size": 9,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "savefig.dpi": 300,
    }
)

run = io.read_halfspace(paths.results_dir("halfspace", "ramp", "long") / "m_q-1e-13.hdf5")
p = run.params
RIGID = analysis.Regime(name="rigid", rate="ramp", n=0, i=1,
                        coefficient=physics.diffusivity, theta0=None)  # pyright: ignore
SOFT = analysis.Regime(name="soft", rate="ramp", n=3, i=1,
                       coefficient=physics.mobility, theta0=None)  # pyright: ignore


def collapse(w, t, regime):
    theta = (w - p.w_i) / (regime.aperture_amplitude(p) * t**regime.aperture_exponent)
    zeta = run.x_vert / (regime.distance_amplitude(p) * t**regime.distance_exponent)
    return zeta, theta


# profiles log-spaced in time over the last 70% of the samples (as in the paper)
n_t = len(run.t)
t_targets = np.geomspace(run.t[int(0.3 * n_t)], run.t[-1], 10)
idx = np.unique(np.searchsorted(run.t, t_targets).clip(0, n_t - 1))
t_days = run.t[idx] / DAYS
mid = np.sqrt(t_days[1:] * t_days[:-1])
edges = np.r_[t_days[0] ** 2 / mid[0], mid, t_days[-1] ** 2 / mid[-1]]
palette = ListedColormap(mpl.colormaps["viridis_r"](np.linspace(0, 1, len(idx))))
colors = palette(np.arange(len(idx)))

fig = plt.figure(figsize=(4.8, 2.5), layout="constrained")
axes = fig.subplot_mosaic([["main", "early"], ["main", "late"]], width_ratios=[1.6, 1])
ax, ax_early, ax_late = axes["main"], axes["early"], axes["late"]
ax_zoom = ax.inset_axes((0.24, 0.2, 0.45, 0.28))  # early profiles near the well

for k, c in zip(idx, colors):
    t = float(run.t[k])
    for a in (ax, ax_zoom):
        a.plot(run.x_vert / 1e3, run.w[k] * 1e6, color=c, lw=1.2)
    zeta, theta = collapse(run.w[k], t, RIGID)
    ax_early.plot(zeta / 2, theta, color=c, lw=0.8)  # rigid scale sqrt(D0 t) -> eta
    zeta, theta = collapse(run.w[k], t, SOFT)
    ax_late.plot(zeta, theta, color=c, lw=0.8)

ax.axhline(p.w_i * 1e6, color="0.6", lw=0.8, ls="--")
ax.set(xlabel="Distance (km)", ylabel=r"Aperture ($\mu$m)", xlim=(0, 5))
ax_zoom.set(xlim=(-0.003, 0.1), ylim=(9.95, 12.1), xticks=[], yticks=[])
ax_zoom.spines[:].set(visible=True, color="k", lw=0.5)
ax.indicate_inset_zoom(ax_zoom, edgecolor="k", lw=0.5, alpha=1)

eta = np.linspace(0, 2, 200)
ax_early.plot(eta, solve_linear_diffusion_ramp_flux(eta), "k", lw=1.5)
zeta_s, theta_s = similarity.solve(n=3, bc="neumann", i=1)
ax_late.plot(zeta_s, theta_s, "k", lw=1.5)
for a, title, xlabel, ylabel in [
    (ax_early, "Early: rigid", r"$\eta \propto x/t^{1/2}$",
     r"$\phi \propto \Delta w/t^{3/2}$"),
    (ax_late, "Late: soft", r"$\zeta \propto x/t^{7/5}$",
     r"$\theta \propto \Delta w/t^{3/5}$"),
]:
    a.set(xlim=(0, 1.5), ylim=(0, 1.2), xticks=[0, 1], yticks=[0, 1],
          xlabel=xlabel, ylabel=ylabel)
    a.set_title(title, fontsize=9)
    a.legend(a.lines[-1:], ["Similarity\nsolution"], loc="upper right",
             frameon=False, fontsize=7, handlelength=1.2, borderaxespad=0.1)

sm = mpl.cm.ScalarMappable(norm=BoundaryNorm(edges, palette.N), cmap=palette)  # pyright: ignore
cbar = fig.colorbar(sm, ax=list(axes.values()), label="Time (days)",
                    ticks=t_days[::3], format="%.2g", aspect=30)
cbar.ax.minorticks_off()

# freeze the layout with every panel in place, so the builds overlay exactly:
# 0 profiles, 1 + early collapse, 2 + late collapse
fig.canvas.draw()
fig.set_layout_engine("none")
for build, shown in enumerate([(), (ax_early,), (ax_early, ax_late)]):
    for a in (ax_early, ax_late):
        a.set_visible(a in shown)
    fig.savefig(OUT / f"lr-aperture-profiles-{build}.pdf")
