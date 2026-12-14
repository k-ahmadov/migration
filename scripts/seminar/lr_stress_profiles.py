"""ITI seminar (2026-12-14): tensile stress profiles under a linearly increasing rate.

Slide version of scripts/jgr/fig3_stress.py: waterfall of -sigma_n(x) profiles, each
offset to its time, early (rigid, t < 0.5 t_*) and late (soft, t > 10 t_*), with the
analytical stress front l(t) in blue. Half-space run m_q-1e-13.
Written once per slide build: lr-stress-profiles-<b>.pdf, b = 0 early, 1 + late.

Usage: python scripts/seminar/lr_stress_profiles.py [out_dir]
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import ConnectionPatch

from fracinj import analysis, io, paths, physics

HOURS, DAYS, KM = 3600, 86_400, 1000
TOL_BLUE = "#4477AA"
OUT = (Path(sys.argv[1]) if len(sys.argv) > 1
       else paths.ROOT / "tex" / "2026-12-14_iti_seminar" / "figures")

plt.style.use("default")  # undo the global style set in fracinj/__init__.py
plt.rcParams.update({"font.size": 9, "savefig.dpi": 300})

run = io.read_halfspace(paths.results_dir("halfspace", "ramp", "long") / "m_q-1e-13.hdf5")
T_STAR = physics.ramp_rate_fixed_aperture_cubic(run.params).t_c  # 0.64 days


def tensile_profiles(t_targets):
    """Normal-stress profiles nearest t_targets, compressive part -> NaN."""
    sn = run.sn[np.searchsorted(run.t, t_targets)]
    sn[sn > 0] = np.nan
    return sn


def waterfall(ax, t, sn, span, every, fmt):
    """-sn(x) of each profile drawn rightwards from its time t; returns the scale."""
    x = run.x_sc / KM
    norm = (np.nanmax(sn) - np.nanmin(sn)) / (span * np.diff(t).mean())
    for i, (ti, s) in enumerate(zip(t, sn)):
        trace = ti - s / norm
        ax.fill_betweenx(x, ti, trace, color="0.9", rasterized=True)
        ax.plot(trace, x, "k", lw=0.8)
        ax.plot([ti, ti], [0, x[np.argmax(~np.isnan(s))]], "k", lw=0.3, ls="--")
        if i % every == 0:
            ax.text(ti, -0.02, fmt.format(ti), transform=ax.get_xaxis_transform(),
                    ha="center", va="top")
    ax.set(xticks=[])
    ax.tick_params(right=False, top=False)
    ax.spines[["bottom", "right", "top"]].set_visible(False)
    return norm


def scale_bar(ax, t0, norm, sn_bar):
    """Stress scale bar of sn_bar (Pa) above the axes, starting at time t0."""
    tr = ax.get_xaxis_transform()
    length = sn_bar / norm
    ax.plot([t0, t0 + length], [1.04] * 2, transform=tr, clip_on=False, color="k",
            lw=1, solid_capstyle="butt", marker="|", ms=3, mew=0.8)
    ax.text(t0 + length / 2, 1.07, f"{sn_bar / 1e3:g} kPa", transform=tr,
            ha="center", va="bottom", fontsize=7)
    ax.text(0.99 * t0, 1.04, r"Tensile stress $-\sigma_n$ ", transform=tr, ha="right",
            va="center", fontsize=7)


t_rigid = np.linspace(0, 0.5 * T_STAR, 21)[1:]  # drop t = 0 (no stress yet)
t_soft = np.linspace(10 * T_STAR, run.t[-1], 21)[:-1]  # drop last (finite size)
sn_rigid, sn_soft = tensile_profiles(t_rigid), tensile_profiles(t_soft)
rigid_front = analysis.front_rigid_ramp(run, stress_front=True)
soft_front = analysis.front_soft_ramp(run, stress_front=True)

fig = plt.figure(figsize=(4.8, 2.3), layout="constrained")
ax_r, ax_s = fig.subplots(1, 2)

t = t_rigid / HOURS
norm = waterfall(ax_r, t, sn_rigid, span=1.0, every=4, fmt="{:.1f}")
ax_r.plot(rigid_front.t / HOURS, rigid_front.analytical() / KM, color=TOL_BLUE, lw=1.5)
ax_r.text(0.0, 1.05, r"$\ell \propto \sqrt{t}$", transform=ax_r.transAxes,
          color=TOL_BLUE, fontsize=10, va="center")  # above the profiles
scale_bar(ax_r, t[-1], norm, float(f"{np.nanmax(-sn_rigid):.0e}"))
ax_r.set(ylabel="Distance (km)", ylim=(0, 0.2), xlim=(0, 1.06 * t[-1]))
ax_r.text(0.5, -0.12, "Time (hours)", transform=ax_r.transAxes, ha="center", va="top")
ax_r.set_title("Early: rigid", fontsize=9, loc="left", pad=19)

t = t_soft / DAYS
norm = waterfall(ax_s, t, sn_soft, span=1.5, every=3, fmt="{:.0f}")
ax_s.plot(soft_front.t / DAYS, soft_front.analytical() / KM, color=TOL_BLUE, lw=1.5)
ax_s.text(0.0, 1.05, r"$\ell \propto t^{7/5}$", transform=ax_s.transAxes,
          color=TOL_BLUE, fontsize=10, va="center")  # above the profiles
scale_bar(ax_s, t[-1], norm, float(f"{np.nanmax(-sn_soft):.0e}"))
ax_s.set(ylim=(0, run.params.L / KM), xlim=(t[0] - 1.2, None))
ax_s.text(0.45, -0.12, "Time (days)", transform=ax_s.transAxes, ha="center", va="top")
ax_s.set_title("Late: soft", fontsize=9, loc="left", pad=19)

# zoom lines: the early panel's distance range on the late panel's axis
zoom = [fig.add_artist(ConnectionPatch((0.95, y), (0, y * ax_r.get_ylim()[1]),
                                       ax_r.transAxes, ax_s.get_yaxis_transform(),
                                       color="k", lw=0.3)) for y in (0, 1)]

# freeze the layout with both panels in place, so the builds overlay exactly
fig.canvas.draw()
fig.set_layout_engine("none")
for build in (0, 1):
    for artist in (ax_s, *zoom):
        artist.set_visible(build == 1)
    fig.savefig(OUT / f"lr-stress-profiles-{build}.pdf")
