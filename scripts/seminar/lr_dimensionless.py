"""ITI seminar (2026-12-14): dimensionless front and injection pressure, several ramps.

Slide version of scripts/jgr/fig5_dimensionless.py, two rows (front on top,
injection pressure below), same half-space runs and analytical asymptotes, no fitting.
Units of ``physics.ramp_rate_fixed_aperture_cubic``: w_* = w_0,
t_* = (a w_0^5 / m_q^2)^(1/3), x_* = sqrt(D_0 t_*); pressure scaled by k_n w_0.

    front:  rigid 1.34 t^(1/2), soft 0.59 t^(7/5), composite = their sum
    p_inj:  rigid 0.75 t^(3/2), soft 1.14 t^(3/5), composite = harmonic sum

Written once per slide build: lr-dimensionless-<b>.pdf with
  b = 0  numerical markers
  b = 1  + asymptotes (dotted, labelled by exponent) and the crossover band
  b = 2  + composite (sum / harmonic sum, blue)

Usage: python scripts/seminar/lr_dimensionless.py [out_dir]
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import LogLocator
import numpy as np

from fracinj import analysis, io, paths, physics
from fracinj.solvers import closed_form

TOL_BLUE = "#4477AA"
TOL_GRAY = "#DDDDDD"
OUT = (Path(sys.argv[1]) if len(sys.argv) > 1
       else paths.ROOT / "tex" / "2026-12-14_iti_seminar" / "figures")

# runs as in the paper: low rates (L = 100 m) cover the rigid regime and the
# crossover, high rates (L = 3 km) reach deep into the soft regime
M_Q = (1e-14, 1e-12, 1e-10, 1e-8, 1e-6)  # m^2/s^2
RUN_PATHS = [paths.results_dir("halfspace", "ramp", *(["soft_long"] if m > 1e-9 else []))
             / f"m_q-{m:.0e}.hdf5" for m in M_Q]

ETA_F = closed_form.rigid_stress_front("neumann", i=1)  # 1.34
ZETA_F = closed_form.front_approximation(3, "neumann", i=1).zeta_front  # 0.59
THETA_R, THETA_S = analysis.THETA0_RIGID_RAMP, analysis.THETA0_SOFT_RAMP  # 0.75, 1.14

plt.style.use("default")  # undo the global style set in fracinj/__init__.py
plt.rcParams.update({"font.size": 12, "axes.spines.top": False,
                     "axes.spines.right": False, "savefig.dpi": 300})

# pool every run onto dimensionless axes; drop points where the front sits
# within two cells of the source (not resolved), for the pressure too
fronts, pressures = [], []
for path in RUN_PATHS:
    run = io.read_halfspace(path)
    sc = physics.ramp_rate_fixed_aperture_cubic(run.params)
    res = analysis.analyze_front(run, stress_front=True)
    resolved = (res.t > 0) & (res.y > 2 * abs(run.x_sc[1] - run.x_sc[0]))
    fronts.append((res.t[resolved] / sc.t_c, res.y[resolved] / sc.x_c))
    fit = analysis.analyze_p_inj(run)
    keep = fit.t >= res.t[resolved].min()
    pressures.append((fit.t[keep] / sc.t_c, fit.y[keep] / (run.params.k_n * sc.w_c)))

fig, (ax, ax_p) = plt.subplots(2, 1, figsize=(3.6, 3.7), sharex=True,
                               layout="constrained")
# one marker for every run, light -> dark with increasing m_q (stated on the slide)
grays = plt.get_cmap("Greys")(np.linspace(0.45, 1.0, len(M_Q)))
for (tf, lf), (tp, pp), c in zip(fronts, pressures, grays):
    style = dict(marker="o", ms=3.5, mfc=c, mec="none", ls="none", markevery=0.1,
                 zorder=3)
    ax.plot(tf, lf, **style)
    ax_p.plot(tp, pp, **style)

t_min = min(t.min() for t, _ in fronts)
t_max = max(t.max() for t, _ in fronts)
asym = dict(color="0.4", ls=(0, (1, 2)), lw=1.0)
steps = {1: [], 2: []}  # artists added at each build


def add(build, *artists):
    steps[build].extend(artists)


def asymptote(a, t, y, label, end, side):
    """Dotted asymptote over t, labelled at one end ("left" / "right") on the side
    ("above" / "below") away from the other asymptote, so each label is unambiguous."""
    (line,) = a.plot(t, y, **asym)
    i = -1 if end == "right" else 0
    dy, va = (4, "bottom") if side == "above" else (-4, "top")
    text = a.annotate(label, (t[i], y[i]), xytext=(0, dy), textcoords="offset points",
                      ha="center", va=va, fontsize=11, color="0.3")
    return line, text


# each asymptote drawn only over its own regime and a decade past the crossover;
# the other asymptote lies above the rigid end of the front and below its soft start,
# the other way round for the pressure
t_r = np.geomspace(t_min, 30, 100)
t_s = np.geomspace(0.3, t_max, 100)
t_sp = np.geomspace(0.03, t_max, 100)
t_all = np.geomspace(t_min, t_max, 200)

add(1, *asymptote(ax, t_r, ETA_F * t_r**0.5, r"$\hat\ell \propto \hat t^{1/2}$",
                  "right", "below"),
    *asymptote(ax, t_s, ZETA_F * t_s**1.4, r"$\hat\ell \propto \hat t^{7/5}$",
               "left", "below"))
add(2, *ax.plot(t_all, ETA_F * t_all**0.5 + ZETA_F * t_all**1.4,
                color=TOL_BLUE, lw=1.2))

add(1, *asymptote(ax_p, t_r, THETA_R * t_r**1.5, r"$\hat p_1 \propto \hat t^{3/2}$",
                  "right", "above"),
    *asymptote(ax_p, t_sp, THETA_S * t_sp**0.6, r"$\hat p_1 \propto \hat t^{3/5}$",
               "left", "above"))
add(2, *ax_p.plot(t_all, 1 / (1 / (THETA_R * t_all**1.5) + 1 / (THETA_S * t_all**0.6)),
                  color=TOL_BLUE, lw=1.2))

# crossover 1 < t_hat < 10: one faint band; rigid / soft named on either side
for a in (ax, ax_p):
    add(1, a.axvspan(1, 10, color=TOL_GRAY, alpha=0.5, lw=0, zorder=-3))
for x, name, ha in ((0.7, "rigid", "right"), (14, "soft", "left")):
    add(1, ax.text(x, 0.97, name, transform=ax.get_xaxis_transform(),
                   ha=ha, va="top", fontsize=11, color="0.3"))

lf_all = np.concatenate([l for _, l in fronts])
pp_all = np.concatenate([p for _, p in pressures])
ax.set(xscale="log", yscale="log", ylabel=r"$\hat\ell$",
       ylim=(lf_all.min() / 12, lf_all.max() * 3))  # room below for a label
ax_p.set(xscale="log", yscale="log", xlabel=r"$\hat t$",
         ylabel=r"$\hat p_1$", ylim=(pp_all.min() / 3, pp_all.max() * 12))  # room above
ax.set_xlim(t_min / 2, t_max * 2)
for a in (ax, ax_p):  # a tick every other decade is enough
    a.xaxis.set_major_locator(LogLocator(numticks=4))
    a.yaxis.set_major_locator(LogLocator(numticks=4))
    a.minorticks_off()
    a.yaxis.label.set(rotation=0, ha="right", va="center")

# freeze the layout with everything in place, so the builds overlay exactly
fig.canvas.draw()
fig.set_layout_engine("none")
for build in (0, 1, 2):
    for b, artists in steps.items():
        for artist in artists:
            artist.set_visible(build >= b)
    fig.savefig(OUT / f"lr-dimensionless-{build}.pdf")
