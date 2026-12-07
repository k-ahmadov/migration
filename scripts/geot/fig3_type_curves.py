"""Fig. 3: type curves of the radial ramp model, stress-front radius and well pressure.

The radial ramp sweep (``results/halfspace/radial/ramp_sweep``, k_n = 200 GPa/m,
w_i = 10 um, ramp m_q from 1e-14 to 1e-9 m^3/s^2) in field units: simulation
(thick, coloured) against the closed-form composite with the same parameters
(thin black, no fitting):

    front:     ell = ETA sqrt(D t) + ZETA k^(1/8) m_pq^(3/8) t^(7/8)
    pressure:  1/p = 1/p_rigid + 1/p_soft (log-corrected asymptotes at the well)

with k = k_n / (12 mu), D = k w_i^3, m_pq = m_q / (2 pi). ETA is the simulator's
rigid prefactor, 0.84 x the closed form, as in ``fig4_soultz.py``. The pressure
is read at the source cell, an effective well radius r_w = e^-2 dr
(``explore/radial/pressure_inj.py``). Circles: t = t_*, where the response turns
from rigid (linear diffusion) to soft (aperture-controlled).
"""

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

from fracinj import detection, io, paths, physics, plotting
from fracinj.solvers import closed_form, similarity

plotting.use_engineering_style()

DAY = 86_400
MQ_VALUES = np.geomspace(1e-14, 1e-9, 6)
RESULT_DIR = paths.results_dir("halfspace", "radial", "ramp_sweep")
ETA = 0.84 * closed_form.rigid_stress_front("neumann", i=1, geometry="radial")
ZETA = closed_form.front_approximation(3, "neumann", i=1, geometry="radial").zeta_front
soft = similarity.solve(n=3, bc="neumann", i=1, geometry="radial")
C_SOFT = float(soft(soft.zeta[0])[0]) ** 4 + 4 * np.log(soft.zeta[0])

# %% data and closed-form composite, per run

curves = []
for m_q in MQ_VALUES:
    run = io.read_halfspace(RESULT_DIR / f"m_q-{m_q:.0e}.hdf5")
    prm = run.params
    x, sn = io.sort_fields(run.x_sc, run.sn)
    _, p = io.sort_fields(run.x_sc, run.p)
    ell, n_keep = detection.find_stress_front(x, sn, L=prm.L)
    ok = (run.t[:n_keep] > 0) & (ell > 2 * (x[1] - x[0]))  # front resolved

    k, D = physics.mobility(prm), physics.diffusivity(prm)
    m_pq = prm.m_q / (2 * np.pi)
    t_star = k * prm.w_i**4 / m_pq
    rho = np.exp(-2) * (x[1] - x[0]) / np.sqrt(D * t_star)

    t = run.t[run.t > 0]
    s = t / t_star
    p_r = s / 2 * (np.log(4 * s / rho**2) - np.euler_gamma - 1)
    bracket = 3.5 * np.log(s) - 4 * np.log(rho) + C_SOFT
    p_s = np.where(bracket > 0, s**0.25 * np.abs(bracket) ** 0.25, np.inf)
    curves.append(
        {
            "rate": prm.m_q * 1e3 * DAY,  # l/s per day
            "t_star": t_star / DAY,
            "t_f": run.t[:n_keep][ok] / DAY,
            "ell": ell[ok],
            "t_p": t / DAY,
            "p": p[run.t > 0, 0] / 1e6,
            "ell_model": ETA * np.sqrt(D * t) + ZETA * k**0.125 * m_pq**0.375 * t**0.875,
            "p_model": prm.k_n * prm.w_i / (1 / p_r + 1 / p_s) / 1e6,
        }
    )

# %% figure

fig = plt.figure(
    figsize=(plotting.DOUBLE_COLUMN, 0.42 * plotting.DOUBLE_COLUMN),
    layout="constrained",
    clear=True,
    num=1,
)
ax_f, ax_p = fig.subplots(1, 2, sharex=True)
colors = plt.colormaps["viridis"](np.linspace(0, 0.9, len(curves)))

for c, color in zip(curves, colors):
    label = rf"${plotting.sci_latex(c['rate'])}$"
    ax_f.plot(c["t_f"], c["ell"], color=color, lw=2.5, alpha=0.8, label=label)
    in_f = c["t_p"] <= c["t_f"].max()
    ax_f.plot(c["t_p"][in_f], c["ell_model"][in_f], "k-", lw=0.7)
    ax_p.plot(c["t_p"], c["p"], color=color, lw=2.5, alpha=0.8)
    ax_p.plot(c["t_p"], c["p_model"], "k-", lw=0.7)
    for ax, t, y in ((ax_f, c["t_f"], c["ell"]), (ax_p, c["t_p"], c["p"])):
        if t[0] < c["t_star"] < t[-1]:
            ax.plot(c["t_star"], np.interp(c["t_star"], t, y), "o", mfc="w", mec="k", ms=4)

ax_f.set(
    xscale="log",
    yscale="log",
    xlabel="Injection time (days)",
    ylabel="Stress-front radius (m)",
)
ax_p.set(
    xscale="log",
    yscale="log",
    xlabel="Injection time (days)",
    ylabel="Well overpressure (MPa)",
)
handles, labels = ax_f.get_legend_handles_labels()
handles += [
    Line2D([], [], color="k", lw=0.7),
    Line2D([], [], ls="none", marker="o", mfc="w", mec="k", ms=4),
]
labels += ["Closed form", r"$t = t_*$"]
fig.legend(
    handles,
    labels,
    title="Ramp (l/s per day)",
    loc="outside right center",
)
plotting.annotate_panel_labels([ax_f, ax_p], xy=(0.02, 0.93), fontweight="bold")

fig.canvas.draw_idle()
plt.pause(0.01)

# %%

plotting.save_figure(fig, "fig3-type-curves", ext="pdf", subdir="geot")
