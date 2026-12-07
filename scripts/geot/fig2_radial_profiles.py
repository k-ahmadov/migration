"""Fig. 2: radial ramp injection, dimensional profiles at a few injection times.

One radial simulation (point source, injection rate Q = m_q t, k_n = 200 GPa/m,
w_i = 10 um): (a) fluid overpressure, (b) fracture opening w - w_i, (c) induced
normal-stress change on the fracture plane (compression > 0), zoomed on the
small tensile lobe that runs ahead of the pressurised zone; the stress front
(most tensile point) is marked. Field units, linear axes.
"""

import matplotlib.pyplot as plt
import numpy as np

from fracinj import detection, io, paths, plotting

plotting.use_engineering_style()

DAY = 86_400
RUN = paths.results_dir("halfspace", "radial", "ramp") / "m_q-1e-10.hdf5"
N_PROFILES = 5

# %% data

run = io.read_halfspace(RUN)
prm = run.params
x_p, p = io.sort_fields(run.x_sc, run.p)
x_w, w = io.sort_fields(run.x_vert, run.w)
_, sn = io.sort_fields(run.x_sc, run.sn)
ell, n_keep = detection.find_stress_front(x_p, sn, L=prm.L)

# evenly spaced times while the front is still inside the domain
t_days = run.t / DAY
targets = np.linspace(0, 0.95 * t_days[n_keep - 1], N_PROFILES + 1)[1:]
idx = np.searchsorted(t_days, targets)
colors = plt.colormaps["plasma"](np.linspace(0.1, 0.85, len(idx)))

q_rate = prm.m_q * 1e3 * DAY  # l/s per day
print(f"ramp {q_rate:.2f} l/s per day; profiles at {np.round(t_days[idx], 1)} d")

# %% figure

fig = plt.figure(
    figsize=(plotting.DOUBLE_COLUMN, 0.36 * plotting.DOUBLE_COLUMN),
    layout="constrained",
    clear=True,
    num=1,
)
ax_p, ax_w, ax_s = fig.subplots(1, 3, sharex=True)

tension = 0.0
for k, c in zip(idx, colors):
    label = f"{t_days[k]:.0f} d  (Q = {q_rate * t_days[k]:.1f} l/s)"
    ax_p.plot(x_p, p[k] / 1e6, color=c, label=label)
    ax_w.plot(x_w, (w[k] - prm.w_i) * 1e6, color=c)
    ax_s.plot(x_p, sn[k] / 1e3, color=c)
    ax_s.plot(ell[k], sn[k].min() / 1e3, "v", color=c, ms=5, mec="k", mew=0.5)
    tension = min(tension, sn[k].min() / 1e3)

ax_s.axhline(0, color="k", lw=0.6)
ax_s.text(0.2, 0.92, "\u2191 compression (off scale)", transform=ax_s.transAxes, va="top")
ax_s.plot([], [], "v", color="0.6", ms=5, mec="k", mew=0.5, label="Stress front\n(tensile peak)")
ax_s.legend(loc="center right", bbox_to_anchor=(1, 0.62))

ax_p.set(ylabel="Overpressure (MPa)", ylim=(0, None))
ax_w.set(ylabel=r"Opening $w - w_i$ ($\mu$m)", ylim=(0, None))
ax_s.set(ylabel=r"Normal-stress change $\Delta\sigma_n$ (kPa)", ylim=(1.6 * tension, -2 * tension))
for ax in (ax_p, ax_w, ax_s):
    ax.set(xlabel="Distance from well (m)", xlim=(0, prm.L))
ax_p.legend(title="Injection time", loc="upper right")
plotting.annotate_panel_labels([ax_p, ax_w, ax_s], xy=(0.02, 0.02), fontweight="bold")

fig.canvas.draw_idle()
plt.pause(0.01)

# %%

plotting.save_figure(fig, "fig2-radial-profiles", ext="pdf", subdir="geot")
