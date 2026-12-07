"""Soultz 1993: what happens after shut-in, data vs the radial model.

The Soultz model of ``scripts/geot/fig4_soultz.py`` (same parameters and ramp),
re-simulated with the injection stopped at shut-in (15.14 d) and run on to
25 d (``sims.py``). Its data cells are run here.

(a) Injection rate and WHP. The model WHP is shown with the offset P0 of the
    fit and without it: after shut-in the data fall well below P0 (to ~20 bar
    within 2 days), so the offset cannot be a static pressure; a rate-dependent
    part (e.g. a near-well or tubing loss that vanishes with the rate) is one
    reading.
(b) Event distance against time and the model stress front. After shut-in
    the fluid keeps spreading, so the tensile stress front goes on moving
    outward (in this run slightly faster than with the injection continued)
    while the well pressure falls. The catalogue ends at 17.97 d; up to then
    the events do not follow it past ~800 m.
"""

import sys

import matplotlib.pyplot as plt
import numpy as np

from fracinj import analysis, paths, plotting

sys.path.insert(0, str(paths.ROOT / "explore" / "geot"))
from sims import DAY, T_SI, all_runs  # noqa: E402

SOURCE = paths.ROOT / "scripts" / "geot" / "fig4_soultz.py"
ns = {}
exec(SOURCE.read_text().split("# %% figure")[0], ns)  # data, model cells and style
t_q, q, whp, t_ev, r_ev, P0 = ns["t_q"], ns["q"], ns["whp"], ns["t_ev"], ns["r_ev"], ns["P0"]

T_END = 25.0  # d

# %% model with shut-in, and the uninterrupted ramp for comparison

runs = all_runs()
model = {}
for name in ("shut-in", "ramp"):
    run = runs[name]
    fr, pi = analysis.analyze_front(run, stress_front=True), analysis.analyze_p_inj(run)
    keep_f, keep_p = (fr.t > 0) & (fr.t <= T_END * DAY), (pi.t > 0) & (pi.t <= T_END * DAY)
    model[name] = (fr.t[keep_f] / DAY, fr.y[keep_f], pi.t[keep_p] / DAY, pi.y[keep_p] / 1e5)

t_f, x_f, t_p, p_m = model["shut-in"]
after = t_f > T_SI
print(
    f"front at shut-in {np.interp(T_SI, t_f, x_f):.0f} m, at {T_END:g} d {x_f[-1]:.0f} m; "
    f"model WHP (no offset) at shut-in {np.interp(T_SI, t_p, p_m):.0f} bar, "
    f"2 d later {np.interp(T_SI + 2, t_p, p_m):.0f} bar"
)

# %% figure

fig = plt.figure(
    figsize=(plotting.DOUBLE_COLUMN, 0.42 * plotting.DOUBLE_COLUMN),
    layout="constrained",
    clear=True,
    num=1,
)
ax_h, ax_f = fig.subplots(1, 2, sharex=True)
for ax in (ax_h, ax_f):
    ax.axvline(T_SI, color="k", lw=0.8)
    ax.axvspan(T_SI, T_END, color="0.93", lw=0, zorder=0)
ax_h.text(T_SI + 0.2, 0.97, "after shut-in", transform=ax_h.get_xaxis_transform(), va="top")

# (a) hydraulics
ax_p = ax_h.twinx()
rec = (t_q > 0) & (t_q < T_END)
ax_h.fill_between(t_q[rec], q[rec], color="C0", alpha=0.25, lw=0, label="Injection rate")
data = rec & (whp > 1)
ax_p.plot(t_q[data], whp[data], ".", ms=1.2, color="0.35", rasterized=True, label="Wellhead pressure")
ax_p.plot(t_p, p_m + P0, color="C3", lw=1.8, label=f"Model + {P0:.0f} bar")
ax_p.plot(t_p, p_m, color="C3", lw=1.2, ls="--", label="Model, no offset")
ax_p.plot(model["ramp"][2], model["ramp"][3] + P0, color="C3", lw=0.8, ls=":",
          label="Model, injection not stopped")
ax_h.set(xlabel="Time since first event (days)", ylabel="Injection rate (l/s)",
         xlim=(0, T_END), ylim=(0, 60))
ax_h.yaxis.label.set_color("C0")
ax_h.tick_params(axis="y", colors="C0")
ax_p.set(ylabel="Wellhead pressure (bar)", ylim=(0, 150))
ax_p.grid(False)

# (b) seismicity
ax_f.scatter(t_ev, r_ev, s=1, color="0.7", rasterized=True, label="Events")
ax_f.plot(t_f, x_f, color="C3", lw=1.8, label="Model stress front")
ax_f.plot(model["ramp"][0], model["ramp"][1], color="C3", lw=0.8, ls=":")
ax_f.axvline(t_ev.max(), color="0.4", ls="--", lw=0.8)
ax_f.text(t_ev.max() + 0.2, 0.03, "end of\ncatalogue", transform=ax_f.get_xaxis_transform(),
          color="0.3", fontsize=7)
ax_f.set(xlabel="Time since first event (days)", ylabel="Distance from injection point (m)",
         ylim=(0, 1400))

ax_h.set_title("(a) Hydraulic record", loc="left")
ax_f.set_title("(b) Seismicity and stress front", loc="left")
handles, labels = [], []
for ax in (ax_h, ax_p, ax_f):
    h, lab = ax.get_legend_handles_labels()
    handles, labels = handles + h, labels + lab
fig.legend(handles, labels, loc="outside lower center", ncols=4, markerscale=2)

fig.canvas.draw_idle()
plt.pause(0.01)

# %%

plotting.save_figure(fig, "shut-in", ext="pdf", subdir="geot/explore")
