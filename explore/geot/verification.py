"""Verification of the radial model: the Python FVM + Hankel solver against 3DEC.

From ``explore/radial/comparison.py``: the same radial ramp injection run in
3DEC (distinct-element, quarter model: m_Q = 1e-9 m^3/s^2 per quarter) and in
``scripts/run_simulation.py`` (full point source, m_q = 4e-9 m^3/s^2).

(a) pressure and (b) normal-stress profiles at one 3DEC output time; (c)
stress-front position and (d) injection pressure against time. The 3DEC mesh is
coarse (25 contacts over 100 m, ~2 m at the well), so the front is only resolved
past a few cells: the cell size is shaded / marked.

Agreement: stress front within ~4 % (median, front past two 3DEC cells); the
injection pressure is ~15 % above 3DEC throughout, plausibly a different
effective source radius (the pressure is log-singular at a point source, so it
depends on how each code's source cell acts as a well; not checked).

The 3DEC run lives outside this repository (``THREEDEC``).
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from fracinj import io, paths, plotting

plotting.use_engineering_style()

THREEDEC = Path("/home/kahmadov/phd/explore/radial-diffusion/results/ramp/m_Q-1e-09.hdf5")
PYTHON = paths.results_dir("halfspace", "radial", "test") / "m_q-4e-09.hdf5"
I_3DEC = 200  # 3DEC output step of the profiles

# %% data

run_3 = io.read_hdf5(THREEDEC)
run_py = io.read_halfspace(PYTHON)
x3, p3 = io.sort_fields(run_3.x_sc, run_3.p)
_, sn3 = io.sort_fields(run_3.x_sc, run_3.sn)
xp, pp = io.sort_fields(run_py.x_sc, run_py.p)
_, snp = io.sort_fields(run_py.x_sc, run_py.sn)
dx = x3[1] - x3[0]  # 3DEC contact spacing
t_prof = run_3.t[I_3DEC]
i_py = int(np.searchsorted(run_py.t, t_prof))

ell_3 = x3[np.argmin(sn3, axis=1)]
ell_py = xp[np.argmin(snp, axis=1)]

# agreement where both are resolved (front past two 3DEC cells, common times)
common = (run_3.t > run_py.t[1]) & (run_3.t < run_py.t[-1]) & (ell_3 > 2 * dx)
dev_f = np.interp(run_3.t[common], run_py.t, ell_py) / ell_3[common] - 1
dev_p = np.interp(run_3.t[common], run_py.t, pp[:, 0]) / p3[common, 0] - 1
print(
    f"front: median |dev| {np.median(np.abs(dev_f)):.1%}, "
    f"injection pressure: median |dev| {np.median(np.abs(dev_p)):.1%} "
    f"({common.sum()} 3DEC times)"
)

# %% figure

fig = plt.figure(
    figsize=(plotting.DOUBLE_COLUMN, 0.62 * plotting.DOUBLE_COLUMN),
    layout="constrained",
    clear=True,
    num=1,
)
(ax_p, ax_s), (ax_f, ax_i) = fig.subplots(2, 2)
M3 = {"ls": "none", "marker": "o", "ms": 3.5, "mfc": "none", "mec": "k", "mew": 0.8, "label": "3DEC"}
LP = {"color": "C3", "lw": 1.5, "label": "This model"}

ax_p.plot(x3, p3[I_3DEC] / 1e6, **M3)
ax_p.plot(xp, pp[i_py] / 1e6, **LP)
ax_s.plot(x3, sn3[I_3DEC] / 1e3, **M3)
ax_s.plot(xp[4:], snp[i_py][4:] / 1e3, **LP)  # first cells: source singularity
for ax in (ax_p, ax_s):
    ax.axvspan(0, dx, color="0.9", lw=0)
    ax.set(xlabel="Distance from well (m)", xlim=(0, x3.max()))
ax_p.text(dx * 1.1, 0.95, "3DEC cell", transform=ax_p.get_xaxis_transform(), va="top",
          fontsize=7, color="0.4")
ax_p.set(ylabel="Fluid pressure (MPa)", ylim=(0, None))
ax_s.axhline(0, color="k", lw=0.6)
ax_s.set(ylabel=r"Normal-stress change $\Delta\sigma_n$ (kPa)")
ax_p.legend(loc="upper right", title=f"t = {t_prof:.0f} s")

ax_f.plot(run_3.t, ell_3, **M3)
ax_f.plot(run_py.t, ell_py, **LP)
ax_f.axhline(dx, color="0.5", ls="--", lw=0.8)
ax_f.text(run_3.t[1], dx * 1.1, "3DEC cell size", fontsize=7, color="0.4")
ax_f.set(xscale="log", yscale="log", xlabel="Time (s)", ylabel="Stress-front position (m)")

ax_i.plot(run_3.t, p3[:, 0] / 1e6, **M3)
ax_i.plot(run_py.t, pp[:, 0] / 1e6, **LP)
ax_i.set(xscale="log", yscale="log", xlabel="Time (s)", ylabel="Injection pressure (MPa)")
for ax in (ax_f, ax_i):
    ax.grid(True, which="both", lw=0.4)
    for line in ax.lines:
        if line.get_marker() == "o":
            line.set_markevery(0.05)

for ax, title in zip((ax_p, ax_s, ax_f, ax_i), ("(a) Pressure profile", "(b) Stress profile",
                                                 "(c) Stress front", "(d) Injection pressure")):
    ax.set_title(title, loc="left")

fig.canvas.draw_idle()
plt.pause(0.01)

# %%

plotting.save_figure(fig, "verification", ext="pdf", subdir="geot/explore")
