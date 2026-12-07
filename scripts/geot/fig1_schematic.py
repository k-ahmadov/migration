"""Fig. 1: schematic of the radial model, shapes from the Soultz model run.

(a) Plan view of the fracture plane: overpressure around the injection well and
    the ring of the tensile stress front, where seismicity is expected.
(b) Radial section through the well: the fluid-filled, pressurised part of the
    fracture (overpressure, above the plane, to scale) and the induced
    normal-stress change on the plane (own scale: compression drawn downward,
    the much smaller tensile lobe at the front upward and exaggerated).

Shapes are not sketched: they are the Soultz model run
(``scripts/geot/fig4_soultz.py``) at T_SNAP. Its parameters (the table of the
paper) are printed.
"""

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import colors as mcolors

from fracinj import io, paths, physics, plotting

plotting.use_engineering_style()

DAY = 86_400
RUN = paths.results_dir("halfspace", "radial", "soultz_joint_fit_shut_in") / "scan-p0-55bar.hdf5"
T_SNAP = 10.0  # d
P0 = 64.0  # bar, offset of the Soultz fit (fig4_soultz.py)
R_W = 0.08  # m
M_INJECTED = 2.62e-3 / DAY  # m^3/s^2, ramp of the injected rate (joint_fit.py)

# %% data

run = io.read_halfspace(RUN)
prm = run.params
x, p = io.sort_fields(run.x_sc, run.p)
_, sn = io.sort_fields(run.x_sc, run.sn)
k = int(np.searchsorted(run.t, T_SNAP * DAY))
p_k, sn_k = p[k] / 1e6, sn[k] / 1e6  # MPa
ell = x[np.argmin(sn_k)]
r_max = 1.6 * ell
print(f"t = {run.t[k] / DAY:.1f} d: stress front at {ell:.0f} m, well overpressure {p_k[0]:.2f} MPa")

a_k, D = physics.mobility(prm), physics.diffusivity(prm)
t_star = a_k * prm.w_i**4 / (prm.m_q / (2 * np.pi))
print(
    f"k_n = {prm.k_n / 1e9:.0f} GPa/m, w_i = {prm.w_i * 1e6:.1f} um, D = {D:.3f} m^2/s, "
    f"m = {prm.m_q:.2e} m^3/s^2 ({prm.m_q / M_INJECTED:.1e} of the injected ramp), "
    f"t_* = {t_star / DAY:.1f} d, p0 = {P0:.0f} bar, r_w = {R_W * 100:.0f} cm, "
    f"E = {prm.E / 1e9:.0f} GPa, nu = {prm.nu:.2f}, mu = {prm.mu * 1e3:.0f} mPa s"
)

# %% figure

fig = plt.figure(
    figsize=(plotting.DOUBLE_COLUMN, 0.4 * plotting.DOUBLE_COLUMN),
    layout="constrained",
    clear=True,
    num=1,
)
ax_plan, ax_sec = fig.subplots(1, 2, width_ratios=(1, 1.6))

# (a) plan view
g = np.linspace(-r_max, r_max, 401)
X, Y = np.meshgrid(g, g)
R = np.hypot(X, Y)
P = np.where(R <= x[-1], np.interp(R, x, p_k), 0.0)
mesh = ax_plan.pcolormesh(g, g, np.ma.masked_less_equal(P, 0), cmap="Blues",
                          norm=mcolors.Normalize(0, p_k.max()), shading="auto", rasterized=True)
theta = np.linspace(0, 2 * np.pi, 200)
ax_plan.plot(ell * np.cos(theta), ell * np.sin(theta), color="C3", ls="--", lw=1.2)
ax_plan.plot(0, 0, "ko", ms=4)
ax_plan.annotate("well", (0, 0), xytext=(6, 6), textcoords="offset points", fontsize=7)
ax_plan.annotate("stress front", (ell * np.cos(0.8), ell * np.sin(0.8)), xytext=(2, 4),
                 textcoords="offset points", color="C3", fontsize=7)
ax_plan.set(aspect="equal", xlim=(-r_max, r_max), ylim=(-r_max, r_max),
            xlabel="East (m)", ylabel="North (m)")
fig.colorbar(mesh, ax=ax_plan, location="bottom", label="Overpressure (MPa)", shrink=0.9)
ax_plan.set_title("(a) Fracture plane, plan view", loc="left")

# (b) section through the well
xs = np.concatenate([-x[::-1], x])
ps = np.concatenate([p_k[::-1], p_k])
ss = np.concatenate([sn_k[::-1], sn_k])
scale = 1 / p_k.max()  # overpressure -> axis units (well = 1)
ax_sec.fill_between(xs, 0, ps * scale, where=ps > 0, color="C0", alpha=0.35, lw=0)
ax_sec.plot(xs, ps * scale, color="C0", lw=1.2, label="Overpressure")
# stress on its own scale: compression down to -0.6, tension up to +0.25
c_gain, t_gain = 0.6 / ss.max(), 0.25 / -ss.min()
s_plot = np.where(ss > 0, -ss * c_gain, -ss * t_gain)
gain = t_gain / c_gain
ax_sec.plot(xs, s_plot, color="C3", lw=1.2,
            label=rf"$\Delta\sigma_n$ (tension up, $\times{gain:.0f}$)")
ax_sec.text(0.03 * r_max, -0.6, "compression", fontsize=7, color="C3", va="center")
ax_sec.annotate("tension", (ell, 0.25), xytext=(10, 12), textcoords="offset points",
                fontsize=7, color="C3", arrowprops={"arrowstyle": "-", "lw": 0.6, "color": "C3"})
ax_sec.axhline(0, color="k", lw=1.5)  # fracture
ax_sec.plot([0, 0], [0, 1.6], color="k", lw=3, solid_capstyle="butt")  # well
ax_sec.text(0.02 * r_max, 1.55, "well", fontsize=7, va="top")
for sgn in (-1, 1):
    ax_sec.axvline(sgn * ell, color="C3", ls="--", lw=0.8)
ax_sec.annotate("", xy=(-ell, -0.8), xytext=(0, -0.8),
                arrowprops={"arrowstyle": "->", "lw": 0.8})
ax_sec.text(-ell / 2, -0.77, rf"$\ell$ = {ell:.0f} m", ha="center", va="bottom", fontsize=7)
ax_sec.text(-0.98 * r_max, 0.04, "fracture", fontsize=7, va="bottom")
ax_sec.set(xlim=(-r_max, r_max), ylim=(-0.95, 1.7), yticks=[],
           xlabel="Distance along the fracture (m)")
ax_sec.legend(loc="upper right", fontsize=6.5)
ax_sec.set_title(f"(b) Section through the well, t = {T_SNAP:g} d", loc="left")

fig.canvas.draw_idle()
plt.pause(0.01)

# %%

plotting.save_figure(fig, "fig1-schematic", ext="pdf", subdir="geot")
