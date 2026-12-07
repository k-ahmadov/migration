"""Fig. 4: tensile normal-stress profiles, their x^-2 decay ahead of the front and
the peak amplitude with its rigid (~t) and soft (~t^(2/5)) asymptotes.

From ``explore/normal_stress/amplitude.py`` (its second figure).
"""

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import colors

from fracinj import analysis, io, paths, physics, plotting

# %%
RUN_PATH = paths.results_dir("halfspace", "ramp", "long") / "m_q-1e-13.hdf5"
run = io.read_halfspace(RUN_PATH)

# %%

snp = -np.min(run.sn, axis=1)
tc = physics.cubic_scales(run.params, ramp=True).t_c

l_e = physics.plane_strain_modulus(run.params) / (
    4 * run.params.k_n
)  # elasto-joint length L_k (m)
dpdx_well = (
    12 * run.params.mu * run.params.m_q * run.t / run.params.w_i**3
)  # |dp/dx| at the well (Pa/m), per-wing flux m_q*t
early_snp = (
    0.123 * l_e * dpdx_well
)  # peak tension (Pa), linear-diffusion regime; 0.123 = -min of F^-1[|k| f^], f = 8 i^3erfc(|eta|/2)

SOFT = analysis.Regime(
    "soft", "ramp", n=3, i=1, coefficient=physics.mobility, theta0=1.1443
)
front_velocity = 7 / 5 * SOFT.distance_amplitude(run.params) * run.t ** (2 / 5)
late_snp = (
    0.09
    * physics.plane_strain_modulus(run.params)
    * run.params.w_i
    * front_velocity
    / (4 * physics.diffusivity(run.params))
)

# %%

res_rigid = analysis.front_rigid_ramp(run, stress_front=True)
res_soft = analysis.front_soft_ramp(run, stress_front=True)


def t2l(t):
    """Modelled stress-front position: sum of the rigid and soft asymptotes."""
    return res_rigid.A_ana * t**res_rigid.alpha_ana + res_soft.A_ana * t**res_soft.alpha_ana


t_grid = np.geomspace(run.t[0] / 10, run.t[-1] * 10, 2000)  # past the run, so the top axis never clamps
ell_grid = t2l(t_grid)


def l2t(x):
    return np.interp(x, ell_grid, t_grid)

ind_min = np.argmin(run.sn, axis=1)
x_peak = run.x_sc[ind_min]  # measured position of the peak tension

# profiles only while the front is in the first half of the domain (no boundary effect)
n_profiles = 5
idx_max = np.searchsorted(run.t, l2t(run.params.L / 2))
ind = np.searchsorted(run.t, np.geomspace(run.t[100], run.t[idx_max], n_profiles))
# rigid (C0) -> soft (C1), the same colours as the asymptotes in figure 1
cmap = colors.LinearSegmentedColormap.from_list("rigid_soft", ["C0", "C1"])
norm = colors.LogNorm(vmin=run.t[ind[0]], vmax=run.t[ind[-1]])


# %%
CW, GR = 3.25, 1.618
fig = plt.figure(
    figsize=(1.5*CW, 1.2 * CW / GR), dpi=300, layout="constrained", clear=True, num=2
)
ax = fig.subplots()
ax.axvline(t2l(tc), color="0.5", linestyle=":")
for i in ind:
    ax.plot(run.x_sc, -run.sn[i], color=cmap(norm(run.t[i])))
    sn_decay = -run.sn[i, ind_min[i]:]
    x_decay = run.x_sc[ind_min[i]:]
    pref_decay = np.exp(np.mean(np.log(sn_decay) + 2*np.log(x_decay)))
    ax.plot(x_decay, pref_decay/x_decay**2, color="k", ls="--", lw=0.6,
            label=r"decay, $\propto x^{-2}$" if i == ind[0] else None)
    # ax.plot(x_peak[i], snp[i], "kx")

ax.plot(t2l(run.t), snp, "k-", label="peak")
ax.plot(t2l(run.t), early_snp, "--", color="C0", lw=0.8, label=r"rigid, $\propto t$")
ax.plot(t2l(run.t), late_snp, "--", color="C1", lw=0.8, label=r"soft, $\propto t^{2/5}$")

ax.set(
    xlabel="Distance (m)",
    ylabel=r"Tensile stress $-\sigma_n$ (Pa)",
    xscale="log",
    yscale="log",
    xlim=(1, None),
    ylim=(1e-1, 3 * snp.max()),
)

secax = ax.secondary_xaxis("top", functions=(l2t, t2l))
secax.set_xlabel("Time front reaches $x$ (s)")
ax.legend(loc="upper left", fontsize="x-small", frameon=False)
fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), ax=ax, label="Profile time (s)")

fig.canvas.draw_idle()
plt.pause(0.01)

# %%

plotting.save_figure(fig, "fig4-amplitude-decay", ext="pdf", subdir="jgr")
