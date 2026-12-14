import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LogNorm

from fracinj import analysis, io, paths, physics
from fracinj.solvers import closed_form, similarity
from fracinj.types import Parameters

# %%

RUN_PATH = paths.results_dir("halfspace", "ramp", "long") / "m_q-1e-13.hdf5"
run = io.read_halfspace(RUN_PATH)

ell_rig = analysis.front_rigid_ramp(run, stress_front=True)
ell_soft = analysis.front_soft_ramp(run, stress_front=True)

pinj_rig = analysis.p_inj_rigid_ramp(run)
pinj_soft = analysis.p_inj_soft_ramp(run)

RIGID = analysis.regime_for("rigid", "ramp")
SOFT = analysis.regime_for("soft", "ramp")

# %%

n_profiles = 10
t = np.geomspace(run.t[20], run.t[-1], n_profiles)
ind = np.unique(np.searchsorted(run.t, t))

ell = ell_rig.A_ana * run.t ** (ell_rig.alpha_ana) + ell_soft.A_ana * run.t ** (
    ell_soft.alpha_ana
)
# exponent decreases in time (3/2 -> 3/5), so the harmonic sum, not the sum
pinj = 1 / (
    1 / (pinj_rig.A_ana * run.t**pinj_rig.alpha_ana)
    + 1 / (pinj_soft.A_ana * run.t**pinj_soft.alpha_ana)
)

# %%


def self_similar(
    w: np.ndarray,
    x: np.ndarray,
    t: float,
    rig: analysis.Regime,
    soft: analysis.Regime,
    p: Parameters,
):
    # Aperture: exponent decreases in time (3/2 -> 3/5) -> harmonic sum.
    w_rig = rig.theta0 * rig.aperture_amplitude(p) * t**rig.aperture_exponent
    w_soft = soft.theta0 * soft.aperture_amplitude(p) * t**soft.aperture_exponent
    theta = w / (w_rig * w_soft / (w_rig + w_soft))
    # Front: exponent increases in time (1/2 -> 7/5) -> sum.
    zeta = x / (
        rig.zeta_front * rig.distance_amplitude(p) * t**rig.distance_exponent
        + soft.zeta_front * soft.distance_amplitude(p) * t**soft.distance_exponent
    )
    return zeta, theta


# %%

# Limiting similarity solutions, in the same normalisation as `self_similar`:
# zeta / zeta_front and theta / theta0. t << t_c: exact linear (n = 0);
# t >> t_c: n = 3 with a dry far field (w_i neglected).
t_c = physics.cubic_scales(run.params).t_c

zeta_rig = np.linspace(0, 4 * RIGID.zeta_front, 400)
theta_rig = closed_form.exact("neumann", i=RIGID.i)(zeta_rig)

zeta_soft, theta_soft = similarity.solve(SOFT.n, "neumann", i=SOFT.i)

# %%

CW, GR = 3.25, 1.618
fig = plt.figure(
    figsize=(2 * CW, CW / GR), dpi=300, layout="constrained", clear=True, num=1
)
ax1, ax2 = fig.subplots(1, 2)

norm = LogNorm(run.t[ind[0]] / t_c, run.t[ind[-1]] / t_c)
cmap = plt.get_cmap("viridis_r")
for k in ind:
    color = cmap(norm(run.t[k] / t_c))
    zeta, theta = self_similar(
        w=run.w[k] - run.params.w_i,
        x=run.x_vert,
        t=run.t[k],
        rig=RIGID,
        soft=SOFT,
        p=run.params,
    )
    ax1.plot(run.x_vert, run.w[k] * 1e6, color=color)
    ax2.plot(zeta, theta, color=color, lw=0.8)

ax2.plot(
    zeta_rig / RIGID.zeta_front, theta_rig / RIGID.theta0, "k:", lw=2, label="Rigid"
)
ax2.plot(
    zeta_soft / SOFT.zeta_front, theta_soft / SOFT.theta0, "k--", lw=2, label="Soft"
)
ax2.legend(frameon=False)

ax1.set(xlabel="Distance (m)", ylabel="Aperture ($\\mu$m)", title="Aperture profiles")
ax2.set(
    xlim=(0, 1.5),
    xlabel=r"$\zeta = x / (\ell_\mathrm{rigid} + \ell_\mathrm{soft})$",
    ylabel=r"$\theta = \Delta w\,(1/w_\mathrm{rigid} + 1/w_\mathrm{soft})$",
    title="Rescaled profiles",
)
fig.colorbar(plt.cm.ScalarMappable(norm, cmap), ax=[ax1, ax2], label="$t / t_c$")
fig.canvas.draw_idle()
plt.pause(0.01)

# %%
fig.savefig("/home/kahmadov/phd/migration/figures/aperture_scaled_by_sum_asymptotes.png", dpi=300)
