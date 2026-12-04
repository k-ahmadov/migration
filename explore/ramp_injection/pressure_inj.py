"""Dimensionless injection-point pressure of the planar ramp runs, with asymptotes.

Scales (``physics.ramp_rate_fixed_aperture_cubic``): w_c = w_i,
t_c = x_c^2 / (a w_i^3) with a w_i^4 / x_c = m_q t_c, p_c = k_n w_i. In these
units both asymptotes are universal (``analysis`` table, rigid/ramp and soft/ramp):

    rigid (t << t_c):  p = THETA_R t^(3/2),  THETA_R = 4 / (3 sqrt(pi)) = 0.752
    soft  (t >> t_c):  p = THETA_S t^(3/5),  THETA_S = 1.144

The rigid asymptote grows faster, so the runs follow the smaller of the two
branches (rigid early, soft late). The sum of asymptotes would pick the larger
one; the harmonic sum 1/p = 1/p_rigid + 1/p_soft follows the smaller one and
matches the runs.
"""

import matplotlib.pyplot as plt
import numpy as np

from fracinj import analysis, io, paths, physics, plotting

MARKERS = ["o", "s", "^", "D", "v", "p", "<", ">"]
THETA_R, THETA_S = analysis.THETA0_RIGID_RAMP, analysis.THETA0_SOFT_RAMP
ALPHA_R, ALPHA_S = 3 / 2, 3 / 5

# %% data

result_dir = paths.results_dir("halfspace", "ramp")
mq_values = np.geomspace(1e-14, 1e-7, 8)
runs = [io.read_halfspace(result_dir / f"m_q-{m_q:.0e}.hdf5") for m_q in mq_values]
scales = [physics.ramp_rate_fixed_aperture_cubic(run.params) for run in runs]

series = []  # (t / t_c, p_inj / (k_n w_i)) per run
for run, sc in zip(runs, scales):
    fit = analysis.analyze_p_inj(run)
    keep = fit.t > 0
    series.append((fit.t[keep] / sc.t_c, fit.y[keep] / (run.params.k_n * sc.w_c)))

t_all = np.concatenate([t for t, _ in series])
t_nd = np.geomspace(t_all.min(), t_all.max(), 300)
p_rigid = THETA_R * t_nd**ALPHA_R
p_soft = THETA_S * t_nd**ALPHA_S
p_harm = 1 / (1 / p_rigid + 1 / p_soft)
t_cross = (THETA_S / THETA_R) ** (1 / (ALPHA_R - ALPHA_S))  # asymptotes cross

# %% figure

CW, GR = 3.25, 1.618
fig = plt.figure(
    figsize=(1.4 * CW, 1.5 * CW / GR), dpi=300, layout="constrained", clear=True, num=1
)
ax = fig.subplots()

run_handles = []
for i, ((t, p), run) in enumerate(zip(series, runs)):
    (h,) = ax.plot(
        t,
        p,
        marker=MARKERS[i % len(MARKERS)],
        mfc="k" if i % 2 == 0 else "none",
        mec="k",
        mew=0.6,
        ms=3,
        ls="none",
        markevery=0.08,
        label=rf"${plotting.sci_latex(run.params.m_q)}$",
    )
    run_handles.append(h)

(l_rigid,) = ax.plot(
    t_nd, p_rigid, color="tab:gray", ls=":", lw=1.2, label=r"Rigid, $\theta_r \hat t^{3/2}$"
)
(l_soft,) = ax.plot(
    t_nd, p_soft, color="tab:gray", ls="--", lw=1.2, label=r"Soft, $\theta_s \hat t^{3/5}$"
)
(l_harm,) = ax.plot(t_nd, p_harm, color="C0", lw=1.5, label="Harmonic sum")
ax.axvline(t_cross, color="0.3", lw=0.6)

ax.set(
    xscale="log",
    yscale="log",
    xlabel=r"Dimensionless time $\hat t = t / t_c$",
    ylabel=r"Dimensionless pressure $\hat p = p_\mathrm{inj} / k_n w_0$",
)
ax.legend(
    handles=[l_rigid, l_soft, l_harm], loc="upper left"
)
fig.legend(
    handles=run_handles,
    loc="outside upper center",
    ncols=4,
    title=r"$m_q$ (m$^2$/s$^2$)",
)

fig.canvas.draw_idle()
plt.pause(0.01)

# %%

# plotting.save_figure(fig, "ramp-inj-pressure", ext="pdf")
plotting.copy_figure(fig)
