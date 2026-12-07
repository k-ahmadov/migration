"""Fig. 5: dimensionless stress front (a) and injection pressure (b), planar ramp.

Units t_c, x_c, w_c = w_i of ``physics.ramp_rate_fixed_aperture_cubic``; the
pressure is scaled by p_c = k_n w_i. Both panels carry the analytical asymptotes
(no fitting):

    front:  ell / x_c = ETA_F t^(1/2) (rigid),  ZETA_F t^(7/5) (soft), drawn as their sum
    p_inj:  p / p_c = THETA_R t^(3/2) (rigid),  THETA_S t^(3/5) (soft), drawn as the
            harmonic sum 1/p = 1/p_rigid + 1/p_soft

The rigid pressure branch grows faster, so the runs follow the smaller one and the
harmonic sum (not the sum) is the composite (``explore/ramp_injection/pressure_inj.py``).
"""

import sys

import matplotlib.pyplot as plt
import numpy as np

from fracinj import analysis, io, paths, physics, plotting
from fracinj.solvers import closed_form

sys.path.insert(0, str(paths.ROOT / "scripts"))
from run_simulation import default_parameters, run_simulation  # pyright: ignore

COLUMN_WIDTH = 3.25  # in
MARKERS = ["o", "s", "^", "D", "v", "p", "<", ">"]
ALPHA, BETA = 1 / 2, 7 / 5  # planar ramp front: rigid t^(1/2), soft t^(7/5)
THETA_R, THETA_S = analysis.THETA0_RIGID_RAMP, analysis.THETA0_SOFT_RAMP  # 0.752, 1.144
ALPHA_P, BETA_P = 3 / 2, 3 / 5  # planar ramp p_inj: rigid t^(3/2), soft t^(3/5)

# analytical asymptotes in the t_c, x_c units used here (x_c^2 = D t_c):
#   rigid: ell / x_c = ZETA_F t_hat^(1/2), ZETA_F = 2 eta_f = 1.343, the most
#          tensile point of the stress from the exact linear (i^3 erfc) pressure
#   soft:  ell / x_c = ZETA_N t_hat^(7/5), ZETA_N = 0.588, the n=3 front-form
#          approximation (the full shooting solution gives 0.586)
ETA_F = closed_form.rigid_stress_front("neumann", i=1)
ZETA_F = closed_form.front_approximation(3, "neumann", i=1).zeta_front

# one run per rate, alternating decades: the low rates (domain L = 100 m) cover
# the rigid regime and the crossover, the high rates (L = 3 km, so the front
# has room to run) reach deep into the soft regime. Together they span
# t_hat ~ 3e-4 to 2e3 continuously; L does not enter the dimensionless result.
MQ_VALUES = [1e-14, 1e-12, 1e-10]
LONG_DIR = paths.results_dir("halfspace", "ramp", "soft_long")
LONG_MQ = [1e-8, 1e-6]
LONG_L, LONG_NX, LONG_NT = 3000.0, 2**10, 2000

# %%


def marker_style(i, p):
    """Marker style for run i, matching dimensionless.py."""
    return {
        "marker": MARKERS[i % len(MARKERS)],
        "mfc": "k" if i % 2 == 0 else "none",
        "mec": "k",
        "mew": 0.7,
        "ms": 3.5,
        "ls": "none",
        "markevery": 0.1,
        "label": rf"${plotting.sci_latex(p.m_q)}$",
    }


# %% run the long-domain sweep (only the missing files)

LONG_DIR.mkdir(parents=True, exist_ok=True)
for m_q in LONG_MQ:
    path = LONG_DIR / f"m_q-{m_q:.0e}.hdf5"
    if path.exists():
        continue
    params = default_parameters("m_q", float(m_q))
    params.L, params.Nx_p, params.Nx_sn, params.Nt = LONG_L, LONG_NX, LONG_NX, LONG_NT
    sc = physics.ramp_rate_fixed_aperture_cubic(params)
    # soft front reaches L at t_hat = (L / (ZETA_N x_c))^(5/7); run_simulation
    # truncates once the pressure gets there
    t_end = 1.3 * sc.t_c * (LONG_L / (ZETA_F * sc.x_c)) ** (1 / BETA)
    run_simulation(
        params, path, duration=t_end / physics.cubic_scales(params, pin="length").t_c
    )

# %%

result_dir = paths.results_dir("halfspace", "ramp")
runs = [io.read_halfspace(result_dir / f"m_q-{m_q:.0e}.hdf5") for m_q in MQ_VALUES]
runs += [io.read_halfspace(LONG_DIR / f"m_q-{m_q:.0e}.hdf5") for m_q in LONG_MQ]

# early runs: keep only the early part (late-time front detection is noisy)

results_front = [analysis.analyze_front(run, stress_front=True) for run in runs]
# pool every run onto dimensionless axes (t / t_c, x_f / x_c); drop points
# where the front sits within two cells of the source (not resolved)
scales = [physics.ramp_rate_fixed_aperture_cubic(run.params) for run in runs]
t_pooled, x_pooled = [], []
for run, res, sc in zip(runs, results_front, scales):
    resolved = (res.t > 0) & (res.y > 2 * abs(run.x_sc[1] - run.x_sc[0]))
    t_pooled.append(res.t[resolved] / sc.t_c)
    x_pooled.append(res.y[resolved] / sc.x_c)
t_pooled, x_pooled = np.concatenate(t_pooled), np.concatenate(x_pooled)
t_nd = np.geomspace(t_pooled.min(), t_pooled.max(), 200)

# no fitting: both prefactors are analytical. The stress front overshoots both
# asymptotes in the transition (by ~2x at t_hat ~ 1-10), so a weighted blend
# of them cannot follow it; their sum can, within -3%/+12% over all decades:
# the stress front runs ahead of the soft aperture front by about the rigid
# diffusion length.
rigid_front = ETA_F * t_nd**ALPHA
soft_front = ZETA_F * t_nd**BETA
x_front_sum = rigid_front + soft_front
T_CROSS = (ETA_F / ZETA_F) ** (1 / (BETA - ALPHA))  # asymptotes intersect
print(
    f"front: ell/x_c = {ETA_F:.4g} t^1/2 + {ZETA_F:.4g} t^7/5, "
    f"asymptotes cross at t_hat = {T_CROSS:.3g}"
)

# %% injection pressure, same runs and units, with p_c = k_n w_c

# drop the steps before the front is resolved (as in (a)): there the source cell
# of the coarse long-domain runs does not resolve the pressure either
pressures = []  # (t / t_c, p_inj / (k_n w_c)) per run
for run, res, sc in zip(runs, results_front, scales):
    fit = analysis.analyze_p_inj(run)
    resolved = (res.t > 0) & (res.y > 2 * abs(run.x_sc[1] - run.x_sc[0]))
    keep = fit.t >= res.t[resolved].min()
    pressures.append((fit.t[keep] / sc.t_c, fit.y[keep] / (run.params.k_n * sc.w_c)))
t_pp = np.concatenate([t for t, _ in pressures])
p_pp = np.concatenate([p for _, p in pressures])
t_nd_p = np.geomspace(t_pp.min(), t_pp.max(), 300)
rigid_p = THETA_R * t_nd_p**ALPHA_P
soft_p = THETA_S * t_nd_p**BETA_P
p_harm = 1 / (1 / rigid_p + 1 / soft_p)

# %% figure

CW, GR = 3.25, 1.618
fig = plt.figure(
    figsize=(2 * CW, 1.05 * CW / GR),
    dpi=150,
    layout="constrained",
    clear=True,
    num=2,
)
ax, ax_p = fig.subplots(1, 2)

handles = []
for i, (run, rf, sc, pr) in enumerate(zip(runs, results_front, scales, pressures)):
    resolved = (rf.t > 0) & (rf.y > 2 * abs(run.x_sc[1] - run.x_sc[0]))  # as in the fit
    (h,) = ax.plot(
        rf.t[resolved] / sc.t_c, rf.y[resolved] / sc.x_c, **marker_style(i, run.params)
    )
    ax_p.plot(*pr, **marker_style(i, run.params))
    handles.append(h)

(l_cross,) = ax.plot(
    t_nd, x_front_sum, "-", color="C0", lw=1.5, label="Sum of asymptotes"
)
(l_asym,) = ax.plot(t_nd, rigid_front, color="k", ls=":", lw=0.8, label="Asymptotes")
ax.plot(t_nd, soft_front, color="k", ls=":", lw=0.8)
# label each asymptote with its power law: rigid near its start, soft near its end
i_rigid = 15
i_soft = -25
ax.annotate(
    r"$\propto \hat{t}^{1/2}$",
    xy=(t_nd[i_rigid], rigid_front[i_rigid]),
    xytext=(0, 12),
    textcoords="offset points",
    ha="center",
    va="bottom",
    color="k",
)
ax.annotate(
    r"$\propto \hat{t}^{7/5}$",
    xy=(t_nd[i_soft], soft_front[i_soft]),
    xytext=(4, -4),
    textcoords="offset points",
    ha="left",
    va="top",
    color="k",
)

ax.axvline(1, color="k", ls="--", lw=0.5, zorder=-1)
ax.annotate(
    r"$\hat{t}=1$",
    (1, 5e1),
    color="k",
    ha="center",
    bbox={'pad':0.1, 'facecolor': '1', 'edgecolor': '1'}
)
ax.set(
    xlabel=r"$\hat{t}$",
    ylabel=r"$\hat{\ell}$",
    xscale="log",
    yscale="log",
    ylim=(x_pooled.min() / 2, x_pooled.max() * 2),
)
ax.legend(handles=[l_asym, l_cross], loc="upper left")

# (b) injection pressure
(l_harm,) = ax_p.plot(t_nd_p, p_harm, "-", color="C0", lw=1.5, label="Harmonic sum")
(l_asym_p,) = ax_p.plot(t_nd_p, rigid_p, color="k", ls=":", lw=0.8, label="Asymptotes")
ax_p.plot(t_nd_p, soft_p, color="k", ls=":", lw=0.8)
i_rigid_p, i_soft_p = 60, -40
ax_p.annotate(
    r"$\propto \hat{t}^{3/2}$",
    xy=(t_nd_p[i_rigid_p], rigid_p[i_rigid_p]),
    xytext=(-4, 4),
    textcoords="offset points",
    ha="right",
    va="bottom",
)
ax_p.annotate(
    r"$\propto \hat{t}^{3/5}$",
    xy=(t_nd_p[i_soft_p], soft_p[i_soft_p]),
    xytext=(4, -4),
    textcoords="offset points",
    ha="left",
    va="top",
)
ax_p.axvline(1, color="k", ls="--", lw=0.5, zorder=-1)
ax_p.set(
    xlabel=r"$\hat{t}$",
    ylabel=r"$\hat{p}_\mathrm{inj} = p_\mathrm{inj} / k_n w_i$",
    xscale="log",
    yscale="log",
    ylim=(p_pp.min() / 2, p_pp.max() * 2),
)
ax_p.legend(handles=[l_asym_p, l_harm], loc="lower right", bbox_to_anchor=(1, 0.12))
plotting.annotate_panel_labels([ax, ax_p], xy=(0.9, 0.06))
# one-column m_q legend right of the axes; as a figure legend, constrained
# layout sizes it to its contents, so the axes take the remaining width.
# The frame is off, so borderpad (default 0.4) only widens the gap to the axes.
leg = fig.legend(
    handles=handles,
    title=r"$m_\mathrm{q}$ ($\mathrm{m^2/s^2}$)",
    loc="outside right center",
    ncols=1,
    # borderpad=1.0,
)

fig.canvas.draw_idle()
plt.pause(0.01)

# %%

plotting.save_figure(fig, "fig5-dimensionless", ext="pdf", subdir="jgr")
