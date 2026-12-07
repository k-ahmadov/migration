"""Basel 2006: injection rate, seismicity front and WHP against the 1D ramp model.

Model: the 1D simulation of ``joint_fit.py`` with k_n = 3000 GPa/m (w_i = 5.5 um,
effective ramp m = 1.46e-14 m^2/s^2 per unit length and wing), its stress front
and injection pressure plus the offset P0 re-fitted to it.

Without an offset the model cannot fit both data sets. The lowest defensible
offset (Delta chi^2 <= 3.84 to the best fit, effective number of points from
the residual autocorrelation) is ~86 bar, reached at k_n = 10 000 GPa/m
(``k_n-10000GPa.hdf5``); 3000 GPa/m is kept as the less extreme stiffness.

Only data up to the rate cut are modelled (grey: not fitted).

Also shown, with the same parameters (no fitting): the sum of the front
asymptotes, eta sqrt(D t) + zeta (a m^3)^(1/5) t^(7/5), and the harmonic sum of
the pressure asymptotes, 1/p = 1/p_rigid + 1/p_soft, plus P0. For comparison, a
linear diffusion (rigid only) model fitted to the data: front a sqrt(t) (fitted
as the envelope in crossover.py) and WHP p0 + c t^(3/2) (least squares from
P_START to the rate cut, the window of joint_fit.py).
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from fracinj import analysis, detection, io, math_utils, paths, physics, plotting
from fracinj.solvers import closed_form

DAY = 86_400
PERCENTILE, BIN_SIZE = 75, 50  # front envelope, as crossover.py
P0 = 89.0  # bar, offset re-fitted to this simulation in joint_fit.py
T_MAX = 6.2  # d
P_START = 0.75  # d: WHP window of the linear-diffusion fit (as joint_fit.py)
ETA = closed_form.rigid_stress_front("neumann", i=1)  # 1.343
ZETA = closed_form.front_approximation(3, "neumann", i=1).zeta_front  # 0.588
THETA_R, THETA_S = analysis.THETA0_RIGID_RAMP, analysis.THETA0_SOFT_RAMP
RUN = paths.results_dir("halfspace", "basel_joint_fit") / "k_n-3000GPa.hdf5"
HYDRAULIC = paths.DATA / "basel1_2006_digitized_WHP_and_rate.csv"

plt.rcParams.update(
    {
        "font.size": 7,
        "axes.labelsize": 7,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "legend.fontsize": 7,
    }
)

# %% data: days since injection start

hyd = pd.read_csv(HYDRAULIC, comment="#", parse_dates=["datetime"])
t_q = hyd["hours_since_injection_start"].to_numpy() / 24
q = hyd["flow_rate_Lpm"].to_numpy() / 60  # l/s
whp = hyd["whp_bar"].to_numpy()
is_injection = (hyd["phase"] == "injection").to_numpy()
i_peak = np.argmax(np.where(is_injection, q, 0))
RATE_CUT = t_q[i_peak:][q[i_peak:] < 0.90 * q[i_peak]].min()

before = t_q < RATE_CUT
m_Q = (t_q[before] @ q[before]) / (t_q[before] @ t_q[before])  # ramp through 0

t_ev, r_ev = io.load("basel")  # s since injection start
t_ev = t_ev / DAY
t_env, r_env = detection.percentile_envelope(
    t_ev[t_ev < RATE_CUT], r_ev[t_ev < RATE_CUT], bin_size=BIN_SIZE, percentile=PERCENTILE
)

# %% model

run = io.read_halfspace(RUN)
front = analysis.analyze_front(run, stress_front=True)
p_inj = analysis.analyze_p_inj(run)
t_f, x_f = front.t / DAY, front.y
t_p, p_m = p_inj.t / DAY, p_inj.y / 1e5 + P0
t_f, x_f = t_f[t_f <= RATE_CUT], x_f[t_f <= RATE_CUT]
t_p, p_m = t_p[t_p <= RATE_CUT], p_m[t_p <= RATE_CUT]
t_ramp = np.linspace(0, RATE_CUT, 50)

# asymptotes with the simulation parameters
k_n, m = run.params.k_n, run.params.m_q
a_k, D = physics.mobility(run.params), physics.diffusivity(run.params)
t_s = np.linspace(RATE_CUT / 500, RATE_CUT, 300) * DAY  # s
x_sum = ETA * np.sqrt(D * t_s) + ZETA * (a_k * m**3) ** 0.2 * t_s**1.4
p_rigid = THETA_R * k_n * m * t_s**1.5 / np.sqrt(D)
p_soft = THETA_S * k_n * (m**2 / a_k) ** 0.2 * t_s**0.6
p_harm = 1 / (1 / p_rigid + 1 / p_soft) / 1e5 + P0
t_s = t_s / DAY

# linear diffusion (rigid only), fitted to the data
(a_lin,) = math_utils.fit_power_sum(t_env, r_env, (1 / 2,), "weight")
win = is_injection & (q > 0) & (t_q >= P_START) & (t_q < RATE_CUT)
(p0_lin, c_lin), *_ = np.linalg.lstsq(
    np.column_stack([np.ones(win.sum()), t_q[win] ** 1.5]), whp[win], rcond=None
)
x_lin = a_lin * np.sqrt(t_s)
p_lin = p0_lin + c_lin * t_s**1.5
print(f"linear diffusion: D = {(a_lin / ETA) ** 2 / DAY:.3f} m^2/s, "
      f"WHP = {p0_lin:.0f} + {c_lin:.1f} t^1.5 bar")

# %% figure

CW = 3.25
fig = plt.figure(figsize=(CW, 1.1 * CW), dpi=300, layout="constrained", clear=True, num=1)
ax_q, ax_f, ax_p = fig.subplots(3, 1, sharex=True, height_ratios=(1, 2, 2))

for ax in (ax_q, ax_f, ax_p):
    ax.axvspan(RATE_CUT, T_MAX, color="0.93", lw=0)  # not modelled

ax_q.plot(t_q[t_q > 0], q[t_q > 0], color="k", lw=0.8, label="Data")
ax_q.plot(t_ramp, m_Q * t_ramp, color="C1", ls="--", lw=1, label=rf"$m_Q t$")
ax_q.set(ylabel="$Q$ (l/s)", ylim=(0, 65))
ax_q.legend(loc="upper left", frameon=False)

ax_f.scatter(t_ev, r_ev, s=1, color="0.75", rasterized=True, label="Events")
ax_f.scatter(t_env, r_env, s=6, color="k", label=rf"Envelope ({PERCENTILE}\%)")
ax_f.plot(t_f, x_f, color="C0", lw=1.5, label="Model")
ax_f.plot(t_s, x_sum, color="C2", ls="--", lw=1, label="Sum of asymptotes")
ax_f.plot(t_s, x_lin, color="C3", ls="-.", lw=1, label="Linear diffusion")
ax_f.set(ylabel="Distance (m)", ylim=(0, 700))
ax_f.legend(loc="upper left", frameon=False)

show = is_injection & (q > 0)
ax_p.plot(t_q[show], whp[show], ".", ms=1.5, color="0.5", label="WHP")
ax_p.plot(t_p, p_m, color="C0", lw=1.5, label=rf"Model $+\ {P0:.0f}$ bar")
ax_p.plot(t_s, p_harm, color="C2", ls="--", lw=1, label="Harmonic sum")
ax_p.plot(t_s, p_lin, color="C3", ls="-.", lw=1, label="Linear diffusion")
ax_p.set(
    ylabel="WHP (bar)",
    ylim=(0, 350),
    xlim=(0, T_MAX),
    xlabel="Time since injection start (days)",
)
ax_p.legend(loc="lower right", frameon=False)

fig.canvas.draw_idle()
plt.pause(0.01)

# %%

# plotting.save_figure(fig, "basel-data-vs-model", ext="pdf")
plotting.copy_figure(fig)

# %% same figure, log axes

import matplotlib.ticker as mticker  # noqa: E402

T_MIN = 0.05  # d
pos = lambda t: t > 0  # noqa: E731

fig_log = plt.figure(
    figsize=(CW, 1.1 * CW), dpi=300, layout="constrained", clear=True, num=2
)
ax_ql, ax_fl, ax_pl = fig_log.subplots(3, 1, sharex=True, height_ratios=(1, 2, 2))

for ax in (ax_ql, ax_fl, ax_pl):
    ax.axvspan(RATE_CUT, T_MAX, color="0.93", lw=0)  # not modelled

ax_ql.plot(t_q[pos(t_q)], q[pos(t_q)], color="k", lw=0.8, label="Data")
t_ramp_log = np.geomspace(T_MIN, RATE_CUT, 50)
ax_ql.plot(t_ramp_log, m_Q * t_ramp_log, color="C1", ls="--", lw=1, label=rf"$m_Q t$")
ax_ql.set(ylabel="$Q$ (l/s)", yscale="log", ylim=(0.3, 100))
ax_ql.legend(loc="upper left", frameon=False)

ax_fl.scatter(t_ev, r_ev, s=1, color="0.75", rasterized=True, label="Events")
ax_fl.scatter(t_env, r_env, s=6, color="k", label=rf"Envelope ({PERCENTILE}\%)")
ax_fl.plot(t_f[pos(t_f)], x_f[pos(t_f)], color="C0", lw=1.5, label="Model")
ax_fl.plot(t_s, x_sum, color="C2", ls="--", lw=1, label="Sum of asymptotes")
ax_fl.plot(t_s, x_lin, color="C3", ls="-.", lw=1, label="Linear diffusion")
ax_fl.set(ylabel="Distance (m)", yscale="log", ylim=(10, 4000))
ax_fl.legend(loc="upper left", frameon=False, ncols=2, columnspacing=1)

ax_pl.plot(t_q[show], whp[show], ".", ms=1.5, color="0.5", label="WHP")
ax_pl.plot(t_p[pos(t_p)], p_m[pos(t_p)], color="C0", lw=1.5,
           label=rf"Model $+\ {P0:.0f}$ bar")
ax_pl.plot(t_s, p_harm, color="C2", ls="--", lw=1, label="Harmonic sum")
ax_pl.plot(t_s, p_lin, color="C3", ls="-.", lw=1, label="Linear diffusion")
ax_pl.set(
    ylabel="WHP (bar)",
    yscale="log",
    ylim=(10, 500),
    xscale="log",
    xlim=(T_MIN, T_MAX),
    xlabel="Time since injection start (days)",
)
ax_pl.legend(loc="lower right", frameon=False)

ax_pl.set_xticks([0.1, 0.3, 1, 3])
ax_ql.set_yticks([1, 10, 100])
ax_fl.set_yticks([10, 100, 1000])
ax_pl.set_yticks([10, 100])
for axis in (ax_pl.xaxis, ax_ql.yaxis, ax_fl.yaxis, ax_pl.yaxis):
    axis.set_major_formatter(mticker.FormatStrFormatter("%g"))
    axis.set_minor_formatter(mticker.NullFormatter())

fig_log.canvas.draw_idle()
plt.pause(0.01)

# %%

# plotting.save_figure(fig_log, "basel-data-vs-model-log", ext="pdf")
