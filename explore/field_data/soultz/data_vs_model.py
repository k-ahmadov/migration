"""Soultz 1993: injection rate, seismicity front and WHP against the radial ramp model.

Radial counterpart of ``explore/field_data/basel/data_vs_model.py``. Model: the
radial simulation of ``joint_fit.py`` for the p0 = 55 bar scan set
(k_n ~ 110 GPa/m, w_i ~ 17 um, effective ramp m ~ 1.3e-11 m^3/s^2), its stress
front and injection pressure at the well radius plus the offset P0.

The offset is the lowest defensible one: profiling the joint misfit in p0 (full
simulations, p0 re-fitted), it is the lowest p0 whose Delta chi^2 to the best fit
is <= 3.84 (95 %, one parameter), with sigma = best-fit rms per data set and an
effective number of points N (1 - r) / (1 + r) from the lag-1 autocorrelation r
of the residuals. Without an offset the model cannot fit both data sets.

Time from the first event (the pulse test and the low-rate injection before it
are left out); fitted up to shut-in (grey: not fitted).

Also shown, with the simulation parameters (no fitting): the sum of the front
asymptotes (rigid prefactor at its simulator value, see joint_fit.py) and
the harmonic sum of the log-corrected pressure asymptotes, plus P0. For
comparison, a linear diffusion (rigid only) model fitted to the data: front
a sqrt(t) and WHP p0 + c1 t + c2 t ln t with c2 >= 0 (the radial rigid
pressure grows as t ln(t / tau)), both by least squares up to shut-in.
"""

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
from scipy.optimize import lsq_linear

from fracinj import analysis, detection, io, math_utils, paths, physics, plotting
from fracinj.solvers import closed_form

DAY = 86_400
PERCENTILE, BIN_SIZE = 90, 50  # front envelope, as crossover.py
P0 = 64.0  # bar, lowest defensible offset, re-fitted to this simulation
FIT_END = 15.14  # d since the first event: shut-in
T_MAX = 16.0  # d
Q_MIN = 0.05  # l/s
R_W = 0.08  # m, well radius of the simulation's source cell
ETA_SIM = 0.84 * closed_form.rigid_stress_front("neumann", i=1, geometry="radial")
ZETA = closed_form.front_approximation(3, "neumann", i=1, geometry="radial").zeta_front
C_SOFT = -0.795
RUN = paths.results_dir("halfspace", "radial", "soultz_joint_fit_shut_in") / "scan-p0-55bar.hdf5"
HYDRAULIC = (
    paths.DATA / "SSFS1993-Hydraulic" / "SSFS1993-Hydraulic_september"
    / "SSFS1993-Hydraulic_september.csv"
)
CATALOGUE_T0 = pd.Timestamp("1993-09-02 16:19:11.72")  # first event, local time

plt.rcParams.update(
    {
        "font.size": 7,
        "axes.labelsize": 7,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "legend.fontsize": 7,
    }
)

# %% data: days since the first event

hyd = pd.read_csv(HYDRAULIC, sep=";", parse_dates=["datetime"])
q = hyd["q_in_comb_max (l/s)"].to_numpy()
whp = hyd["p_wellhead (bar)"].to_numpy()
t_q = (hyd["datetime"] - CATALOGUE_T0).dt.total_seconds().to_numpy() / DAY

ramp = (t_q > 0) & (t_q < FIT_END)
m_Q = (t_q[ramp] @ q[ramp]) / (t_q[ramp] @ t_q[ramp])  # ramp through 0

t_ev, r_ev = io.load("soultz")  # s since the first event
t_ev = t_ev / DAY
ramp_ev = (t_ev > 0) & (t_ev < FIT_END)
t_env, r_env = detection.percentile_envelope(
    t_ev[ramp_ev], r_ev[ramp_ev], bin_size=BIN_SIZE, percentile=PERCENTILE
)
t_env, r_env = np.asarray(t_env), np.asarray(r_env)

show = (t_q > 0) & (q > Q_MIN) & (whp > 1)  # injecting

# %% model

run = io.read_halfspace(RUN)
front = analysis.analyze_front(run, stress_front=True)
p_inj = analysis.analyze_p_inj(run)
t_f, x_f = front.t / DAY, front.y
t_p, p_m = p_inj.t / DAY, p_inj.y / 1e5 + P0
keep_f, keep_p = (t_f > 0) & (t_f <= FIT_END), (t_p > 0) & (t_p <= FIT_END)
t_f, x_f, t_p, p_m = t_f[keep_f], x_f[keep_f], t_p[keep_p], p_m[keep_p]

# asymptotes with the simulation parameters
k_n, w_i, m = run.params.k_n, run.params.w_i, run.params.m_q
a_k, D = physics.mobility(run.params), physics.diffusivity(run.params)
m_pq = m / (2 * np.pi)
t_star = a_k * w_i**4 / m_pq
rho = R_W / np.sqrt(D * t_star)
t_s = np.geomspace(0.01, FIT_END, 300) * DAY  # s
x_sum = ETA_SIM * np.sqrt(D * t_s) + ZETA * a_k**0.125 * m_pq**0.375 * t_s**0.875
s = t_s / t_star
p_r = s / 2 * (np.log(4 * s / rho**2) - np.euler_gamma - 1)
bracket = 3.5 * np.log(s) - 4 * np.log(rho) + C_SOFT
p_s = np.where(bracket > 0, s**0.25 * np.abs(bracket) ** 0.25, np.inf)
p_harm = k_n * w_i / (1 / p_r + 1 / p_s) / 1e5 + P0
t_s = t_s / DAY
print(f"model: t_* = {t_star / DAY:.2f} d, rho = {rho:.1e}")

# linear diffusion (rigid only), fitted to the data
(a_lin,) = math_utils.fit_power_sum(t_env[t_env > 0], r_env[t_env > 0], (1 / 2,), "weight")
win = show & (t_q < FIT_END)
design = np.column_stack([np.ones(win.sum()), t_q[win], t_q[win] * np.log(t_q[win])])
# the t ln t coefficient is the rigid amplitude, so it is kept >= 0
coef = lsq_linear(design, whp[win], bounds=([-np.inf, -np.inf, 0], np.inf)).x
x_lin = a_lin * np.sqrt(t_s)
p_lin = coef[0] + coef[1] * t_s + coef[2] * t_s * np.log(t_s)
print(
    f"linear diffusion: D = {(a_lin / ETA_SIM) ** 2 / DAY:.3f} m^2/s, "
    f"WHP = {coef[0]:.0f} + {coef[1]:.2f} t + {coef[2]:.2f} t ln t bar"
)

# %% figure

CW = 3.25
fig = plt.figure(figsize=(CW, 1.1 * CW), dpi=300, layout="constrained", clear=True, num=1)
ax_q, ax_f, ax_p = fig.subplots(3, 1, sharex=True, height_ratios=(1, 2, 2))

for ax in (ax_q, ax_f, ax_p):
    ax.axvspan(FIT_END, T_MAX, color="0.93", lw=0)  # not modelled

t_ramp = np.linspace(0, FIT_END, 50)
ax_q.plot(t_q[t_q > 0], q[t_q > 0], color="k", lw=0.8, label="Data")
ax_q.plot(t_ramp, m_Q * t_ramp, color="C1", ls="--", lw=1, label=r"$m_Q t$")
ax_q.set(ylabel="$Q$ (l/s)", ylim=(0, 45))
ax_q.legend(loc="upper left", frameon=False)

ax_f.scatter(t_ev, r_ev, s=1, color="0.75", rasterized=True, label="Events")
ax_f.scatter(t_env, r_env, s=6, color="k", label=rf"Envelope ({PERCENTILE}\%)")
ax_f.plot(t_f, x_f, color="C0", lw=1.5, label="Model")
ax_f.plot(t_s, x_sum, color="C2", ls="--", lw=1, label="Sum of asymptotes")
ax_f.plot(t_s, x_lin, color="C3", ls="-.", lw=1, label="Linear diffusion")
ax_f.set(ylabel="Distance (m)", ylim=(0, 1200))
ax_f.legend(loc="upper left", frameon=False)

ax_p.plot(t_q[show], whp[show], ".", ms=1, color="0.5", rasterized=True, label="WHP")
ax_p.plot(t_p, p_m, color="C0", lw=1.5, label=rf"Model $+\ {P0:.0f}$ bar")
ax_p.plot(t_s, p_harm, color="C2", ls="--", lw=1, label="Harmonic sum")
ax_p.plot(t_s, p_lin, color="C3", ls="-.", lw=1, label="Linear diffusion")
ax_p.set(
    ylabel="WHP (bar)",
    ylim=(50, 140),
    xlim=(0, T_MAX),
    xlabel="Time since first event (days)",
)
ax_p.legend(loc="upper left", frameon=False, ncols=2, columnspacing=1)

fig.canvas.draw_idle()
plt.pause(0.01)

# %%

# plotting.save_figure(fig, "soultz-data-vs-model", ext="pdf")
plotting.copy_figure(fig)

# %% same figure, log axes

T_MIN = 0.05  # d
fig_log = plt.figure(
    figsize=(CW, 1.1 * CW), dpi=300, layout="constrained", clear=True, num=2
)
ax_ql, ax_fl, ax_pl = fig_log.subplots(3, 1, sharex=True, height_ratios=(1, 2, 2))

for ax in (ax_ql, ax_fl, ax_pl):
    ax.axvspan(FIT_END, T_MAX, color="0.93", lw=0)  # not modelled

t_ramp_log = np.geomspace(T_MIN, FIT_END, 50)
ax_ql.plot(t_q[t_q > 0], q[t_q > 0], color="k", lw=0.8, label="Data")
ax_ql.plot(t_ramp_log, m_Q * t_ramp_log, color="C1", ls="--", lw=1, label=r"$m_Q t$")
ax_ql.set(ylabel="$Q$ (l/s)", yscale="log", ylim=(0.05, 100))
ax_ql.legend(loc="upper left", frameon=False)

ax_fl.scatter(t_ev, r_ev, s=1, color="0.75", rasterized=True, label="Events")
ax_fl.scatter(t_env, r_env, s=6, color="k", label=rf"Envelope ({PERCENTILE}\%)")
ax_fl.plot(t_f, x_f, color="C0", lw=1.5, label="Model")
ax_fl.plot(t_s, x_sum, color="C2", ls="--", lw=1, label="Sum of asymptotes")
ax_fl.plot(t_s, x_lin, color="C3", ls="-.", lw=1, label="Linear diffusion")
ax_fl.set(ylabel="Distance (m)", yscale="log", ylim=(10, 8000))
ax_fl.legend(loc="upper left", frameon=False, ncols=2, columnspacing=1)

ax_pl.plot(t_q[show], whp[show], ".", ms=1, color="0.5", rasterized=True, label="WHP")
ax_pl.plot(t_p, p_m, color="C0", lw=1.5, label=rf"Model $+\ {P0:.0f}$ bar")
ax_pl.plot(t_s, p_harm, color="C2", ls="--", lw=1, label="Harmonic sum")
ax_pl.plot(t_s, p_lin, color="C3", ls="-.", lw=1, label="Linear diffusion")
ax_pl.set(
    ylabel="WHP (bar)",
    yscale="log",
    ylim=(10, 200),
    xscale="log",
    xlim=(T_MIN, T_MAX),
    xlabel="Time since first event (days)",
)
ax_pl.legend(loc="lower right", frameon=False)

ax_pl.set_xticks([0.1, 0.3, 1, 3, 10])
ax_ql.set_yticks([0.1, 1, 10])
ax_fl.set_yticks([10, 100, 1000])
ax_pl.set_yticks([10, 30, 100])
for axis in (ax_pl.xaxis, ax_ql.yaxis, ax_fl.yaxis, ax_pl.yaxis):
    axis.set_major_formatter(mticker.FormatStrFormatter("%g"))
    axis.set_minor_formatter(mticker.NullFormatter())

fig_log.canvas.draw_idle()
plt.pause(0.01)

# %%

# plotting.save_figure(fig_log, "soultz-data-vs-model-log", ext="pdf")
