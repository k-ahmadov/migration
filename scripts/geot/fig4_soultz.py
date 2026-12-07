"""Fig. 4 -- Soultz 1993: hydraulic record and seismicity front against the radial ramp model.

Data and model cells as ``explore/field_data/soultz/data_vs_model.py`` (see there
for the model and the offset P0); ``fig5_q_vs_whp.py`` runs the cells above
the figure cell, so a change of model here carries over. Engineering layout:
(a) injection rate and wellhead pressure on twin axes, (b) event distance
against time with the front models. Linear axes; time from the first event,
fitted up to shut-in (grey: not fitted).

Lines (no fitting unless stated): model = the simulation (+ P0 for the WHP);
closed form = sum of the front asymptotes and harmonic sum of the pressure
asymptotes with the simulation parameters; linear diffusion = front a sqrt(t)
and WHP p0 + c1 t + c2 t ln t, both least-squares fitted to the data.
"""

import matplotlib.pyplot as plt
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

plotting.use_engineering_style()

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

fig = plt.figure(
    figsize=(plotting.DOUBLE_COLUMN, 0.42 * plotting.DOUBLE_COLUMN),
    layout="constrained",
    clear=True,
    num=1,
)
ax_h, ax_f = fig.subplots(1, 2, sharex=True)
for ax in (ax_h, ax_f):
    ax.axvspan(FIT_END, T_MAX, color="0.9", lw=0)
ax_h.text(FIT_END + 0.1, 0.98, "shut-in", transform=ax_h.get_xaxis_transform(),
          va="top", rotation=90, color="0.4")

# (a) hydraulics: rate (left, filled), WHP (right)
ax_q = ax_h
ax_p = ax_h.twinx()
t_ramp = np.linspace(0, FIT_END, 50)
ax_q.fill_between(t_q, q, where=t_q > 0, color="C0", alpha=0.25, lw=0, label="Injection rate")
ax_q.plot(t_ramp, m_Q * t_ramp, color="C0", ls="--", lw=1, label=r"Ramp $m_Q t$")
ax_p.plot(t_q[show], whp[show], ".", ms=1.2, color="0.35", rasterized=True, label="Wellhead pressure")
ax_p.plot(t_p, p_m, color="C3", lw=1.8, label=f"Model (WHP + {P0:.0f} bar)")
ax_p.plot(t_s, p_harm, color="k", ls="--", lw=0.9, label="Closed form")
ax_p.plot(t_s, p_lin, color="C2", ls="-.", lw=1, label="Linear diffusion (fitted)")
ax_q.set(
    xlabel="Time since first event (days)",
    ylabel="Injection rate (l/s)",
    xlim=(0, T_MAX),
    ylim=(0, 60),
)
ax_q.yaxis.label.set_color("C0")
ax_q.tick_params(axis="y", colors="C0")
ax_p.set(ylabel="Wellhead pressure (bar)", ylim=(0, 150))
ax_p.grid(False)

# (b) seismicity front
ax_f.scatter(t_ev, r_ev, s=1, color="0.7", rasterized=True, label="Events")
ax_f.plot(t_env, r_env, "s", ms=3, color="k", label=f"Envelope ({PERCENTILE}th pct.)")
ax_f.plot(t_f, x_f, color="C3", lw=1.8)
ax_f.plot(t_s, x_sum, color="k", ls="--", lw=0.9)
ax_f.plot(t_s, x_lin, color="C2", ls="-.", lw=1)
ax_f.set(
    xlabel="Time since first event (days)",
    ylabel="Distance from injection point (m)",
    ylim=(0, 1200),
)

# one legend for both panels: data first, then the three models (same style in both)
handles, labels = [], []
for ax in (ax_q, ax_p, ax_f):
    h, lab = ax.get_legend_handles_labels()
    handles, labels = handles + h, labels + lab
data = [i for i, lab in enumerate(labels) if not lab.startswith(("Model", "Closed", "Linear"))]
models = [i for i in range(len(labels)) if i not in data]
order = data + models
fig.legend(
    [handles[i] for i in order],
    [labels[i] for i in order],
    loc="outside lower center",
    ncols=4,
    markerscale=2,
)

ax_h.set_title("(a) Hydraulic record", loc="left")
ax_f.set_title("(b) Seismicity migration", loc="left")

fig.canvas.draw_idle()
plt.pause(0.01)

# %%

plotting.save_figure(fig, "fig4-soultz", ext="pdf", subdir="geot")
