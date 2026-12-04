"""Joint fit of the 1D ramp model to the Basel 2006 front envelope and wellhead pressure.

Unknowns: the normal stiffness k_n, the initial aperture w_i, the effective ramp
slope m (per unit length of the line source and per wing, m^2/s^2: only part of
the injected rate drives the fracture) and a constant pressure offset p0. With
a = k_n / (12 mu) and D = a w_i^3, the analytical surrogate model is

    front:     ell = ETA sqrt(D t) + ZETA (a m^3)^(1/5) t^(7/5)       (sum of asymptotes)
    pressure:  p = p0 + 1 / (1/p_r + 1/p_s)                           (harmonic sum)
               p_r = THETA_R k_n m t^(3/2) / sqrt(D),   p_s = THETA_S k_n (m^2/a)^(1/5) t^(3/5)

(``basel_crossover.py``, ``basel_whp.py``, ``explore/ramp_injection/pressure_inj.py``).
The front gives D and a m^3; the pressure amplitude then fixes k_n, and p0
absorbs the ~100 bar the WHP reaches by 0.3 d at almost zero rate (a threshold /
opening pressure; that early rise is not a ramp response and is not fitted).

Steps:
  1. least-squares fit of the surrogate, front envelope and WHP weighted equally
     (log residuals), k_n <= K_N_MAX, from several starting points;
  2. profile in k_n (best fit with k_n fixed), since the misfit is flat at high k_n;
  3. full 1D simulations (``scripts/run_simulation.py``) of CANDIDATES from the
     profile, p0 re-fitted against the simulated pressure, and scored.

Data: front = 75th-percentile envelope (bins of 50 events) up to the rate cut,
t from the injection start (as ``basel_crossover.py``); WHP = hourly medians from
P_START to the rate cut.

Result (k_n <= 10000 GPa/m): the misfit decreases slowly with k_n and the best
fit sits at the bound; in the simulations k_n = 5000 GPa/m balances both data
sets (rms log front 0.16, WHP 0.05), k_n = 10000 GPa/m gives the best front
(0.14, WHP 0.06), w_i = 4.3-5.0 um, m = 4-9e-15 m^2/s^2 (a fraction 3-6e-5 of the
injected ramp for a 370 m source), p0 ~ 85 bar.
"""

import sys

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
from scipy.optimize import least_squares, minimize_scalar

from fracinj import analysis, detection, io, math_utils, paths, physics, plotting

sys.path.insert(0, str(paths.ROOT / "scripts"))
from run_simulation import default_parameters, run_simulation  # pyright: ignore  # noqa: E402

DAY, MU = 86_400, 1e-3
ETA = 1.3434  # rigid stress front, closed_form.rigid_stress_front("neumann", i=1)
ZETA = 0.5884  # soft front, closed_form.front_approximation(3, "neumann", i=1)
THETA_R = analysis.THETA0_RIGID_RAMP  # rigid injection pressure, 4 / (3 sqrt(pi))
THETA_S = analysis.THETA0_SOFT_RAMP  # soft injection pressure, 1.1443
K_N_MAX = 1e13  # Pa/m
P_START = 0.75  # d: WHP fitted from here (after the early pressurisation)
PERCENTILE, BIN_SIZE = 75, 50  # front envelope, as basel_crossover.py
BIN = 1 / 24  # d: hourly WHP medians
H_SOURCE = 370.0  # m, assumed line-source length (open-hole section)

HYDRAULIC = paths.DATA / "basel1_2006_digitized_WHP_and_rate.csv"
SIM_DIR = paths.results_dir("halfspace", "basel_joint_fit")

# %% data: days since injection start

hyd = pd.read_csv(HYDRAULIC, comment="#", parse_dates=["datetime"])
t_q = hyd["hours_since_injection_start"].to_numpy() / 24
q = hyd["flow_rate_Lpm"].to_numpy() / 60  # l/s
whp = hyd["whp_bar"].to_numpy()
is_injection = (hyd["phase"] == "injection").to_numpy()
i_peak = np.argmax(np.where(is_injection, q, 0))
RATE_CUT = t_q[i_peak:][q[i_peak:] < 0.90 * q[i_peak]].min()  # as basel_crossover.py

t_ev, r_ev = io.load("basel")  # s since injection start
t_ev = t_ev / DAY
before_cut = t_ev < RATE_CUT
t_env, r_env = detection.percentile_envelope(
    t_ev[before_cut], r_ev[before_cut], bin_size=BIN_SIZE, percentile=PERCENTILE
)
t_env, r_env = np.asarray(t_env), np.asarray(r_env)
t_front, x_front = t_env[t_env > 0] * DAY, r_env[t_env > 0]  # s, m

in_p = is_injection & (q > 0) & (t_q >= P_START) & (t_q < RATE_CUT)
binned = (
    pd.DataFrame({"bin": np.floor(t_q[in_p] / BIN).astype(int), "t": t_q[in_p], "p": whp[in_p]})
    .groupby("bin")
    .median()
)
t_p, p_obs = binned["t"].to_numpy() * DAY, binned["p"].to_numpy() * 1e5  # s, Pa

# injected ramp per unit length and wing, to express m as a fraction of it
m_Q = (t_q[t_q < RATE_CUT] @ q[t_q < RATE_CUT]) / (t_q[t_q < RATE_CUT] @ t_q[t_q < RATE_CUT])
m_injected = m_Q * 1e-3 / DAY / (2 * H_SOURCE)  # m^2/s^2

print(f"rate cut = {RATE_CUT:.2f} d; {len(t_front)} envelope points, {len(t_p)} WHP medians")

# %% analytical surrogate and joint fit


def surrogate(theta, t, kind):
    """Front (m) or WHP (Pa) of the surrogate; theta = (ln k_n, ln w_i, ln m, p0 in bar)."""
    log_kn, log_wi, log_m, p0 = theta
    k_n, w_i, m = np.exp(log_kn), np.exp(log_wi), np.exp(log_m)
    a = k_n / (12 * MU)
    D = a * w_i**3
    if kind == "front":
        return ETA * np.sqrt(D * t) + ZETA * (a * m**3) ** 0.2 * t**1.4
    p_r = THETA_R * k_n * m * t**1.5 / np.sqrt(D)
    p_s = THETA_S * k_n * (m**2 / a) ** 0.2 * t**0.6
    return p0 * 1e5 + 1 / (1 / p_r + 1 / p_s)


def residuals(theta):
    """Log residuals, each data set weighted equally whatever its size."""
    r_f = np.log(x_front) - np.log(surrogate(theta, t_front, "front"))
    r_p = np.log(p_obs) - np.log(surrogate(theta, t_p, "p"))
    return np.concatenate([r_f / np.sqrt(len(r_f)), r_p / np.sqrt(len(r_p))])


def rms(r):
    return np.sqrt(np.mean(r**2))


def report(theta, label):
    k_n, w_i, m = np.exp(theta[:3])
    a = k_n / (12 * MU)
    t_c = (a * w_i**5 / m**2) ** (1 / 3)
    r_f = np.log(x_front) - np.log(surrogate(theta, t_front, "front"))
    r_p = np.log(p_obs) - np.log(surrogate(theta, t_p, "p"))
    print(
        f"{label}: k_n = {k_n / 1e9:5.0f} GPa/m, w_i = {w_i * 1e6:.2f} um, m = {m:.3e} m^2/s^2 "
        f"(f = {m / m_injected:.1e}), p0 = {theta[3]:3.0f} bar, D = {a * w_i**3:.3f} m^2/s, "
        f"t_c = {t_c / DAY:.2f} d | rms front {rms(r_f):.3f}, WHP {rms(r_p):.3f}"
    )


# starting points from the front fit alone: D from a, a m^3 from b
a_fit, b_fit = math_utils.fit_power_sum(t_front / DAY, x_front, (1 / 2, 7 / 5), "weight")
D_fit = (a_fit / ETA) ** 2 / DAY
beta_fit = (b_fit * DAY**-1.4 / ZETA) ** 5  # = a m^3

lo = [np.log(1e9), np.log(1e-7), np.log(1e-18), 0.0]
hi = [np.log(K_N_MAX), np.log(1e-3), np.log(1e-8), 150.0]
best = None
for kn0 in (3e11, 1e12, 3e12, 0.9 * K_N_MAX):
    a0 = kn0 / (12 * MU)
    for p00 in (0.0, 50.0, 90.0):
        x0 = [np.log(kn0), np.log((D_fit / a0) ** (1 / 3)), np.log((beta_fit / a0) ** (1 / 3)), p00]
        res = least_squares(residuals, x0, bounds=(lo, hi))
        if best is None or res.cost < best.cost:
            best = res
report(best.x, "best fit      ")

# %% profile in k_n: best fit with k_n fixed

profile = {}
for k_n in (1e12, 2e12, 3e12, 5e12, 7e12, 1e13):
    res = least_squares(
        lambda th: residuals(np.r_[np.log(k_n), th]), best.x[1:], bounds=(lo[1:], hi[1:])
    )
    profile[k_n] = np.r_[np.log(k_n), res.x]
    report(profile[k_n], f"k_n fixed {k_n / 1e9:5.0f}")

# %% full 1D simulations of candidates from the profile (only missing files)

CANDIDATES = (3e12, 5e12, 1e13)

SIM_DIR.mkdir(parents=True, exist_ok=True)
for k_n in CANDIDATES:
    path = SIM_DIR / f"k_n-{k_n / 1e9:.0f}GPa.hdf5"
    if path.exists():
        continue
    _, w_i, m = np.exp(profile[k_n][:3])
    params = default_parameters("m_q", float(m))
    params.k_n, params.w_i, params.L = k_n, float(w_i), 2000.0
    params.Nx_p = params.Nx_sn = 2**12
    params.Nt = 1500
    t_c = physics.cubic_scales(params, pin="length").t_c
    run_simulation(params, path, duration=6 * DAY / t_c, first_step=1e-4 * DAY / t_c)

# %% score the simulations: front as is, pressure with p0 re-fitted

sims = {}
for k_n in CANDIDATES:
    run = io.read_halfspace(SIM_DIR / f"k_n-{k_n / 1e9:.0f}GPa.hdf5")
    front = analysis.analyze_front(run, stress_front=True)
    p_inj = analysis.analyze_p_inj(run)
    ok = front.t > 0
    r_f = np.log(x_front) - np.log(np.interp(t_front, front.t[ok], front.y[ok]))
    p_sim = np.interp(t_p, p_inj.t, p_inj.y)
    cost = lambda p0: np.mean((np.log(p_obs) - np.log(p_sim + p0 * 1e5)) ** 2)  # noqa: E731
    p0 = minimize_scalar(cost, bounds=(0, 200), method="bounded").x
    sims[k_n] = (front.t[ok], front.y[ok], p_inj.t, p_inj.y, p0)
    print(
        f"simulation k_n = {k_n / 1e9:5.0f} GPa/m: rms front {rms(r_f):.3f}, "
        f"WHP {np.sqrt(cost(p0)):.3f} (p0 = {p0:.0f} bar)"
    )

# %% figure: front and WHP against the simulations

CW, GR = 3.25, 1.618
fig = plt.figure(figsize=(2 * CW, CW / GR * 1.2), dpi=300, layout="constrained", clear=True, num=1)
ax_f, ax_p = fig.subplots(1, 2)

ax_f.scatter(t_ev, r_ev, s=1, color="0.85", rasterized=True, label="Events")
ax_f.plot(t_front / DAY, x_front, "ko", ms=2.5, label=rf"Envelope ({PERCENTILE}\%)")
show = is_injection & (q > 0)
ax_p.plot(t_q[show], whp[show], ".", ms=1, color="0.75", rasterized=True, label="WHP")
ax_p.plot(t_p / DAY, p_obs / 1e5, "k.", ms=2.5, label="Hourly median (fitted)")

for i, (k_n, (tf, xf, tp, pp, p0)) in enumerate(sims.items()):
    color = f"C{i}"
    ax_f.plot(tf / DAY, xf, color=color, lw=1.2, label=rf"$k_n = {k_n / 1e9:.0f}$ GPa/m")
    ax_p.plot(tp[tp > 0] / DAY, pp[tp > 0] / 1e5 + p0, color=color, lw=1.2,
              label=rf"$p_0 = {p0:.0f}$ bar")

ax_f.set(xscale="log", yscale="log", xlim=(0.1, 6), ylim=(20, 800),
         xlabel="Time since injection start (days)", ylabel="Distance (m)")
ax_p.set(xscale="log", yscale="log", xlim=(0.005, 6), ylim=(5, 500),
         xlabel="Time since injection start (days)", ylabel="Wellhead pressure (bar)")
ax_f.set_xticks([0.1, 0.3, 1, 3])
ax_f.set_yticks([30, 100, 300])
ax_p.set_yticks([10, 30, 100, 300])
for axis in (ax_f.xaxis, ax_f.yaxis, ax_p.xaxis, ax_p.yaxis):
    axis.set_major_formatter(mticker.FormatStrFormatter("%g"))
    axis.set_minor_formatter(mticker.NullFormatter())
ax_f.legend(loc="upper left", frameon=False, fontsize="x-small")
ax_p.legend(loc="upper left", frameon=False, fontsize="x-small")

fig.canvas.draw_idle()
plt.pause(0.01)

# %%

# plotting.save_figure(fig, "basel-joint-fit", ext="pdf")
