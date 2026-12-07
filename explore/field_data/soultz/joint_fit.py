"""Joint fit of the radial ramp model to the Soultz 1993 front envelope and wellhead pressure.

Radial counterpart of ``explore/field_data/basel/joint_fit.py``. Unknowns: the
normal stiffness k_n, the initial aperture w_i, the effective ramp slope m (total
volume rate, m^3/s^2: only part of the injected rate drives the fracture) and,
only if needed, a pressure offset p0. With a = k_n / (12 mu), D = a w_i^3,
m_pq = m / (2 pi), t_* = a w_i^4 / m_pq, x_* = sqrt(D t_*) and rho = R_W / x_*,
the analytical surrogate is

    front:     ell = ETA_SIM sqrt(D t) + ZETA a^(1/8) m_pq^(3/8) t^(7/8)
    pressure:  p = p0 + k_n w_i / (1/p_r + 1/p_s),    s = t / t_*,
               p_r = (s/2) [ln(4 s / rho^2) - gamma - 1],
               p_s = s^(1/4) [(7/2) ln s - 4 ln rho + C]^(1/4)

(log-corrected asymptotes at the well, ``explore/radial/pressure_inj.py``).
ETA_SIM = 0.84 x 1.610: in the radial simulations (this sweep and
``results/halfspace/radial/ramp_sweep``) the rigid stress front runs at 0.84 of
the closed-form prefactor ``closed_form.rigid_stress_front``, so the surrogate
uses the simulator's value; with it the surrogate front is within ~5% of the
simulated one.

Data: time from the first event (as ``crossover.py``), which leaves the
pulse test (-0.94 d) and the ~0.15 l/s injection before it out; only the ramp is
fitted up to shut-in (FIT_END = 15.14 d; the rate is held at ~37 l/s over the
last 3 days, close to the ramp m_Q t fitted up to shut-in), front = 90th-percentile envelope (bins of 50
events), WHP = hourly medians of samples with injection (q > 0.05 l/s).

Steps:
  1. fit without offset (p0 = 0);
  2. scan p0 (best fit for each fixed p0): the fit improves steadily with p0;
  3. full radial simulations (source cell sized to act as a well of radius R_W)
     of the p0 = 0, 55 and 70 bar sets, with p0 re-fitted to each simulated
     pressure, and scored.

Result (up to shut-in): without an offset the model misses both data sets. The
lowest defensible offset is ~64 bar: profiling the simulated misfit in p0, the
lowest p0 with Delta chi^2 <= 3.84 (95 %, one parameter) to the best fit, with
sigma = best-fit rms per data set and an effective number of points
N (1 - r) / (1 + r) from the lag-1 autocorrelation r of the residuals. It is the
p0 = 55 bar scan set (k_n ~ 110 GPa/m, w_i ~ 17 um, f ~ 5e-4 of the injected
ramp) simulated with p0 = 64 bar (rms front 0.14, WHP 0.04). Offsets of
~60 bar or less are rejected.
"""

import sys

import numpy as np
import pandas as pd
from scipy.optimize import least_squares, minimize_scalar

from fracinj import analysis, detection, io, math_utils, paths, physics
from fracinj.solvers import closed_form

sys.path.insert(0, str(paths.ROOT / "scripts"))
from run_simulation import default_parameters, run_simulation  # pyright: ignore  # noqa: E402

DAY, MU = 86_400, 1e-3
ETA_SIM = 0.84 * closed_form.rigid_stress_front("neumann", i=1, geometry="radial")
ZETA = closed_form.front_approximation(3, "neumann", i=1, geometry="radial").zeta_front
C_SOFT = -0.795  # theta^4 ~ C - 4 ln zeta of the n=3 radial similarity solution
R_W = 0.08  # m, GPK1 open-hole radius (assumed)
FIT_END = 15.14  # d since the first event: shut-in
PERCENTILE, BIN_SIZE = 90, 50
BIN = 1 / 24  # d: hourly WHP medians
Q_MIN = 0.05  # l/s: samples with injection
M_INJECTED = 2.62e-3 / DAY  # m^3/s^2, ramp slope of the injected rate (crossover.py)
K_N_MAX = 1e13
P0_SCAN = (0, 10, 20, 30, 40, 50, 60, 70)
SIMULATED = (0, 55, 70)  # p0 of the scan sets simulated

HYDRAULIC = (
    paths.DATA / "SSFS1993-Hydraulic" / "SSFS1993-Hydraulic_september"
    / "SSFS1993-Hydraulic_september.csv"
)
CATALOGUE_T0 = pd.Timestamp("1993-09-02 16:19:11.72")  # first event, local time
SIM_DIR = paths.results_dir("halfspace", "radial", "soultz_joint_fit_shut_in")

# %% data: days since the first event

hyd = pd.read_csv(HYDRAULIC, sep=";", parse_dates=["datetime"])
q = hyd["q_in_comb_max (l/s)"].to_numpy()
whp = hyd["p_wellhead (bar)"].to_numpy()
t_q = (hyd["datetime"] - CATALOGUE_T0).dt.total_seconds().to_numpy() / DAY

t_ev, r_ev = io.load("soultz")  # s since the first event
t_ev = t_ev / DAY
ramp_ev = (t_ev > 0) & (t_ev < FIT_END)
t_env, r_env = detection.percentile_envelope(
    t_ev[ramp_ev], r_ev[ramp_ev], bin_size=BIN_SIZE, percentile=PERCENTILE
)
t_env, r_env = np.asarray(t_env), np.asarray(r_env)
t_front, x_front = t_env[t_env > 0] * DAY, r_env[t_env > 0]  # s, m

in_p = (t_q > 0) & (t_q < FIT_END) & (q > Q_MIN) & (whp > 1)
binned = (
    pd.DataFrame({"bin": np.floor(t_q[in_p] / BIN).astype(int), "t": t_q[in_p], "p": whp[in_p]})
    .groupby("bin")
    .median()
)
t_p, p_obs = binned["t"].to_numpy() * DAY, binned["p"].to_numpy() * 1e5  # s, Pa
print(f"{len(t_front)} envelope points, {len(t_p)} WHP medians (0-{FIT_END} d)")

# %% surrogate


def scales(k_n, w_i, m):
    """(a, D, m_pq, t_*, x_*) of the radial ramp."""
    a = k_n / (12 * MU)
    D = a * w_i**3
    m_pq = m / (2 * np.pi)
    t_s = a * w_i**4 / m_pq
    return a, D, m_pq, t_s, np.sqrt(D * t_s)


def front(theta, t):
    """Sum of front asymptotes (m); theta = (ln k_n, ln w_i, ln m[, p0 in bar])."""
    a, D, m_pq, _, _ = scales(*np.exp(theta[:3]))
    return ETA_SIM * np.sqrt(D * t) + ZETA * a**0.125 * m_pq**0.375 * t**0.875


def pressure(theta, t):
    """p0 + harmonic sum of the log-corrected pressure asymptotes at R_W (Pa)."""
    k_n, w_i, m = np.exp(theta[:3])
    _, _, _, t_s, x_s = scales(k_n, w_i, m)
    p0 = theta[3] if len(theta) > 3 else 0.0
    s, rho = t / t_s, R_W / x_s
    p_r = s / 2 * (np.log(4 * s / rho**2) - np.euler_gamma - 1)
    bracket = 3.5 * np.log(s) - 4 * np.log(rho) + C_SOFT
    with np.errstate(divide="ignore", invalid="ignore"):
        # soft branch undefined (bracket < 0): rigid branch alone
        p_s = np.where(bracket > 0, s**0.25 * np.abs(bracket) ** 0.25, np.inf)
        return p0 * 1e5 + k_n * w_i / (1 / p_r + 1 / p_s)


def residuals(theta):
    """Log residuals, each data set weighted equally whatever its size."""
    p_m = pressure(theta, t_p)
    if not np.all(np.isfinite(p_m) & (p_m > 0)):
        return np.full(len(t_front) + len(t_p), 10.0)
    r_f = np.log(x_front) - np.log(front(theta, t_front))
    r_p = np.log(p_obs) - np.log(p_m)
    return np.concatenate([r_f / np.sqrt(len(r_f)), r_p / np.sqrt(len(r_p))])


def rms(r):
    return np.sqrt(np.mean(r**2))


def report(theta, label):
    k_n, w_i, m = np.exp(theta[:3])
    _, D, _, t_s, _ = scales(k_n, w_i, m)
    r_f = np.log(x_front) - np.log(front(theta, t_front))
    r_p = np.log(p_obs) - np.log(pressure(theta, t_p))
    print(
        f"{label}: k_n = {k_n / 1e9:5.0f} GPa/m, w_i = {w_i * 1e6:5.2f} um, m = {m:.2e} m^3/s^2 "
        f"(f = {m / M_INJECTED:.1e}), D = {D:.3f} m^2/s, t_* = {t_s / DAY:6.2f} d | "
        f"rms front {rms(r_f):.3f}, WHP {rms(r_p):.3f}"
    )


# starting points from the front fit alone: D from a, a m_pq^3 from b
a_fit, b_fit = math_utils.fit_power_sum(t_front / DAY, x_front, (1 / 2, 7 / 8), "weight")
D_fit = (a_fit / ETA_SIM) ** 2 / DAY
beta_fit = (b_fit * DAY**-0.875 / ZETA) ** 8  # = a m_pq^3
LO = np.array([np.log(1e9), np.log(1e-7), np.log(1e-14)])
HI = np.array([np.log(K_N_MAX), np.log(1e-3), np.log(1e-6)])


def fit(p0, extra_starts=()):
    """Best (ln k_n, ln w_i, ln m) for a fixed offset p0 (bar), from several starts."""
    starts = list(extra_starts)
    for kn0 in (1e10, 1e11, 1e12, 0.9 * K_N_MAX):
        a0 = kn0 / (12 * MU)
        x0 = [np.log(kn0), np.log((D_fit / a0) ** (1 / 3)),
              np.log(2 * np.pi * (beta_fit / a0) ** (1 / 3))]
        starts.append(np.clip(x0, LO + 1e-6, HI - 1e-6))
    best = min(
        (least_squares(lambda th: residuals(np.r_[th, p0]), x0, bounds=(LO, HI)) for x0 in starts),
        key=lambda r: r.cost,
    )
    return np.r_[best.x, p0]


# %% 1. no offset, 2. scan of the offset

scan = {}
for p0 in P0_SCAN:
    scan[p0] = fit(p0, [scan[p][:3] for p in scan])
    report(scan[p0], f"p0 = {p0:3d} bar")

# %% 3. radial simulations of selected scan sets (only missing files)

SIM_DIR.mkdir(parents=True, exist_ok=True)
for p0 in SIMULATED:
    path = SIM_DIR / f"scan-p0-{p0}bar.hdf5"
    if path.exists():
        continue
    k_n, w_i, m = np.exp(scan[p0][:3])
    params = default_parameters("m_q", float(m), radial=True)
    params.k_n, params.w_i, params.L = float(k_n), float(w_i), 3000.0
    params.dx_min = R_W * np.exp(2)  # the source cell acts as a well of radius r_w = e^-2 dr
    params.Nx_p = params.Nx_sn = 2**11
    params.Nt = 1500
    t_c = physics.cubic_scales(params, pin="length").t_c
    run_simulation(params, path, duration=16 * DAY / t_c, first_step=1e-4 * DAY / t_c)

# %% score the simulations: front as is, pressure with p0 re-fitted

for p0 in SIMULATED:
    run = io.read_halfspace(SIM_DIR / f"scan-p0-{p0}bar.hdf5")
    fr, pi = analysis.analyze_front(run, stress_front=True), analysis.analyze_p_inj(run)
    ok = fr.t > 0
    r_f = np.log(x_front) - np.log(np.interp(t_front, fr.t[ok], fr.y[ok]))
    dp = np.interp(t_p, pi.t, pi.y)
    cost = lambda c: np.mean((np.log(p_obs) - np.log(dp + c * 1e5)) ** 2)  # noqa: E731
    best_p0 = minimize_scalar(cost, bounds=(0, 120), method="bounded").x
    print(
        f"simulation of the p0 = {p0} bar set: rms front {rms(r_f):.3f}, "
        f"WHP {np.sqrt(cost(best_p0)):.3f} with p0 = {best_p0:.0f} bar"
    )
