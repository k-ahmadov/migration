"""Basel 2006: fit the ramp model to the WHP with no (or a small) offset, front second.

``joint_fit.py`` weights the front envelope and the WHP equally and needs an
offset p0 ~ 85 bar. Here the WHP comes first: p0 is fixed at 0 or 20 bar
(P0_SET), and among the parameter sets that fit the WHP (almost) as well as
possible, the one with the smallest front misfit is kept. Both geometries:

  planar (line source, as ``joint_fit.py``): m per unit length and wing (m^2/s^2)
    front  ell = ETA sqrt(D t) + ZETA (a m^3)^(1/5) t^(7/5)
    WHP    p   = p0 + 1 / (1/p_r + 1/p_s),
           p_r = THETA_R k_n m t^(3/2) / sqrt(D),  p_s = THETA_S k_n (m^2/a)^(1/5) t^(3/5)
  radial (point source, as ``soultz/joint_fit.py``): m total volume rate (m^3/s^2)
    front  ell = ETA_SIM_R sqrt(D t) + ZETA_R a^(1/8) m_pq^(3/8) t^(7/8)
    WHP    log-corrected asymptotes at the well radius R_W, harmonic sum, times
           C_P_R = 0.82 (calibrated on the radial simulations), plus p0

with a = k_n / (12 mu), D = a w_i^3.

Volume budget: unconstrained, the WHP with p0 <= 20 bar asks for more fluid than
was injected (f = m / injected ramp ~ 2-3 radial, ~50 planar per unit length of a
370 m source). The radial m is therefore capped at F_MAX x the injected ramp; the
planar m is not (its f rests on the arbitrary source length H_SOURCE, and capped
at f = 1 the planar WHP misfit grows to ~0.8 at the k_n bound).

Method: residuals r = [r_WHP, W r_front] (log residuals, each set normalised by
its size), for front weights W in WEIGHTS (W -> 0: WHP alone, which leaves a
family of solutions; the front picks one). For each geometry and p0, the kept
set is the one with the smallest front rms whose WHP rms is within WHP_TOL of
the smallest WHP rms of the sweep. Those sets are then simulated in full
(``scripts/run_simulation.py``) and scored, with p0 kept fixed.

Data (as ``joint_fit.py``): t from the injection start, front = 75th-percentile
envelope (bins of 50 events) up to the rate cut, WHP = hourly medians from
P_START = 0.75 d (after the early pressurisation to ~110 bar at < 2 l/s, which
is not a ramp response) to the rate cut.

Result (rms of log residuals, full simulations, p0 fixed):

  planar p0 =  0: k_n = 1170 GPa/m, w_i = 0.9 um, t_* = 0.02 d   WHP 0.067, front 0.41
  planar p0 = 20: k_n = 1220 GPa/m, w_i = 2.3 um, t_* = 0.13 d   WHP 0.062, front 0.35
  radial p0 =  0: k_n = 5640 GPa/m, w_i = 3.7 um, t_* = 5.2 d    WHP 0.069, front 0.37
  radial p0 = 20: k_n = 7040 GPa/m, w_i = 4.4 um, t_* = 13 d     WHP 0.065, front 0.17

(joint_fit.py, p0 ~ 85 bar: WHP 0.05, front 0.16.) The planar WHP grows as
t^0.6 from 0.75 d, which the planar model gives only when soft from the start
(t_* << 1 d): the front is then t^1.4 throughout, too slow early and too fast
late, and m is ~50x the injected ramp per unit length of a 370 m source. The
radial model fits the WHP with the injected ramp itself (f = 1) because its
log-corrected crossover gives ~t^0.6 over the window; with p0 = 20 bar the
front also fits nearly as well as in joint_fit.py. Radial with p0 = 0 must
trade the front: going from W = 0.1 to 1 brings the front from 0.34 to 0.15
while the WHP rises from 0.068 to 0.10 (surrogate). The radial elastic solve
warns that its box is capped (R = 3.9 < 50 eps); the simulated stress front
stays within ~5-10% of the surrogate.
"""
import fracinj.plotting

import sys

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
from scipy.optimize import least_squares

from fracinj import analysis, detection, io, math_utils, paths, physics
from fracinj.solvers import closed_form

sys.path.insert(0, str(paths.ROOT / "scripts"))
from run_simulation import default_parameters, run_simulation  # pyright: ignore  # noqa: E402

DAY, MU = 86_400, 1e-3
P0_SET = (0, 20)  # bar, fixed offsets
WEIGHTS = (0.03, 0.05, 0.1, 0.2, 0.3, 0.5, 1.0)  # front weight relative to the WHP
WHP_TOL = 0.10  # kept set: WHP rms <= (1 + WHP_TOL) x the best WHP rms of the sweep
K_N_MAX = 1e13  # Pa/m
P_START = 0.75  # d
PERCENTILE, BIN_SIZE = 75, 50
BIN = 1 / 24  # d
H_SOURCE = 370.0  # m, planar line-source length (open-hole section, as joint_fit.py)
R_W = 0.108  # m, Basel-1 open-hole radius (8.5 in bit)
F_MAX = 1.0  # radial: effective ramp at most the injected one (planar: not capped, see above)

# planar constants (joint_fit.py)
ETA_P = closed_form.rigid_stress_front("neumann", i=1)  # 1.343
ZETA_P = closed_form.front_approximation(3, "neumann", i=1).zeta_front  # 0.588
THETA_R, THETA_S = analysis.THETA0_RIGID_RAMP, analysis.THETA0_SOFT_RAMP
# radial constants (soultz/joint_fit.py): simulated rigid front at 0.84 of closed form
ETA_R = 0.84 * closed_form.rigid_stress_front("neumann", i=1, geometry="radial")
ZETA_R = closed_form.front_approximation(3, "neumann", i=1, geometry="radial").zeta_front
C_SOFT = -0.795  # theta^4 ~ C - 4 ln zeta of the n=3 radial similarity solution
# simulated / surrogate radial injection pressure over the fit window (0.78-0.93,
# mean 0.80-0.84 for the first-pass sets, t_* ~ 5-12 d: the harmonic sum
# overestimates near the crossover); planar: 0.98, not corrected
C_P_R = 0.82

HYDRAULIC = paths.DATA / "basel1_2006_digitized_WHP_and_rate.csv"
SIM_DIR = paths.results_dir("halfspace", "basel_whp_first_fit")

# %% data: days since injection start

hyd = pd.read_csv(HYDRAULIC, comment="#", parse_dates=["datetime"])
t_q = hyd["hours_since_injection_start"].to_numpy() / 24
q = hyd["flow_rate_Lpm"].to_numpy() / 60  # l/s
whp = hyd["whp_bar"].to_numpy()
is_injection = (hyd["phase"] == "injection").to_numpy()
i_peak = np.argmax(np.where(is_injection, q, 0))
RATE_CUT = t_q[i_peak:][q[i_peak:] < 0.90 * q[i_peak]].min()

t_ev, r_ev = io.load("basel")  # s since injection start
t_ev = t_ev / DAY
t_env, r_env = detection.percentile_envelope(
    t_ev[t_ev < RATE_CUT], r_ev[t_ev < RATE_CUT], bin_size=BIN_SIZE, percentile=PERCENTILE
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

before = t_q < RATE_CUT
m_Q = (t_q[before] @ q[before]) / (t_q[before] @ t_q[before]) * 1e-3 / DAY**2  # m^3/s^2
M_INJECTED = {"planar": m_Q / (2 * H_SOURCE), "radial": m_Q}
print(f"rate cut = {RATE_CUT:.2f} d; {len(t_front)} envelope points, {len(t_p)} WHP medians")

# %% surrogates; theta = (ln k_n, ln w_i, ln m)


def front(geom, theta, t):
    k_n, w_i, m = np.exp(theta)
    a = k_n / (12 * MU)
    D = a * w_i**3
    if geom == "planar":
        return ETA_P * np.sqrt(D * t) + ZETA_P * (a * m**3) ** 0.2 * t**1.4
    return ETA_R * np.sqrt(D * t) + ZETA_R * a**0.125 * (m / (2 * np.pi)) ** 0.375 * t**0.875


def pressure(geom, theta, t, p0):
    """WHP (Pa) = p0 (bar) + harmonic sum of the rigid and soft asymptotes."""
    k_n, w_i, m = np.exp(theta)
    a = k_n / (12 * MU)
    D = a * w_i**3
    if geom == "planar":
        p_r = THETA_R * k_n * m * t**1.5 / np.sqrt(D)
        p_s = THETA_S * k_n * (m**2 / a) ** 0.2 * t**0.6
        return p0 * 1e5 + 1 / (1 / p_r + 1 / p_s)
    m_pq = m / (2 * np.pi)
    t_s = a * w_i**4 / m_pq
    s, rho = t / t_s, R_W / np.sqrt(D * t_s)
    p_r = s / 2 * (np.log(4 * s / rho**2) - np.euler_gamma - 1)
    bracket = 3.5 * np.log(s) - 4 * np.log(rho) + C_SOFT
    with np.errstate(divide="ignore", invalid="ignore"):
        p_s = np.where(bracket > 0, s**0.25 * np.abs(bracket) ** 0.25, np.inf)
        return p0 * 1e5 + C_P_R * k_n * w_i / (1 / p_r + 1 / p_s)


def misfits(geom, theta, p0):
    """(front, WHP) log residuals."""
    r_f = np.log(x_front) - np.log(front(geom, theta, t_front))
    with np.errstate(invalid="ignore", divide="ignore"):
        r_p = np.log(p_obs) - np.log(pressure(geom, theta, t_p, p0))
    return r_f, r_p


def rms(r):
    return np.sqrt(np.mean(r**2))


def residuals(theta, geom, p0, w):
    r_f, r_p = misfits(geom, theta, p0)
    if not np.all(np.isfinite(r_p)):
        return np.full(len(r_f) + len(r_p), 10.0)
    return np.concatenate([r_p / np.sqrt(len(r_p)), w * r_f / np.sqrt(len(r_f))])


LO = {"planar": [np.log(1e9), np.log(1e-7), np.log(1e-18)],
      "radial": [np.log(1e9), np.log(1e-7), np.log(1e-14)]}
HI = {"planar": [np.log(K_N_MAX), np.log(1e-3), np.log(1e-8)],
      "radial": [np.log(K_N_MAX), np.log(1e-3), np.log(F_MAX * M_INJECTED["radial"])]}


def starts(geom):
    """Starting points from the front fit alone, over a range of k_n."""
    if geom == "planar":
        exps, eta = (1 / 2, 7 / 5), ETA_P
    else:
        exps, eta = (1 / 2, 7 / 8), ETA_R
    A, B = math_utils.fit_power_sum(t_front / DAY, x_front, exps, "weight")
    D0 = (A / eta) ** 2 / DAY
    if geom == "planar":
        am3 = (B * DAY**-1.4 / ZETA_P) ** 5  # a m^3
    else:
        am3 = (2 * np.pi) ** 3 * (B * DAY**-0.875 / ZETA_R) ** 8  # a m^3
    for kn0 in (1e10, 1e11, 1e12, 3e12, 0.9 * K_N_MAX):
        a0 = kn0 / (12 * MU)
        x0 = [np.log(kn0), np.log((D0 / a0) ** (1 / 3)), np.log((am3 / a0) ** (1 / 3))]
        yield np.clip(x0, np.array(LO[geom]) + 1e-6, np.array(HI[geom]) - 1e-6)


def fit(geom, p0, w, extra=()):
    runs = [least_squares(residuals, x0, args=(geom, p0, w), bounds=(LO[geom], HI[geom]))
            for x0 in (*extra, *starts(geom))]
    return min(runs, key=lambda r: r.cost).x


def describe(geom, theta, p0):
    k_n, w_i, m = np.exp(theta)
    a = k_n / (12 * MU)
    if geom == "planar":
        t_s, unit = (a * w_i**5 / m**2) ** (1 / 3), "m^2/s^2"  # t_c of joint_fit.py
    else:
        t_s, unit = a * w_i**4 / (m / (2 * np.pi)), "m^3/s^2"
    r_f, r_p = misfits(geom, theta, p0)
    return (
        f"k_n = {k_n / 1e9:7.1f} GPa/m, w_i = {w_i * 1e6:6.2f} um, m = {m:.2e} {unit} "
        f"(f = {m / M_INJECTED[geom]:.1e}), D = {a * w_i**3:.3f} m^2/s, t_* = {t_s / DAY:7.2f} d"
        f" | rms WHP {rms(r_p):.3f}, front {rms(r_f):.3f}"
    )


# %% sweep the front weight and keep the best front among the near-best WHP fits

kept = {}
for geom in ("planar", "radial"):
    for p0 in P0_SET:
        print(f"\n{geom}, p0 = {p0} bar")
        sweep = {}
        for w in WEIGHTS:
            sweep[w] = fit(geom, p0, w, extra=list(sweep.values()))
            print(f"  W = {w:4.2f}: {describe(geom, sweep[w], p0)}")
        scores = {w: [rms(r) for r in misfits(geom, th, p0)] for w, th in sweep.items()}
        best_p = min(s[1] for s in scores.values())
        ok = [w for w, s in scores.items() if s[1] <= (1 + WHP_TOL) * best_p]
        w_kept = min(ok, key=lambda w: scores[w][0])
        kept[geom, p0] = sweep[w_kept]
        print(f"  kept W = {w_kept}: {describe(geom, kept[geom, p0], p0)}")

# %% full simulations of the kept sets (only missing files)

SIM_DIR.mkdir(parents=True, exist_ok=True)


def sim_path(geom, p0):
    return SIM_DIR / f"{geom}-p0-{p0}bar.hdf5"


for (geom, p0), theta in kept.items():
    path = sim_path(geom, p0)
    if path.exists():
        continue
    k_n, w_i, m = np.exp(theta)
    params = default_parameters("m_q", float(m), radial=geom == "radial")
    params.k_n, params.w_i = float(k_n), float(w_i)
    params.L = 2000.0
    params.Nx_p = params.Nx_sn = 2**12 if geom == "planar" else 2**11
    params.Nt = 1500
    if geom == "radial":
        params.dx_min = R_W * np.exp(2)  # source cell acts as a well of radius e^-2 dr
    t_c = physics.cubic_scales(params, pin="length").t_c
    print(f"simulating {path.name}")
    run_simulation(params, path, duration=6 * DAY / t_c, first_step=1e-4 * DAY / t_c)

# %% score the simulations with p0 fixed

sims = {}
for (geom, p0), theta in kept.items():
    run = io.read_halfspace(sim_path(geom, p0))
    fr, pi = analysis.analyze_front(run, stress_front=True), analysis.analyze_p_inj(run)
    ok = fr.t > 0
    r_f = np.log(x_front) - np.log(np.interp(t_front, fr.t[ok], fr.y[ok]))
    r_p = np.log(p_obs) - np.log(np.interp(t_p, pi.t, pi.y) + p0 * 1e5)
    sims[geom, p0] = (fr.t[ok], fr.y[ok], pi.t, pi.y)
    print(f"simulation {geom:6s} p0 = {p0:2d} bar: rms WHP {rms(r_p):.3f}, front {rms(r_f):.3f}")

# %% figure: front and WHP, surrogate (dashed) and simulation (solid)

CW, GR = 3.25, 1.618
fig = plt.figure(figsize=(2 * CW, 2 * CW / GR), dpi=200, layout="constrained", clear=True, num=1)
axes = fig.subplots(2, 2)
t_line = np.geomspace(0.01, RATE_CUT, 200) * DAY
show = is_injection & (q > 0)

for row, geom in enumerate(("planar", "radial")):
    ax_f, ax_p = axes[row]
    ax_f.scatter(t_ev, r_ev, s=1, color="0.85", rasterized=True)
    ax_f.plot(t_front / DAY, x_front, "ko", ms=2, label=rf"Envelope ({PERCENTILE}\%)")
    ax_p.plot(t_q[show], whp[show], ".", ms=1, color="0.75", rasterized=True)
    ax_p.plot(t_p / DAY, p_obs / 1e5, "k.", ms=2.5, label="Hourly median (fitted)")
    for i, p0 in enumerate(P0_SET):
        color, theta = f"C{i}", kept[geom, p0]
        tf, xf, tp, pp = sims[geom, p0]
        ax_f.plot(tf / DAY, xf, color=color, lw=1.2, label=rf"$p_0 = {p0}$ bar")
        ax_f.plot(t_line / DAY, front(geom, theta, t_line), color=color, lw=0.8, ls="--")
        ax_p.plot(tp[tp > 0] / DAY, pp[tp > 0] / 1e5 + p0, color=color, lw=1.2,
                  label=rf"$p_0 = {p0}$ bar")
        ax_p.plot(t_line / DAY, pressure(geom, theta, t_line, p0) / 1e5, color=color, lw=0.8,
                  ls="--")
    ax_f.set(xscale="log", yscale="log", xlim=(0.1, 6), ylim=(20, 1000),
             ylabel="Distance (m)", title=f"{geom}: front")
    ax_p.set(xscale="log", yscale="log", xlim=(0.05, 6), ylim=(10, 500),
             ylabel="Wellhead pressure (bar)", title=f"{geom}: WHP")
    ax_f.set_xticks([0.1, 0.3, 1, 3])
    ax_f.set_yticks([30, 100, 300, 1000])
    ax_p.set_xticks([0.1, 0.3, 1, 3])
    ax_p.set_yticks([10, 30, 100, 300])
    for ax in (ax_f, ax_p):
        for axis in (ax.xaxis, ax.yaxis):
            axis.set_major_formatter(mticker.FormatStrFormatter("%g"))
            axis.set_minor_formatter(mticker.NullFormatter())
        ax.legend(loc="upper left", frameon=False, fontsize="x-small")
for ax in axes[1]:
    ax.set_xlabel("Time since injection start (days)")

fig.canvas.draw_idle()
plt.pause(0.01)

# %%
fracinj.plotting.copy_figure(fig)
