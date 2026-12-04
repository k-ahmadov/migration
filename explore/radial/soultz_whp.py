"""Soultz 1993 wellhead pressure vs the radial ramp model: a rough check.

The radial ramp model predicts an injection pressure growing as

    rigid (t << t_*):  p ~ t       (times a log factor, local slope ~1.0)
    soft  (t >> t_*):  p ~ t^(1/4) (times a log factor, local slope ~0.3)

(see ``front_dimensionless.py``). Here the wellhead pressure (WHP) is fitted
with a power law in an early and a late window chosen from the WHP itself, with
time counted from the start of injection (first rate above 0.05 l/s,
1993-09-01 13:08 local); the t_* found from the seismicity front
(``soultz_crossover.py``: 9.46 d since the first event, fitted with t = 0 at
the first event) is only shown for reference, shifted to this origin.

Caveats, not modelled: WHP is not the downhole overpressure (friction losses
grow with rate, so the downhole pressure grows even more slowly); the rate is a
staircase, not a ramp, so each step adds a fast pressure jump; the early slope
depends on the chosen injection start; brief stops are not removed (only
samples with zero rate are dropped), so the pressure dips at stops enter the fits.
"""

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
from scipy.optimize import nnls

from fracinj import paths, plotting  # noqa: F401

HYDRAULIC = (
    paths.DATA / "SSFS1993-Hydraulic" / "SSFS1993-Hydraulic_september"
    / "SSFS1993-Hydraulic_september.csv"
)
CATALOGUE_T0 = pd.Timestamp("1993-09-02 16:19:11.72")  # first event, local time
Q_START = 0.05  # l/s: injection starts when the rate first exceeds this
T_STAR_FIRST_EVENT = 9.46  # days since the first event, from soultz_crossover.py
T_SOFT = 1.3  # days since injection start: WHP growth slows down (soft-like) from here

# %% data: time since injection start, drop shut-in and zero-rate samples

hyd = pd.read_csv(HYDRAULIC, sep=";", parse_dates=["datetime"])
q = hyd["q_in_comb_max (l/s)"].to_numpy()
whp = hyd["p_wellhead (bar)"].to_numpy()
injection_start = hyd["datetime"][q > Q_START].iloc[0]
t = (hyd["datetime"] - injection_start).dt.total_seconds().to_numpy() / 86_400
T_FIRST = (CATALOGUE_T0 - injection_start).total_seconds() / 86_400  # ~1.13 d
SHUT_IN = 15.14 + T_FIRST  # days since injection start
T_STAR_SEISMIC = T_STAR_FIRST_EVENT + T_FIRST  # days since injection start

injecting = (t > 0) & (t < SHUT_IN) & (q > Q_START) & (whp > 1)

print(f"injection start = {injection_start:%Y-%m-%d %H:%M} local "
      f"({T_FIRST:.2f} d before the first event)")
print(f"shut-in = {SHUT_IN:.2f} d, seismic t_* = {T_STAR_SEISMIC:.2f} d since start")

# %% power-law fits before and after T_SOFT (where the slow WHP growth starts);
# the seismic t_* is only shown for reference

windows = {"early": (t > 0) & (t < T_SOFT), "late": (t >= T_SOFT)}
fits = {}
for name, window in windows.items():
    m = injecting & window
    slope, log_pref = np.polyfit(np.log(t[m]), np.log(whp[m]), 1)
    fits[name] = (slope, np.exp(log_pref), t[m].min(), t[m].max())
    print(f"{name:>5}: WHP ~ t^{slope:.2f}   ({t[m].min():.1f}-{t[m].max():.1f} d since start)")

# %% figure

CW, GR = 3.25, 1.618
fig = plt.figure(figsize=(CW, 1.5 * CW / GR), dpi=300, layout="constrained",
                 clear=True, num=1)
ax_q, ax = fig.subplots(2, 1, sharex=True, height_ratios=(1, 3))

ax_q.plot(t[t > 0], q[t > 0], color="k", lw=0.8)
ax_q.set(ylabel="$Q$ (l/s)", ylim=(0, 45))

ax.plot(t[injecting], whp[injecting], ".", ms=1.5, color="0.6", rasterized=True,
        label="WHP")
# model slopes for comparison, anchored to the (not drawn) fits at the window
# midpoints; the fitted exponents are printed above
REF = {"color": "r", "ls": (0, (4, 2)), "lw": 1.2}
for name, model_slope, text in [("early", 1.0, r"$t^{1}$"), ("late", 0.25, r"$t^{1/4}$")]:
    slope, pref, t0, t1 = fits[name]
    tm = np.sqrt(t0 * t1)
    tt = np.geomspace(t0, t1, 50)
    ax.plot(tt, pref * tm**slope * (tt / tm) ** model_slope, **REF,
            label="Radial model" if name == "early" else None)
    ax.annotate(text, (t1, pref * tm**slope * (t1 / tm) ** model_slope),
                xytext=(-10, 10), textcoords="offset points", ha="left", va="center",
                color="r")

ax.axvline(T_STAR_SEISMIC, color="0.1", ls="--", lw=0.8)
ax.annotate(rf"$t_* = {T_STAR_SEISMIC:.2f}$ d", (T_STAR_SEISMIC, 35), xytext=(-3, 0),
            textcoords="offset points", color="0.1", ha="right", backgroundcolor="1")

ax.set(xscale="log", yscale="log", xlim=(0.2, 20), ylim=(7, 130),
       xlabel="Time since injection start (days)", ylabel="Wellhead pressure (bar)")
ax.set_xticks([0.15, 0.5, 1, 2, 5, 10, 20])
ax.set_yticks([50, 80, 120])
for axis in (ax.xaxis, ax.yaxis):
    axis.set_major_formatter(mticker.FormatStrFormatter("%g"))
    axis.set_minor_formatter(mticker.NullFormatter())
ax.legend(loc="lower right", frameon=False, fontsize="small")

fig.canvas.draw_idle()
plt.pause(0.01)
# %%

# plotting.save_figure(fig, "soultz-whp", ext="pdf")

# %% harmonic-sum fit: 1/p = 1/(A t) + 1/(B t^(1/4))
#
# The radial ramp model's injection pressure follows the smaller of its rigid
# (~t) and soft (~t^(1/4)) branches; the harmonic sum of the two pure power
# laws (log factors absorbed into A, B) describes both and the transition
# (``explore/radial/pressure_inj.py``). 1/p is linear in (1/A, 1/B), so they are
# fitted by non-negative least squares on the relative misfit sum (1 - p model)^2
# (unique solution, no starting guess), as the front in ``soultz_crossover.py``.
#
# Same time origin as the front fit (first event) so the crossover times can be
# compared; only the ramp is fitted (up to RAMP_END, not the ~3 days at
# constant rate before shut-in). WHP is averaged in hourly medians so that long
# steps with many samples do not dominate. WHP is not the downhole overpressure
# (friction losses ~ Q^2 lower it late), which flattens the late branch and
# biases the crossover early.

ALPHA_P, BETA_P = 1.0, 0.25  # rigid and soft pressure exponents (radial ramp)
RAMP_END_FIRST_EVENT = 12.05  # days since the first event (soultz_crossover.py)
BIN = 1 / 24  # days: hourly medians


def fit_harmonic(t, p, alpha=ALPHA_P, beta=BETA_P):
    """A, B >= 0 of 1/p = 1/(A t^alpha) + 1/(B t^beta), relative misfit.

    A (or B) is inf when NNLS puts that branch's 1/A (1/B) at zero, i.e. the
    data show no sign of it.
    """
    design = np.column_stack([t**-alpha, t**-beta]) * p[:, None]
    (c1, c2), _ = nnls(design, np.ones_like(p))
    with np.errstate(divide="ignore"):
        return 1 / c1, 1 / c2


def harmonic(t, A, B, alpha=ALPHA_P, beta=BETA_P):
    return 1 / (1 / (A * t**alpha) + 1 / (B * t**beta))


# time origin of the fit, in days since injection start (T_FIRST: first event)
T_ORIGIN = T_FIRST
T_ORIGIN = 0.1
t_fe = t - T_ORIGIN  # days since the origin
RAMP_END_O = RAMP_END_FIRST_EVENT + T_FIRST - T_ORIGIN  # end of the ramp
T_STAR_O = T_STAR_FIRST_EVENT + T_FIRST - T_ORIGIN  # front t_*
ORIGIN_LABEL = (
    "first event" if T_ORIGIN == T_FIRST
    else f"{T_ORIGIN:g} d after injection start"
)
in_ramp = injecting & (t_fe > 0) & (t_fe < RAMP_END_O)
bins = np.floor(t_fe[in_ramp] / BIN).astype(int)
binned = pd.DataFrame({"bin": bins, "t": t_fe[in_ramp], "p": whp[in_ramp]})
binned = binned.groupby("bin").median()
t_h, p_h = binned["t"].to_numpy(), binned["p"].to_numpy()

A_p, B_p = fit_harmonic(t_h, p_h)
t_x_p = (B_p / A_p) ** (1 / (ALPHA_P - BETA_P))  # the branches cross
resid_p = np.log(p_h) - np.log(harmonic(t_h, A_p, B_p))
print(f"WHP = 1 / (1/({A_p:.3g} t) + 1/({B_p:.3g} t^1/4)) bar, t in days since {ORIGIN_LABEL}")
print(f"branches cross at t_x = {t_x_p:.2f} d (front t_* = {T_STAR_O:.2f} d)")
print(f"rms misfit (log) = {np.sqrt(np.mean(resid_p**2)):.3f}, {len(t_h)} hourly medians")
# Result: NNLS gives 1/A = 0 (A = inf, t_x = 0): after the first event the WHP
# shows no rigid (~t) branch, only the soft one. The WHP reaches ~45 bar at
# ~0.15 l/s already ~0.7 d before the first event and then grows only to ~100
# bar while the rate rises ~250x; a ramp model starting from zero overpressure
# can only follow this with its soft branch. Counting t from the injection
# start instead gives t_x ~ 0.03 d: the same conclusion.

# %% figure: WHP with the harmonic fit and its branches

t_line = np.geomspace(t_h[0], RAMP_END_O, 200)

fig_h = plt.figure(figsize=(CW, 1.5 * CW / GR), dpi=300, layout="constrained",
                   clear=True, num=2)
ax_qh, ax_h = fig_h.subplots(2, 1, sharex=True, height_ratios=(1, 3))

ax_qh.plot(t_fe[t_fe > 0], q[t_fe > 0], color="k", lw=0.8)
ax_qh.set(ylabel="$Q$ (l/s)", ylim=(0, 45))

ax_h.plot(t_fe[injecting & (t_fe > 0)], whp[injecting & (t_fe > 0)], ".", ms=1,
          color="0.75", rasterized=True, label="WHP")
ax_h.plot(t_h, p_h, ".", ms=2.5, color="k", label="Hourly median (fitted)")
ax_h.plot(t_line, harmonic(t_line, A_p, B_p), color="C0", lw=1.5,
          label=r"$1/p = 1/(A t) + 1/(B t^{1/4})$")
if np.isfinite(A_p):
    ax_h.plot(t_line, A_p * t_line, color="tab:gray", ls=":", lw=1.2, label=r"$A t$")
ax_h.plot(t_line, B_p * t_line**BETA_P, color="tab:gray", ls="--", lw=1.2,
          label=r"$B t^{1/4}$")
ax_h.axvline(T_STAR_O, color="0.1", ls="--", lw=0.8)
ax_h.annotate(rf"front $t_* = {T_STAR_O:.2f}$ d", (T_STAR_O, 12),
              xytext=(-3, 0), textcoords="offset points", color="0.1", ha="right",
              backgroundcolor="1", fontsize="x-small")

ax_h.set(xscale="log", yscale="log", xlim=(0.02, 20), ylim=(10, 150),
         xlabel=f"Time since {ORIGIN_LABEL} (days)", ylabel="Wellhead pressure (bar)")
for axis in (ax_h.xaxis, ax_h.yaxis):
    axis.set_major_formatter(mticker.FormatStrFormatter("%g"))
ax_h.legend(loc="upper left", frameon=False, fontsize="x-small")

fig_h.canvas.draw_idle()
plt.pause(0.01)

# %%

# plotting.save_figure(fig_h, "soultz-whp-harmonic", ext="pdf")
