import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import nnls

from fracinj import analysis
from fracinj.types import Parameters

plt.rcParams["font.size"] = 7

# %%
RATE_CUT_FRACTION = 0.8
FIT_AFTER_DAYS = 0.8
# a suspected time when wellbore storage effects finish
WELLBORE_STORAGE_EFFECT_TIME = 0.2
# there was a drop in injection rate around this time, does not exist in the digitized data, but mentioned in the papers (Haring, 2008; Ortiz)
SHUT_IN_1 = 0.75
# Binning hydraulic data per
BIN_HYD = 1 / 24

ALPHA_P, BETA_P = 3 / 2, 3 / 5  # rigid and soft pressure exponents (1D ramp)
THETA0, PHI0 = 1.1443, (4 / (3 * np.sqrt(np.pi)))
# T_X is time when the asymptotes cross (harmonic sum) and T_STAR is the crossover time
T_X_OVER_T_STAR_P = (THETA0 / PHI0) ** (1 / (ALPHA_P - BETA_P))
H_SOURCE = 371.0  # open hole section length in meters given by Haring et al. 2008
MU = 1e-3
# %%

hyd_data = pd.read_csv(
    "/home/kahmadov/phd/migration/data/basel1_2006_digitized_WHP_and_rate.csv",
    comment="#",
    parse_dates=["datetime"],
)

# %%
t_hyd_full = hyd_data["hours_since_injection_start"].to_numpy() / 24  # days
q_full = hyd_data["flow_rate_Lpm"].to_numpy() / 60  # l / s
whp_full = hyd_data["whp_bar"].to_numpy()

injection_flag = hyd_data["phase"] == "injection"
i_peak = np.argmax(q_full)
t_rate_cut = t_hyd_full[i_peak:][
    q_full[i_peak:] < RATE_CUT_FRACTION * q_full[i_peak]
].min()

before_shut_in = t_hyd_full < t_rate_cut

t = t_hyd_full[before_shut_in]
q = q_full[before_shut_in]
whp = whp_full[before_shut_in]

# linear least squares fit to find the injection ramp
m_Q = (t @ q) / (t @ t)  # ramp through 0

# due to quasi-linear increase in time (maybe wellbore storage effect) and a short shut-in phase
# not captured by the digitized data, I fit only data after 0.8 days or a given value of the constant FIT_AFTER_DAYS
fitting = t > FIT_AFTER_DAYS
wellbore_storage = t < WELLBORE_STORAGE_EFFECT_TIME

(m, c), cov = np.polyfit(
    np.log(t[wellbore_storage]), np.log(whp[wellbore_storage]), 1, cov=True
)
print(f"m = {m:.3f} ± {np.sqrt(cov[0, 0]):.2g}")  # not exactly 1, slope ~ 0.7

# log fit
m_wellbore_storage = np.exp(
    (np.log(whp[wellbore_storage]) - np.log(t[wellbore_storage])).mean()
)

m_wellbore_storage_linear_fit = (t[wellbore_storage] @ whp[wellbore_storage]) / (
    t[wellbore_storage] @ t[wellbore_storage]
)

binning = (
    pd.DataFrame(
        {
            "bin": np.floor(t[fitting] / BIN_HYD).astype(int),
            "t": t[fitting],
            "whp": whp[fitting],
        }
    )
    .groupby("bin")
    .median()
)
t_fitting, whp_fitting = binning["t"].to_numpy(), binning["whp"].to_numpy()


def fit_harmonic(t, p, alpha=ALPHA_P, beta=BETA_P):
    "relative least squares fit"
    A = np.column_stack([t**-alpha, t**-beta]) * p[:, None]
    (over_a, over_b), _ = nnls(A, np.ones_like(p))
    with np.errstate(divide="ignore"):
        a, b = np.divide(1.0, [over_a, over_b])
    return a, b


def harmonic(t, a, b, alpha=ALPHA_P, beta=BETA_P):
    return 1 / (1 / (a * t**alpha) + 1 / (b * t**beta))


a, b = fit_harmonic(t_fitting, whp_fitting)

whp_fit = harmonic(t[fitting], a, b)
# %%

CW, GR = 3.25, 1.618
fig = plt.figure(
    figsize=(CW, 1.5 * CW / GR), dpi=300, layout="constrained", clear=True, num=1
)
ax_q, ax = fig.subplots(2, 1, height_ratios=(1, 3), sharex=True)
ax.plot(t, whp, ".", color="0.5", ms=2)
ax_q.plot(t, q, "k")
ax_q.plot(
    t, m_Q * t, "-", label=r"$m_{\mathrm{Q}} t,\ m_{\mathrm{Q}}=$" f" {m_Q:.1f} l/s/day"
)
ax.plot(t_fitting, whp_fitting, ".", color="0", ms=2, label="Hourly median (fitted)")
ax.plot(t[wellbore_storage], m_wellbore_storage * t[wellbore_storage], "k--")

ax.annotate(
    r"$\propto t^1$",
    (
        WELLBORE_STORAGE_EFFECT_TIME / 4,
        whp[np.searchsorted(t, WELLBORE_STORAGE_EFFECT_TIME / 4)],
    ),
    va="bottom",
    ha="left",
    textcoords="offset points",
    xytext=(0, -20),
)
ax.annotate(
    "wellbore\n storage?",
    (
        WELLBORE_STORAGE_EFFECT_TIME / 4,
        whp[np.searchsorted(t, WELLBORE_STORAGE_EFFECT_TIME / 4)],
    ),
    va="bottom",
    ha="left",
    textcoords="offset points",
    xytext=(0, -35),
)

ax.plot(
    t[fitting],
    whp_fit,
    lw=1.5,
    label=r"$1 / \left( \frac{1}{a t^{3/2}} + \frac{1}{b t^{3/5}} \right)$",
)
ax.plot(
    t[fitting],
    b * t[fitting] ** (3 / 5),
    ls=":",
    color="C1",
    lw=1.5,
    label=r"$b t^{3/5}$",
)
ax.annotate(
    r"$\propto t^{3/5}$",
    (
        np.exp(np.mean(np.log(t_fitting))),
        whp[np.searchsorted(t, np.exp(np.mean(np.log(t_fitting))))],
    ),
    textcoords="offset points",
    xytext=(0, -15),
)

ax_q.axvspan(SHUT_IN_1 - 0.02, SHUT_IN_1 + 0.02, color="0.7")
ax.axvspan(SHUT_IN_1 - 0.02, SHUT_IN_1 + 0.02, color="0.7")
ax.annotate(
    "Shut-in",
    (
        SHUT_IN_1,
        0.3,
    ),
    va="bottom",
    ha="left",
    xycoords=ax.get_xaxis_transform(),
    textcoords="offset points",
    xytext=(2, 0),
)

ax.annotate(
    "Dilation?",
    (
        (WELLBORE_STORAGE_EFFECT_TIME + SHUT_IN_1) / 2,
        whp[np.searchsorted(t, (WELLBORE_STORAGE_EFFECT_TIME + SHUT_IN_1) / 2)],
    ),
    ha="right",
    textcoords="offset points",
    xytext=(0, -30),
    arrowprops={"arrowstyle": "<-", "shrinkA": 2, "shrinkB": 2},
)

ax.set(
    xlabel="Time since injection start (days)",
    ylabel="Wellhead Pressure (bars)",
    xscale="log",
    yscale="log",
)
ax.legend(loc="upper left")
ax_q.set(
    title="Basel 2006, digitized from Häring et al. (2008)", ylabel="Flow rate (l/s)"
)
ax_q.legend()
fig.canvas.draw_idle()
plt.pause(0.01)

# fracinj.plotting.copy_figure(fig)
# %% find k_n from b


m_Q_SI = m_Q * 1e-3 / 86_400  # l / (s / days) -> m^3 / s^2
m_q = m_Q_SI / (2 * H_SOURCE) # m^2 / s^2
# viscosity of water

b_SI = b * 1e5 / 86_400 ** (3 / 5)  # days^(3/5) / bars -> s^(3/5) / Pa

k_n = (b_SI / (THETA0 * m_q ** (2 / 5) * (12 * MU) ** (1 / 5))) ** (5 / 4)

# a = inf, so no rigid branch
w_i = 0
params = Parameters(k_n=k_n, mu=MU, m_q=m_q, w_i=w_i)  # w_i from `a`, as before
ell_final = analysis.front_sum(t[-1] * 86_400, params)
print(f"front distance l({t[-1]:.1f} days) = {ell_final/1e3:.1f} km, \nat Basel 2006 front reaches to around 0.6 km at that time")

# %%
