"""ITI seminar: Vendenheim (Strasbourg) Aug-Sep 2020, fronts through the far-cluster arrival.

Slide version of explore/field_data/strasbourg/front_model.py, Aug-Sep 2020 episode only.
The seismicity jumps from the well to a cluster ~4.6 km away; the only front datum is the
arrival there, ell(t_on) = R_far (first far event followed by >= 2 more within a day).

Both fronts are drawn through that point:
    linear diffusion (rigid fracture):  ell = 1.34 sqrt(D t),             D fitted
    nonlinear (sum of asymptotes):      ell = 1.34 sqrt(D_0 t) + 0.59 (a m_q^3 t^7)^(1/5),
                                        D_0 = 0.05 m^2/s chosen, a m_q^3 fitted
Constraints from the operation (user-supplied): injected volume V = 1e4 m^3 and
overpressure < 75 bar. The ramp is the one that has injected V at the arrival,
m_Q = 2 V / t_on^2, per unit source length and wing m_inj = m_Q / (2 H), H = 1 km
(assumed, GT2 open hole). The model pressure p(t_on) <= P_MAX then bounds k_n:
  linear:    m_q = m_inj,  p = 0.75 k_n m_q t^(3/2) / sqrt(D)          -> k_n, w_0
  nonlinear: a m_q^3 fixed by the front, p ~ k_n^(2/3)               -> k_n, w_0, m_q
             f = m_q / m_inj, the effective-rate fraction.
Written once per slide build: vendenheim-front-fit-<b>.pdf with
  b = 0  events + arrival
  b = 1  + linear diffusion
  b = 2  + nonlinear front

Usage: python scripts/seminar/vendenheim_front_fit.py [out_dir]
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from fracinj import analysis, paths
from fracinj.solvers import closed_form

sys.path.insert(0, str(paths.ROOT / "explore" / "field_data" / "strasbourg"))
from catalogue import EPISODES, load_catalogue, select  # noqa: E402

TOL_BLUE, TOL_GRAY = "#4477AA", "#DDDDDD"
DAY, MU = 86_400, 1e-3
ETA = closed_form.rigid_stress_front("neumann", i=1)  # 1.343
ZETA = closed_form.front_approximation(3, "neumann", i=1).zeta_front  # 0.588
THETA_R, THETA_S = analysis.THETA0_RIGID_RAMP, analysis.THETA0_SOFT_RAMP

FAR_MIN = 3.5e3  # m: far-cluster events
D_0 = 0.05  # m^2/s, nonlinear model (as Basel / Soultz)
V_INJ = 1e4  # m^3, injected volume
P_MAX = 75e5  # Pa, overpressure bound
H_SOURCE = 1000.0  # m, assumed source length
T_INJ = (0.0, 6.3)  # d, injection period (digitized record)
OUT = (Path(sys.argv[1]) if len(sys.argv) > 1
       else paths.ROOT / "tex" / "2026-12-14_iti_seminar" / "figures")

plt.style.use("default")  # undo the global style set in fracinj/__init__.py
plt.rcParams.update({"font.size": 12, "axes.spines.top": False,
                     "axes.spines.right": False, "savefig.dpi": 300})


def pressure(t, k_n, D, m):
    """Harmonic sum of the rigid and soft injection-pressure asymptotes."""
    a = k_n / (12 * MU)
    p_r = THETA_R * k_n * m * t**1.5 / np.sqrt(D)
    p_s = THETA_S * k_n * (m**2 / a) ** 0.2 * t**0.6
    return 1 / (1 / p_r + 1 / p_s)


ev, _ = select(load_catalogue(), EPISODES[1])
far = ev[ev["distance"] > FAR_MIN]
t_far, r_far = far["days"].to_numpy(), far["distance"].to_numpy()
i_on = next(i for i, ti in enumerate(t_far) if ((t_far >= ti) & (t_far < ti + 1)).sum() >= 3)
burst = (t_far >= t_far[i_on]) & (t_far < t_far[i_on] + 1)
t_on, R = t_far[i_on] * DAY, float(np.median(r_far[burst]))

m_inj = 2 * V_INJ / t_on**2 / (2 * H_SOURCE)  # m^2/s^2

# linear diffusion through the arrival, k_n from p(t_on) <= P_MAX with m_q = m_inj
D_lin = (R / ETA) ** 2 / t_on
k_lin = P_MAX * np.sqrt(D_lin) / (THETA_R * m_inj * t_on**1.5)
w_lin = (12 * MU * D_lin / k_lin) ** (1 / 3)

# nonlinear: D_0 fixed, b = 0.59 (a m_q^3)^(1/5) through the arrival; p ~ k_n^(2/3)
c_r = ETA * np.sqrt(D_0)
c_s = (R - c_r * np.sqrt(t_on)) / t_on**1.4
beta = (c_s / ZETA) ** 5  # a m_q^3


def m_of(k_n):
    return (beta * 12 * MU / k_n) ** (1 / 3)


k_ref = 1e9
k_sum = k_ref * (P_MAX / pressure(t_on, k_ref, D_0, m_of(k_ref))) ** 1.5
w_sum = (12 * MU * D_0 / k_sum) ** (1 / 3)
m_sum = m_of(k_sum)
t_star = (c_r / c_s) ** (10 / 9) / (ETA / ZETA) ** (10 / 9)

print(f"arrival t_on = {t_on / DAY:.2f} d at R = {R:.0f} m; "
      f"m_Q = {2 * V_INJ / t_on**2 * 1e3 * DAY:.2f} l/s/d, m_inj = {m_inj:.3g} m^2/s^2")
print(f"linear:    D = {D_lin:.3g} m^2/s, k_n <= {k_lin / 1e9:.3g} GPa/m, "
      f"w_0 >= {w_lin * 1e3:.3g} mm")
print(f"nonlinear: D_0 = {D_0} m^2/s, k_n <= {k_sum / 1e9:.3g} GPa/m, "
      f"w_0 >= {w_sum * 1e6:.3g} um, m_q = {m_sum:.3g} m^2/s^2, "
      f"f = {m_sum / m_inj:.2g}, t_* = {t_star / DAY:.2f} d")

t = np.linspace(1e-4, 30, 600)  # d
ts = t * DAY

fig, ax = plt.subplots(figsize=(4.6, 3.6), layout="constrained")
ax.axvspan(*T_INJ, color=TOL_GRAY, lw=0, zorder=-3)
ax.text(np.mean(T_INJ), 5.3, "Injection", ha="center", va="top", fontsize=10, color="0.3")
ax.plot(ev["days"], ev["distance"] / 1e3, "o", ms=4, mfc="k", mec="none",
        label="Events")
ax.plot(t_on / DAY, R / 1e3, "*", ms=12, mfc="none", mec="k", mew=1.2,
        label="Arrival")
ax.set(xlabel="Time since injection start [d]", ylabel="Distance [km]",
       xlim=(0, 30), ylim=(-0.3, 5.5))  # below 0: the near-well events show
ax.legend(loc="lower right", fontsize=9, frameon=False)
fig.savefig(OUT / "vendenheim-front-fit-0.pdf")

ax.plot(t, ETA * np.sqrt(D_lin * ts) / 1e3, c="0.4", ls="--", lw=1.6,
        label=f"Linear diffusion, $D = {D_lin:.0f}$ m$^2$/s")
ax.legend(loc="lower right", fontsize=9, frameon=False)
fig.savefig(OUT / "vendenheim-front-fit-1.pdf")

ax.plot(t, (c_r * np.sqrt(ts) + c_s * ts**1.4) / 1e3, c=TOL_BLUE, lw=2.2,
        label=f"Nonlinear, $D_0 = {D_0}$ m$^2$/s")
ax.legend(loc="lower right", fontsize=9, frameon=False)
fig.savefig(OUT / "vendenheim-front-fit-2.pdf")
print("written", OUT / "vendenheim-front-fit-{0,1,2}.pdf")
