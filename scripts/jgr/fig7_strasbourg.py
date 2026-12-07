"""Fig. 7 -- Vendenheim (Strasbourg): 1D ramp front models through the far-cluster arrival.

Front models (as ``scripts/jgr/fig5_dimensionless.py``, ``basel/crossover.py``):

    linear diffusion:   ell = ETA sqrt(D t)
    sum of asymptotes:  ell = ETA sqrt(D t) + ZETA (A m^3)^(1/5) t^(7/5) = a t^(1/2) + b t^(7/5)

with A = k_n / (12 mu), D = A w_i^3, m the flux ramp slope per unit source
length and per wing (m^2/s^2). Injection pressure (``basel/joint_fit.py``):
p = 1 / (1/p_r + 1/p_s), p_r = THETA_R k_n m t^(3/2) / sqrt(D),
p_s = THETA_S k_n (m^2/A)^(1/5) t^(3/5).

The seismicity jumps from the well to a cluster ~4.6 km away, so the only
front datum is the arrival there: ell(t_on) = R_far, t_on = first far event
followed by >= 2 more within a day (isolated far events can be background).
That fixes D for linear diffusion; for the sum model D is set to D_SUM and the
arrival fixes b.

Aug-Sep 2020 only (hydraulic record): the model pressure up to t_on must stay
<= P_MAX, which bounds k_n (p ~ k_n m for linear diffusion with m = m_inj, the
injected ramp per unit length and wing; p ~ k_n^(2/3) for the sum model, where
the front fixes A m^3). m_inj = m_Q / (2 H_SOURCE), m_Q the least-squares ramp
through the digitized rate; H_SOURCE is an assumption.

Caveats: the 2020 injection is cyclic and stops ~9 d before the arrival; Nov
2019 has no injection record, t = 0 is the first event.
"""

# %%
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from fracinj import analysis, paths, plotting
from fracinj.solvers import closed_form

sys.path.insert(0, str(paths.ROOT / "explore" / "field_data" / "strasbourg"))
from catalogue import EPISODES, load_catalogue, select  # noqa: E402

DAY, MU = 86_400, 1e-3
ETA = closed_form.rigid_stress_front("neumann", i=1)  # 1.343
ZETA = closed_form.front_approximation(3, "neumann", i=1).zeta_front  # 0.588
THETA_R = analysis.THETA0_RIGID_RAMP  # 0.752
THETA_S = analysis.THETA0_SOFT_RAMP  # 1.144

FAR_MIN = 3.5e3  # m: far-cluster events
D_SUM = 0.05  # m^2/s, initial diffusivity of the sum model
P_MAX = 100e5  # Pa, measured overpressure range (Aug-Sep 2020)
H_SOURCE = 1000.0  # m, assumed source length (GT2 open hole)


def arrival(ev):
    """(t_on [s], R_far [m]): first far event with >= 2 more within a day."""
    far = ev[ev["distance"] > FAR_MIN]
    t, r = far["days"].to_numpy(), far["distance"].to_numpy()
    for ti in t:
        burst = (t >= ti) & (t < ti + 1)
        if burst.sum() >= 3:
            return ti * DAY, float(np.median(r[burst]))
    raise ValueError("no far-cluster onset")


def pressure(t, k_n, D, m):
    A = k_n / (12 * MU)
    p_r = THETA_R * k_n * m * t**1.5 / np.sqrt(D)
    p_s = THETA_S * k_n * (m**2 / A) ** 0.2 * t**0.6
    return 1 / (1 / p_r + 1 / p_s)


# %% data
cat = load_catalogue()
episodes = [(ep, *select(cat, ep)) for ep in EPISODES]

hyd = pd.read_csv(paths.DATA / "vdhd2020_digitized_rate_pressure.csv", parse_dates=["time"])
t_q = (hyd["time"] - EPISODES[1].t0).dt.total_seconds().to_numpy()
q = hyd["q_inj"].to_numpy() / 3600  # m^3/s
inj = (t_q >= 0) & (t_q <= t_q[q > 0].max())
m_inj = (t_q[inj] @ q[inj]) / (t_q[inj] @ t_q[inj]) / (2 * H_SOURCE)  # m^2/s^2

# %% fits
fronts = {}
for ep, ev, t0 in episodes:
    t_on, r_far = arrival(ev)
    D_lin = (r_far / ETA) ** 2 / t_on
    a = ETA * np.sqrt(D_SUM)
    b = (r_far - a * np.sqrt(t_on)) / t_on**1.4
    beta = (b / ZETA) ** 5  # = A m^3
    t_star = (a / b) ** (10 / 9) / (ETA / ZETA) ** (10 / 9)
    fronts[ep.name] = (t_on, r_far, D_lin, a, b)

    print(f"\n{ep.name}: arrival t_on = {t_on / DAY:.2f} d at R_far = {r_far:.0f} m")
    print(f"  linear diffusion:  D = {D_lin:.3g} m^2/s")
    print(
        f"  sum of asymptotes: D = {D_SUM} m^2/s, b = {b * DAY**1.4:.0f} m/d^1.4,"
        f" t_* = {t_star / DAY:.2f} d"
    )
    if ep.t0 is None:
        continue
    # largest k_n with p(t_on) <= P_MAX
    k_lin = P_MAX * np.sqrt(D_lin) / (THETA_R * m_inj * t_on**1.5)
    m_ref = (beta / (1e9 / (12 * MU))) ** (1 / 3)
    k_sum = 1e9 * (P_MAX / pressure(t_on, 1e9, D_SUM, m_ref)) ** 1.5
    A = k_sum / (12 * MU)
    print(f"  p(t_on) <= {P_MAX / 1e5:.0f} bar (m_inj = {m_inj:.2e} m^2/s^2, H = {H_SOURCE:g} m):")
    print(
        f"    linear: k_n <= {k_lin / 1e9:.3g} GPa/m,"
        f" w_i >= {(12 * MU * D_lin / k_lin) ** (1 / 3) * 1e3:.2f} mm"
    )
    print(
        f"    sum:    k_n <= {k_sum / 1e9:.3g} GPa/m, w_i = {(D_SUM / A) ** (1 / 3) * 1e6:.0f} um,"
        f" m = {(beta / A) ** (1 / 3):.2e} m^2/s^2 (f = m/m_inj = {(beta / A) ** (1 / 3) / m_inj:.2g})"
    )

# %% figure
fig, axes = plt.subplots(
    1, 2, figsize=(7, 2.8), dpi=200, clear=True, num=2, layout="constrained"
)
for (ep, ev, t0), ax in zip(episodes, axes):
    t_on, r_far, D_lin, a, b = fronts[ep.name]
    t = np.linspace(0, 1.6 * t_on, 300)
    ax.scatter(ev["days"], ev["distance"], s=4, color="0.5", rasterized=True)
    ax.plot(t / DAY, ETA * np.sqrt(D_lin * t), "k--", lw=1, label="Linear diffusion")
    ax.plot(t / DAY, a * t**0.5 + b * t**1.4, "C0", lw=1.2, label="Sum of asymptotes")
    ax.plot(t_on / DAY, r_far, "r*", ms=8, label="Arrival")
    origin = "first event" if ep.t0 is None else "first injection"
    ax.set(
        title=f"Vendenheim {ep.name}",
        xlabel=f"Time since {origin} (days)",
        ylabel="Distance (m)",
        ylim=(-200, 6e3),
    )
axes[1].legend(loc="lower right", frameon=False)

fig.canvas.draw_idle()
plt.pause(0.01)

# %%

plotting.save_figure(fig, "fig7-strasbourg", ext="pdf", subdir="jgr")
