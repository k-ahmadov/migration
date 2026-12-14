"""ITI seminar (2026-12-14): the ramp front model fitted to the Basel 2006 seismicity.

Front data = binned percentile envelope, as explore/field_data/basel/joint_fit.py: events
up to the rate cut, bins of BIN_SIZE events in time, in each bin the event at the
PERCENTILE-th distance (detection.percentile_envelope).
Model with the measured ramp m_q (no effective-rate fraction), unknowns k_n and w_0:
    l(t) = 1.34 sqrt(D_0 t) + 0.59 (a m_q^3 t^7)^(1/5)      (sum of asymptotes)
fitted by relative least squares, min sum ((r_j - l(t_j)) / r_j)^2: linear in the two
prefactors (math_utils.fit_power_sum, "relative"), which then give D_0 and a, hence k_n
and w_0. Data and model from qr_fit/qr_joint_fit.py (its quantile-regression fit is
not used).

Top: measured injection rate and the ramp Q = m_Q t; bottom: events, envelope points
and the fitted front, with the linear-diffusion front l = sqrt(4 pi D t) (constant D,
Shapiro et al.) fitted the same way for comparison.
Written once per slide build: basel-front-fit-<b>.pdf with
  b = 0  data (rate + ramp, events, envelope points)
  b = 1  + fitted fronts (model, linear diffusion)

Usage: python scripts/seminar/basel_front_fit.py [out_dir]
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from fracinj import detection, math_utils, paths

sys.path.insert(0, str(paths.ROOT / "explore" / "field_data" / "basel" / "qr_fit"))
import qr_joint_fit as Q  # noqa: E402

TOL_BLUE = "#4477AA"
PERCENTILE, BIN_SIZE = 75, 50  # as joint_fit.py / crossover.py
OUT = (Path(sys.argv[1]) if len(sys.argv) > 1
       else paths.ROOT / "tex" / "2026-12-14_iti_seminar" / "figures")

plt.style.use("default")  # undo the global style set in fracinj/__init__.py
plt.rcParams.update({"font.size": 12, "axes.spines.top": False,
                     "axes.spines.right": False, "savefig.dpi": 300})

# envelope (events are time-sorted)
sel = (Q.t_ev > 0) & (Q.t_ev < Q.RATE_CUT)
t_env, r_env = map(np.asarray, detection.percentile_envelope(
    Q.t_ev[sel], Q.r_ev[sel], bin_size=BIN_SIZE, percentile=PERCENTILE))


c_r, c_s = math_utils.fit_power_sum(t_env * Q.DAY, r_env, (1 / 2, 7 / 5), "relative")
D_0 = (c_r / Q.ETA) ** 2  # c_r = 1.34 sqrt(D_0)
a = (c_s / Q.ZETA) ** 5 / Q.M**3  # c_s = 0.59 (a m_q^3)^(1/5)
th = np.log([12 * Q.MU * a, (D_0 / a) ** (1 / 3)])  # (ln k_n, ln w_0)
d = Q.derived(th)
rel = 1 - Q.front(th, t_env * Q.DAY) / r_env
# linear diffusion, same relative misfit: l = c sqrt(t), c = sqrt(4 pi D)
(c_lin,) = math_utils.fit_power_sum(t_env * Q.DAY, r_env, (1 / 2,), "relative")
D_lin = c_lin**2 / (4 * np.pi)
rel_lin = 1 - c_lin * np.sqrt(t_env * Q.DAY) / r_env
print(f"{len(t_env)} envelope points ({PERCENTILE}th pct, {BIN_SIZE} events/bin); "
      f"m_Q = {Q.m_Q:.2f} l/s/d, m_q = {Q.M:.3g} m^2/s^2")
print(f"k_n = {d['k_n'] * 1e9:.3g} Pa/m, w_0 = {d['w_i'] * 1e-6:.3g} m, "
      f"D_0 = {d['D']:.3g} m^2/s, t_* = {d['t_c']:.3g} d, "
      f"rms relative = {np.sqrt(np.mean(rel**2)):.3f}")
print(f"linear diffusion: D = {D_lin:.3g} m^2/s, rms relative = {np.sqrt(np.mean(rel_lin**2)):.3f}")

t = np.linspace(1e-3, Q.RATE_CUT, 400)  # d

fig, (ax_q, ax_f) = plt.subplots(2, 1, figsize=(4.6, 4.6), sharex=True,
                                 layout="constrained", height_ratios=(1, 2))
show = Q.t_q < Q.RATE_CUT + 1
ax_q.plot(Q.t_q[show], Q.q[show], c="k", lw=1.0)
ax_q.plot([0, Q.RATE_CUT], [0, Q.m_Q * Q.RATE_CUT], c=TOL_BLUE, ls="--", lw=1.8)
ax_q.text(0.3, 40, f"$Q = m_Q\\,t$\n{Q.m_Q:.1f} l/s per day", color=TOL_BLUE,
          fontsize=10, va="center")
ax_q.set(ylabel="Rate [l/s]", ylim=(0, None))

ax_f.scatter(Q.t_ev, Q.r_ev, s=2, c="0.7", lw=0, rasterized=True)
ax_f.plot(t_env, r_env, "o", ms=4, mfc="k", mec="none",
          label=f"Envelope: {PERCENTILE}th percentile\nper {BIN_SIZE} events")
ax_f.legend(loc="upper left", fontsize=9, frameon=False)
ax_f.set(xlabel="Time [d]", ylabel="Distance [m]",
         xlim=(0, Q.t_ev.max() + 0.1), ylim=(0, 650))
for ax in (ax_q, ax_f):
    ax.axvline(Q.RATE_CUT, c="0.5", lw=0.8, ls=":")

fig.savefig(OUT / "basel-front-fit-0.pdf")

ax_f.plot(t, Q.front(th, t * Q.DAY), c=TOL_BLUE, lw=2.2, label="Model")
ax_f.plot(t, c_lin * np.sqrt(t * Q.DAY), c="0.4", ls="--", lw=1.6,
          label=f"Linear diffusion $\\sqrt{{4\\pi D t}}$\n$D = {D_lin:.3f}$ m$^2$/s")
ax_f.legend(loc="upper left", fontsize=9, frameon=False)

fig.savefig(OUT / "basel-front-fit-1.pdf")
print("written", OUT / "basel-front-fit-{0,1}.pdf")
