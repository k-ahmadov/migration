"""ITI seminar (2026-12-14): the ramp model fitted jointly to the Basel 2006 front and WHP.

Same data as basel_front_fit.py / basel_whp_fit.py:
  front: 75th-percentile envelope, bins of 50 events, up to the rate cut;
  WHP:   hourly medians after 0.8 d, up to the rate cut.
Model (a = k_n / (12 mu), D_0 = a w_0^3), no pressure offset:
  l(t)   = 1.34 sqrt(D_0 t) + 0.59 (a m_q^3 t^7)^(1/5)
  1/p_1  = 1/(A t^(3/2)) + 1/(B t^(3/5)),  A = 0.75 k_n m_q / sqrt(D_0),
           B = 1.14 k_n (m_q^2 / a)^(1/5)
Unknowns k_n, w_0 and m_q (free: the effective ramp, not the measured one). Misfit:
relative residuals of each data set, each set weighted equally (divided by sqrt(N)),
least squares in the logs of the unknowns from a grid of starting points.

Panels (linear axes): WHP and seismicity. Written once per slide build:
basel-joint-fit-<b>.pdf with
  b = 0  data (WHP medians, envelope)
  b = 1  + joint fit

Usage: python scripts/seminar/basel_joint_fit.py [out_dir]
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import least_squares

from fracinj import detection, paths

sys.path.insert(0, str(paths.ROOT / "explore" / "field_data" / "basel" / "qr_fit"))
import qr_joint_fit as Q  # noqa: E402

TOL_BLUE = "#4477AA"
PERCENTILE, BIN_SIZE = 75, 50
FIT_AFTER = 0.8  # d
OUT = (Path(sys.argv[1]) if len(sys.argv) > 1
       else paths.ROOT / "tex" / "2026-12-14_iti_seminar" / "figures")

plt.style.use("default")  # undo the global style set in fracinj/__init__.py
plt.rcParams.update({"font.size": 12, "axes.spines.top": False,
                     "axes.spines.right": False, "savefig.dpi": 300})

# data: front envelope (m) and hourly WHP medians (Pa), times in s
sel = (Q.t_ev > 0) & (Q.t_ev < Q.RATE_CUT)
t_env, r_env = map(np.asarray, detection.percentile_envelope(
    Q.t_ev[sel], Q.r_ev[sel], bin_size=BIN_SIZE, percentile=PERCENTILE))
before = Q.t_q < Q.RATE_CUT
t, whp = Q.t_q[before], Q.whp[before]
win = t > FIT_AFTER
binned = (pd.DataFrame({"b": np.floor(t[win] * 24).astype(int), "t": t[win], "p": whp[win]})
          .groupby("b").median())
t_h, p_h = binned["t"].to_numpy(), binned["p"].to_numpy()  # d, bar


def rel_front(th):
    return 1 - Q.front(th, t_env * Q.DAY) / r_env


def rel_whp(th):
    return 1 - Q.pressure(th, t_h * Q.DAY) / (p_h * 1e5)


def residuals(th):
    """th = (ln k_n, ln w_0, ln m_q); each data set weighted equally."""
    r_f, r_p = rel_front(th), rel_whp(th)
    return np.r_[r_f / np.sqrt(len(r_f)), r_p / np.sqrt(len(r_p))]


starts = [np.log([kn, wi, mm]) for kn in (1e8, 1e10, 1e11, 1e12, 1e13)
          for wi in (1e-6, 1e-5, 1e-4) for mm in (1e-16, 1e-14, 1e-12, 1e-10)]
th = min((least_squares(residuals, x0) for x0 in starts), key=lambda o: o.cost).x
d = Q.derived(th)
print(f"k_n = {d['k_n']:.3g} GPa/m, w_0 = {d['w_i']:.3g} um, D_0 = {d['D']:.3g} m^2/s, "
      f"m_q = {d['m']:.3g} m^2/s^2 ({d['f']:.2g} of the measured {Q.M:.3g}), "
      f"t_* = {d['t_c']:.3g} d")
print(f"rms relative: front {np.sqrt(np.mean(rel_front(th) ** 2)):.3f}, "
      f"WHP {np.sqrt(np.mean(rel_whp(th) ** 2)):.3f}")

X_LIM = (0, Q.t_ev.max() + 0.1)
fig, (ax_p, ax_r) = plt.subplots(2, 1, figsize=(4.6, 4.6), sharex=True,
                                 layout="constrained")
ax_p.plot(t, whp, "o", ms=2, c="0.65", mec="none")
ax_p.plot(t_h, p_h, "o", ms=3, mfc="k", mec="none",
          label=f"Hourly median ($t > {FIT_AFTER}$ d)")
ax_p.set(xlim=X_LIM, ylim=(0, 360), ylabel="WHP [bar]")
ax_p.legend(loc="lower right", fontsize=9, frameon=False)

ax_r.scatter(Q.t_ev, Q.r_ev, s=2, c="0.7", lw=0, rasterized=True)
ax_r.plot(t_env, r_env, "o", ms=4, mfc="k", mec="none",
          label=f"Envelope: {PERCENTILE}th percentile")
ax_r.set(xlim=X_LIM, ylim=(0, 650), xlabel="Time [d]", ylabel="Distance [m]")
ax_r.legend(loc="upper left", fontsize=9, frameon=False)

fig.savefig(OUT / "basel-joint-fit-0.pdf")

t_m = np.linspace(0, Q.RATE_CUT, 300)[1:]
ax_p.plot(np.r_[0, t_m], np.r_[0, Q.pressure(th, t_m * Q.DAY) / 1e5], c=TOL_BLUE, lw=2.2,
          label="Joint fit")
ax_r.plot(np.r_[0, t_m], np.r_[0, Q.front(th, t_m * Q.DAY)], c=TOL_BLUE, lw=2.2,
          label="Joint fit")
ax_p.legend(loc="lower right", fontsize=9, frameon=False)
ax_r.legend(loc="upper left", fontsize=9, frameon=False)

fig.savefig(OUT / "basel-joint-fit-1.pdf")
print("written", OUT / "basel-joint-fit-{0,1}.pdf")
