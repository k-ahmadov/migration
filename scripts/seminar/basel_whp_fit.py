"""ITI seminar (2026-12-14): the ramp pressure model fitted to the Basel 2006 wellhead pressure.

Slide version of explore/field_data/basel/whp_fit.py. Injection pressure of the 1D ramp
model = harmonic sum of its asymptotes,
    1/p_1 = 1/(A t^(3/2)) + 1/(B t^(3/5)),
    A = 0.75 k_n m_q / sqrt(D_0),   B = 1.14 k_n (m_q^2 / a)^(1/5),   a = k_n / (12 mu)
fitted by relative least squares (linear in 1/A, 1/B, non-negative) to hourly WHP medians
after FIT_AFTER = 0.8 d, up to the rate cut. Early data not fitted: t < 0.2 d rises
~ t (wellbore storage?), then a plateau (dilation?), and a short shut-in near 0.75 d
(Haering et al. 2008; not in the digitised data). The fit drives 1/A to 0 (no rigid
branch, w_0 not constrained); B with the measured m_q gives k_n, and the soft front
l = 0.59 (a m_q^3 t^7)^(1/5) at the rate cut is compared with the seismicity (~0.6 km).

Panels (linear axes): measured rate and ramp; WHP, model drawn from t = 0; and, in the
last build only, the seismicity with the front predicted by the fitted k_n. The layout
is computed once with every panel shown and then frozen, so the builds overlay.
Written once per slide build: basel-whp-fit-<b>.pdf with
  b = 0  data (rate + ramp, WHP)
  b = 1  + early-time annotations and the fitted hourly medians
  b = 2  + fitted model, and linear diffusion alone (p = A t^(3/2), constant D) fitted
         the same way, as a reference
  b = 3  + distance-time panel: events and the predicted front

Usage: python scripts/seminar/basel_whp_fit.py [out_dir]
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import nnls

from fracinj import paths

sys.path.insert(0, str(paths.ROOT / "explore" / "field_data" / "basel" / "qr_fit"))
import qr_joint_fit as Q  # noqa: E402

TOL_BLUE = "#4477AA"
FIT_AFTER = 0.8  # d
STORAGE_END = 0.2  # d, suspected end of wellbore storage
SHUT_IN = 0.75  # d
OUT = (Path(sys.argv[1]) if len(sys.argv) > 1
       else paths.ROOT / "tex" / "2026-12-14_iti_seminar" / "figures")

plt.style.use("default")  # undo the global style set in fracinj/__init__.py
plt.rcParams.update({"font.size": 12, "axes.spines.top": False,
                     "axes.spines.right": False, "savefig.dpi": 300})

# data before the rate cut, days and bar
before = Q.t_q < Q.RATE_CUT
t, q, whp = Q.t_q[before], Q.q[before], Q.whp[before]
fit_win = t > FIT_AFTER
binned = (pd.DataFrame({"b": np.floor(t[fit_win] * 24).astype(int),
                        "t": t[fit_win], "p": whp[fit_win]}).groupby("b").median())
t_h, p_h = binned["t"].to_numpy(), binned["p"].to_numpy()

# relative least squares: 1/p_1 linear in (1/A, 1/B), so solve (1/A t^-3/2 + 1/B t^-3/5) p = 1
design = np.column_stack([t_h**-1.5, t_h**-0.6]) * p_h[:, None]
inv_A, inv_B = nnls(design, np.ones_like(p_h))[0]
B = 1 / inv_B  # bar / d^(3/5)


def p_model(tt):
    return 1 / (inv_A * tt**-1.5 + inv_B * tt**-0.6)


rel = 1 - p_model(t_h) / p_h
# linear diffusion alone (rigid asymptote, constant D): p = A t^(3/2), same relative misfit
u = t_h**1.5 / p_h
A_lin = u.sum() / (u @ u)
rel_lin = 1 - A_lin * u
# B -> k_n with the measured ramp: B = 1.14 k_n^(4/5) m_q^(2/5) (12 mu)^(1/5)
B_SI = B * 1e5 / Q.DAY**0.6
k_n = (B_SI / (Q.THETA_S * Q.M**0.4 * (12 * Q.MU) ** 0.2)) ** 1.25
a = k_n / (12 * Q.MU)
ell_cut = Q.ZETA * (a * Q.M**3) ** 0.2 * (Q.RATE_CUT * Q.DAY) ** 1.4
print(f"{len(t_h)} hourly medians ({FIT_AFTER}-{Q.RATE_CUT:.2f} d); 1/A = {inv_A:.3g}, "
      f"B = {B:.4g} bar/d^0.6, rms relative = {np.sqrt(np.mean(rel**2)):.3f}")
print(f"linear diffusion: A = {A_lin:.4g} bar/d^1.5, rms relative = {np.sqrt(np.mean(rel_lin**2)):.3f}")
print(f"m_q = {Q.M:.3g} m^2/s^2 -> k_n = {k_n / 1e9:.3g} GPa/m; "
      f"soft front at {Q.RATE_CUT:.2f} d = {ell_cut / 1e3:.3g} km")

fig, (ax_q, ax_p, ax_r) = plt.subplots(3, 1, figsize=(4.6, 6.6), layout="constrained",
                                       height_ratios=(1, 2, 2))
X_LIM = (0, Q.t_ev.max() + 0.1)
ax_q.plot(t, q, c="k", lw=1.0)
ax_q.plot(t, Q.m_Q * t, c=TOL_BLUE, ls="--", lw=1.8)
ax_q.text(1.7, 45, f"$Q = m_Q\\,t$\n{Q.m_Q:.1f} l/s per day", color=TOL_BLUE,
          fontsize=10, va="center")
ax_q.set(ylabel="Rate [l/s]", ylim=(0, None), xlim=X_LIM)
ax_q.tick_params(labelbottom=False)

ax_p.plot(t, whp, "o", ms=2, c="0.65", mec="none")
ax_p.set(xlim=X_LIM, ylim=(0, 320), xlabel="Time [d]", ylabel="Wellhead pressure [bar]")

# distance-time panel (last build): events and the soft front of the fitted k_n
# (A = inf: no rigid branch)
t_f = np.linspace(0, Q.RATE_CUT, 300)
ax_r.scatter(Q.t_ev, Q.r_ev / 1e3, s=3, c="0.5", lw=0, rasterized=True, label="Seismicity")
ax_r.plot(t_f, Q.ZETA * (a * Q.M**3) ** 0.2 * (t_f * Q.DAY) ** 1.4 / 1e3, c=TOL_BLUE, lw=2.2,
          label=f"Model front, $k_n = {k_n / 1e9:.0f}$ GPa/m")
ax_r.set(xlim=X_LIM, ylim=(0, 20), xlabel="Time [d]", ylabel="Distance [km]")
ax_r.legend(loc="upper left", fontsize=9, frameon=False, markerscale=4)

fig.canvas.draw()  # layout with every panel, then frozen
fig.set_layout_engine("none")
ax_r.set_visible(False)

fig.savefig(OUT / "basel-whp-fit-0.pdf")

# early data, not fitted: wellbore storage (~ t), plateau (dilation?), shut-in
early = t < STORAGE_END
c_ws = np.exp(np.mean(np.log(whp[early] / t[early])))  # p = c t, log fit
t_ws = np.linspace(0, STORAGE_END, 20)
ax_p.plot(t_ws, c_ws * t_ws, c="k", ls="--", lw=1.0)
ax_p.annotate("$\\propto t$: wellbore\nstorage?", xy=(0.12, c_ws * 0.12), xytext=(0.9, 25),
              fontsize=9, arrowprops=dict(arrowstyle="->", lw=0.8))
ax_p.annotate("Dilation?", xy=(0.45, 112), xytext=(0.6, 200), fontsize=9, ha="left",
              arrowprops=dict(arrowstyle="->", lw=0.8))
for ax in (ax_q, ax_p):
    ax.axvspan(SHUT_IN - 0.02, SHUT_IN + 0.02, color="0.85", lw=0)
ax_q.text(SHUT_IN + 0.08, 45, "Shut-in", fontsize=9, color="0.4")
ax_p.plot(t_h, p_h, "o", ms=3, mfc="k", mec="none",
          label=f"Hourly median, fitted ($t > {FIT_AFTER}$ d)")
ax_p.legend(loc="lower right", fontsize=9, frameon=False)

fig.savefig(OUT / "basel-whp-fit-1.pdf")

# model from t = 0 (fitted on t > FIT_AFTER only)
t_m = np.linspace(0, Q.RATE_CUT, 300)[1:]
ax_p.plot(np.r_[0, t_m], np.r_[0, p_model(t_m)], c=TOL_BLUE, lw=2.2, label="Model")
ax_p.plot(t_m, A_lin * t_m**1.5, c="0.4", ls="--", lw=1.6,
          label="Linear diffusion $\\propto t^{3/2}$")
ax_p.legend(loc="lower right", fontsize=9, frameon=False)

fig.savefig(OUT / "basel-whp-fit-2.pdf")

ax_p.set_xlabel("")
ax_r.set_visible(True)
fig.savefig(OUT / "basel-whp-fit-3.pdf")
print("written", OUT / "basel-whp-fit-{0,1,2,3}.pdf")
