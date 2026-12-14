"""Figure: Basel 2006 injection rate and the 1D ramp model fitted to the seismicity front only.

Top:    measured injection rate and the linear ramp Q = m_Q t fitted to it (through the
        origin, up to the rate cut). This ramp, per unit length (H = 370 m) and per wing,
        is the model's m; no effective-rate fraction.
Bottom: events, and the model front R(t) = ETA sqrt(D t) + ZETA (a m^3)^(1/5) t^(7/5)
        fitted by quantile regression (tau = TAU_MAIN: a fraction tau of the events lie
        below the curve; all events up to the rate cut, no bins). Fit A of
        qr_joint_fit.py. Dashed: rigid (t^1/2) and soft (t^7/5) asymptotes; band: 68%
        event bootstrap.

Note: with the measured ramp the front alone needs k_n ~ 1 Pa/m, which is not
physical and leaves the WHP ~e^20 too low (see qr_joint_fit.py, fit C).
"""

import os

os.environ["OMP_NUM_THREADS"] = os.environ["OPENBLAS_NUM_THREADS"] = "1"

from multiprocessing import Pool

import matplotlib.pyplot as plt
import numpy as np

import qr_joint_fit as Q

plt.rcParams["text.usetex"] = False
N_BOOT = 200


def boot_front(seed):
    rng = np.random.default_rng(seed)
    i = rng.integers(0, len(Q.T_F), len(Q.T_F))
    return Q.front(Q.fit("A", Q.T_F[i], Q.R_F[i], None, None), T_PLOT)


T_PLOT = np.linspace(0.02, Q.RATE_CUT, 400) * Q.DAY

if __name__ == "__main__":
    th = Q.fit("A", Q.T_F, Q.R_F, None, None)
    d = Q.derived(th)
    _, _, a, D, m = Q.unpack(th)
    with Pool(min(96, os.cpu_count() or 1)) as pool:
        band = np.percentile(pool.map(boot_front, range(N_BOOT)), [16, 84], axis=0)
    print(f"m_Q = {Q.m_Q:.2f} l/s/d; k_n = {d['k_n'] * 1e9:.3g} Pa/m, w_i = {d['w_i']:.3g} um, "
          f"D = {d['D']:.3g} m^2/s, t_c = {d['t_c']:.2f} d, below = {d['below']:.2f}")

    t_d = T_PLOT / Q.DAY
    fig, (ax_q, ax_f) = plt.subplots(2, 1, figsize=(6.5, 6.5), sharex=True, layout="constrained",
                                     height_ratios=(1, 1.6))

    # injection rate
    show = Q.inj | (Q.t_q < Q.RATE_CUT + 1)
    ax_q.plot(Q.t_q[show], Q.q[show], c="0.3", lw=1.2, label="measured")
    t_r = np.linspace(0, Q.RATE_CUT, 50)
    ax_q.plot(t_r, Q.m_Q * t_r, "C3--", lw=2,
              label=f"fitted ramp Q = m_Q t, m_Q = {Q.m_Q:.1f} l/s per day")
    ax_q.set(ylabel="injection rate [l/s]", ylim=(0, None))
    ax_q.legend(fontsize=8, loc="upper left", frameon=False)

    # seismicity front
    ax_f.scatter(Q.t_ev, Q.r_ev, s=3, c="0.75", lw=0, label="events", rasterized=True)
    ax_f.fill_between(t_d, *band, color="C0", alpha=0.3, lw=0)
    ax_f.plot(t_d, Q.front(th, T_PLOT), "C0", lw=2.2,
              label=f"model, quantile regression tau = {Q.TAU_MAIN}")
    ax_f.plot(t_d, Q.ETA * np.sqrt(D * T_PLOT), "C0:", lw=1.2, label="rigid asymptote ~ t^1/2")
    ax_f.plot(t_d, Q.ZETA * (a * m**3) ** 0.2 * T_PLOT**1.4, "C0--", lw=1.2,
              label="soft asymptote ~ t^7/5")
    ax_f.axvline(d["t_c"], c="C0", lw=0.8, ls="-.")
    ax_f.text(d["t_c"], 620, f" t_c = {d['t_c']:.1f} d", fontsize=8, va="top")

    for ax in (ax_q, ax_f):
        ax.axvline(Q.RATE_CUT, c="0.5", lw=0.8, ls=":")
    ax_q.text(Q.RATE_CUT, 2, " rate cut", fontsize=8, color="0.4")
    ax_f.set(xlabel="time since injection start [d]", ylabel="distance [m]",
             xlim=(0, Q.t_ev.max() + 0.1), ylim=(0, 650))
    ax_f.legend(fontsize=8, loc="upper left", frameon=False)

    for ext in ("png", "pdf"):
        fig.savefig(Q.HERE / f"front_fit_rate_and_front.{ext}", dpi=200)
    print("written", Q.HERE / "front_fit_rate_and_front.png")
