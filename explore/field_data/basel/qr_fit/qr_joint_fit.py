"""Basel 2006: 1D ramp model fitted to the seismicity front by quantile regression,
alone and jointly with the wellhead pressure, with NO pressure offset.

A-C use the MEASURED injection ramp m (no effective-rate fraction):
  A  front only    B  WHP only    C  profile in k_n (no k_n fits both)
D (extra, for contrast) lets m free = effective injection rate, joint fit.

Model (as explore/field_data/basel/joint_fit.py), a = k_n / (12 mu), D = a w_i^3:
    front:  R(t) = ETA sqrt(D t) + ZETA (a m^3)^(1/5) t^(7/5)
    WHP:    p(t) = 1 / (1/p_r + 1/p_s),
            p_r = THETA_R k_n m t^(3/2) / sqrt(D),  p_s = THETA_S k_n (m^2/a)^(1/5) t^(3/5)
m = measured ramp slope dQ/dt per unit length and per wing, line source H = 370 m.
Unknowns: k_n, w_i (and m in D).

Front misfit: quantile regression = mean check loss rho_tau(log r - log R(t)) over all
events. rho_tau(e) = tau e for e > 0, (tau - 1) e for e < 0. Its minimiser leaves a
fraction tau of the events below the curve at every time (no bins).
Pressure misfit: rms of log(p_obs / p_model) on hourly WHP medians from 0.8 d.
Joint objective: log(front misfit) + log(pressure misfit), so a given RELATIVE
improvement of either data set counts the same (scale-free, no hand-picked weights).
"""

import os

os.environ["OMP_NUM_THREADS"] = os.environ["OPENBLAS_NUM_THREADS"] = "1"

from multiprocessing import Pool
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import minimize

from fracinj import analysis, io, paths
from fracinj.solvers import closed_form

plt.rcParams["text.usetex"] = False
HERE = Path(__file__).parent
DAY, MU = 86_400, 1e-3
ETA = closed_form.rigid_stress_front("neumann", i=1)
ZETA = closed_form.front_approximation(3, "neumann", i=1).zeta_front
THETA_R, THETA_S = analysis.THETA0_RIGID_RAMP, analysis.THETA0_SOFT_RAMP
H_SOURCE = 370.0  # m, open-hole section = line source
P_START = 0.8  # d
TAUS = [0.5, 0.6, 0.7, 0.75, 0.8, 0.85, 0.9]
TAU_MAIN = 0.75
N_BOOT = 300

# %% data (as joint_fit.py)

hyd = pd.read_csv(paths.DATA / "basel1_2006_digitized_WHP_and_rate.csv", comment="#")
t_q = hyd["hours_since_injection_start"].to_numpy() / 24
q = hyd["flow_rate_Lpm"].to_numpy() / 60  # l/s
whp = hyd["whp_bar"].to_numpy()
inj = (hyd["phase"] == "injection").to_numpy()
i_peak = np.argmax(np.where(inj, q, 0))
RATE_CUT = t_q[i_peak:][q[i_peak:] < 0.90 * q[i_peak]].min()

t_ev, r_ev = io.load("basel")
t_ev = t_ev / DAY
sel = (t_ev < RATE_CUT) & (t_ev > 0)
T_F, R_F = t_ev[sel] * DAY, r_ev[sel]  # s, m

in_p = inj & (q > 0) & (t_q >= P_START) & (t_q < RATE_CUT)
binned = (pd.DataFrame({"b": np.floor(t_q[in_p] * 24).astype(int), "t": t_q[in_p], "p": whp[in_p]})
          .groupby("b").median())
T_P, P_OBS = binned["t"].to_numpy() * DAY, binned["p"].to_numpy() * 1e5  # s, Pa

before = t_q < RATE_CUT
m_Q = (t_q[before] @ q[before]) / (t_q[before] @ t_q[before])  # l/s per day
M = m_Q * 1e-3 / DAY / (2 * H_SOURCE)  # m^2/s^2


# %% model and misfits; th = (ln k_n, ln w_i[, ln m]); m = measured M unless given


def unpack(th):
    k_n, w_i = np.exp(th[:2])
    m = np.exp(th[2]) if len(th) > 2 else M
    a = k_n / (12 * MU)
    return k_n, w_i, a, a * w_i**3, m


def front(th, t):
    _, _, a, D, m = unpack(th)
    return ETA * np.sqrt(D * t) + ZETA * (a * m**3) ** 0.2 * t**1.4


def pressure(th, t):
    k_n, _, a, D, m = unpack(th)
    p_r = THETA_R * k_n * m * t**1.5 / np.sqrt(D)
    p_s = THETA_S * k_n * (m**2 / a) ** 0.2 * t**0.6
    return 1 / (1 / p_r + 1 / p_s)


def misfit_f(th, t, r, tau):
    e = np.log(r) - np.log(front(th, t))
    return np.mean(np.where(e > 0, tau * e, (tau - 1) * e))


def misfit_p(th, t, p):
    return np.sqrt(np.mean((np.log(p) - np.log(pressure(th, t))) ** 2))


def nm(obj, starts):
    best = None
    for x0 in starts:
        r = minimize(obj, x0, method="Nelder-Mead", options=dict(xatol=1e-7, fatol=1e-10, maxiter=8000))
        r = minimize(obj, r.x, method="Nelder-Mead", options=dict(xatol=1e-7, fatol=1e-10, maxiter=8000))
        best = r if best is None or r.fun < best.fun else best
    return best.x


GRID2 = [np.log([kn, wi]) for kn in (1e3, 1e8, 1e10, 1e11, 1e12) for wi in (1e-6, 1e-5, 1e-4)]
GRID3 = [np.log([kn, wi, mm]) for kn in (3e11, 1e12, 5e12, 1e13) for wi in (3e-6, 1e-5)
         for mm in (1e-15, 1e-14, 1e-13)]


def fit(kind, t, r, tp, pp, tau=TAU_MAIN):
    if kind == "A":
        return nm(lambda th: misfit_f(th, t, r, tau), GRID2)
    if kind == "B":
        return nm(lambda th: misfit_p(th, tp, pp), GRID2)
    # D: joint, m free; each data set's misfit counts by its relative change
    return nm(lambda th: np.log(misfit_f(th, t, r, tau)) + np.log(misfit_p(th, tp, pp)), GRID3)


def derived(th, tau=TAU_MAIN):
    k_n, w_i, a, D, m = unpack(th)
    return dict(k_n=k_n / 1e9, w_i=w_i * 1e6, D=D, m=m, f=m / M,
                t_c=(a * w_i**5 / m**2) ** (1 / 3) / DAY,
                below=np.mean(R_F < front(th, T_F)),
                loss_front=misfit_f(th, T_F, R_F, tau), rms_whp=misfit_p(th, T_P, P_OBS))


def tidy(fig):
    """Plain %g labels on log axes, no minor labels (avoids overlapping ticks)."""
    import matplotlib.ticker as mt
    for ax in fig.axes:
        for axis, scale in ((ax.xaxis, ax.get_xscale()), (ax.yaxis, ax.get_yscale())):
            if scale == "log":
                axis.set_major_formatter(mt.FormatStrFormatter("%g"))
                axis.set_minor_formatter(mt.NullFormatter())


KEYS = ("k_n", "w_i", "D", "t_c", "f")


def boot_job(args):
    seed, kind, tau = args
    rng = np.random.default_rng(seed)
    i = rng.integers(0, len(T_F), len(T_F))
    j = rng.integers(0, len(T_P), len(T_P))
    try:
        d = derived(fit(kind, T_F[i], R_F[i], T_P[j], P_OBS[j], tau), tau)
        return [d[k] for k in KEYS]
    except Exception:
        return [np.nan] * len(KEYS)


if __name__ == "__main__":
    print(f"rate cut {RATE_CUT:.2f} d, {len(T_F)} events, {len(T_P)} WHP medians "
          f"({P_START}-{RATE_CUT:.2f} d); measured ramp {m_Q:.2f} l/s/d -> m = {M:.3e} m^2/s^2")
    th = {(k, TAU_MAIN): fit(k, T_F, R_F, T_P, P_OBS) for k in "ABD"}
    for tau in TAUS:
        th["D", tau] = fit("D", T_F, R_F, T_P, P_OBS, tau)
    tasks = [(s, k, TAU_MAIN) for k in "AB" for s in range(N_BOOT)]
    tasks += [(s, "D", tau) for tau in TAUS for s in range(N_BOOT)]
    with Pool(96) as pool:
        out = np.array(pool.map(boot_job, tasks, chunksize=2), float)
    bootA, bootB = out[:N_BOOT], out[N_BOOT:2 * N_BOOT]
    bootD = out[2 * N_BOOT:].reshape(len(TAUS), N_BOOT, len(KEYS))

    def row(name, thx, boot, tau=TAU_MAIN):
        d = derived(thx, tau)
        lo, hi = np.nanpercentile(boot, [16, 84], axis=0)
        cells = {k: f"{d[k]:.3g} [{lo[i]:.3g}, {hi[i]:.3g}]" for i, k in enumerate(KEYS)}
        return dict(fit=name, tau=tau, **cells, below=f"{d['below']:.2f}",
                    front_loss=f"{d['loss_front']:.3f}", rms_logWHP=f"{d['rms_whp']:.3f}")

    rows = [row("A front only, measured m", th["A", TAU_MAIN], bootA),
            row("B WHP only, measured m", th["B", TAU_MAIN], bootB)]
    rows += [row("D joint, m free", th["D", tau], bootD[i], tau) for i, tau in enumerate(TAUS)]
    table = pd.DataFrame(rows)
    pd.set_option("display.width", 250)
    print("k_n GPa/m, w_i um, D m^2/s, t_c d, f = m / m_measured; [68% bootstrap]")
    print(table.to_string(index=False))
    table.to_csv(HERE / "qr_fits_table.csv", index=False)

    # C: profile in k_n with measured m: best front / best WHP for each fixed k_n
    kns = np.geomspace(1e-1, 1e12, 40)
    prof = []
    for kn in kns:
        wf = nm(lambda w: misfit_f([np.log(kn), w[0]], T_F, R_F, TAU_MAIN), [[np.log(1e-5)], [np.log(1e-3)]])
        wp = nm(lambda w: misfit_p([np.log(kn), w[0]], T_P, P_OBS), [[np.log(1e-6)], [np.log(1e-4)]])
        prof.append((misfit_f([np.log(kn), wf[0]], T_F, R_F, TAU_MAIN),
                     misfit_p([np.log(kn), wp[0]], T_P, P_OBS)))
    prof = np.array(prof)
    np.savez(HERE / "qr_fits.npz", bootA=bootA, bootB=bootB, bootD=bootD, kns=kns, prof=prof,
             **{f"th_{k}_{t}": v for (k, t), v in th.items()})

    # %% figure 1: measured ramp -- front and WHP cannot both be fitted

    t_d = np.geomspace(0.15, RATE_CUT, 300) * DAY
    show = inj & (q > 0)
    fig, axs = plt.subplots(1, 3, figsize=(15, 4.3), layout="constrained")
    ax_f, ax_p, ax_c = axs
    ax_f.scatter(t_ev, r_ev, s=2, c="0.8", lw=0, label="events")
    ax_p.plot(t_q[show], whp[show], ".", ms=1.5, c="0.75", label="WHP (digitised)")
    ax_p.plot(T_P / DAY, P_OBS / 1e5, "k.", ms=4, label=f"hourly median, fitted (> {P_START} d)")
    for k, col, name in (("A", "C0", "A: fit to front only"), ("B", "C1", "B: fit to WHP only")):
        d = derived(th[k, TAU_MAIN])
        lab = f"{name} (k_n = {d['k_n']:.3g} GPa/m)"
        ax_f.plot(t_d / DAY, front(th[k, TAU_MAIN], t_d), c=col, lw=2, label=lab)
        ax_p.plot(t_d / DAY, pressure(th[k, TAU_MAIN], t_d) / 1e5, c=col, lw=2, label=lab)
    ax_f.set(xscale="log", yscale="log", ylim=(20, 3e4), xlabel="time since injection start [d]",
             ylabel="distance [m]", title=f"front (QR tau = {TAU_MAIN}), measured ramp")
    ax_p.set(xscale="log", yscale="log", ylim=(1e-3, 1e3), xlim=(0.1, 7),
             xlabel="time since injection start [d]", ylabel="wellhead pressure [bar]",
             title="WHP, measured ramp, no offset")
    ax_c.plot(kns / 1e9, prof[:, 0], "C0-", lw=2, label=f"front: best check loss (tau={TAU_MAIN})")
    ax_c2 = ax_c.twinx()
    ax_c2.plot(kns / 1e9, prof[:, 1], "C1-", lw=2, label="WHP: best rms log misfit")
    ax_c.set(xscale="log", xlabel="k_n [GPa/m] (fixed)", ylabel="front misfit", ylim=(0, 1.3),
             title="C: no k_n fits both (measured ramp)")
    ax_c2.set(yscale="log", ylabel="WHP misfit (rms of log)")
    ax_c.tick_params(axis="y", colors="C0")
    ax_c2.tick_params(axis="y", colors="C1")
    h1, l1 = ax_c.get_legend_handles_labels()
    h2, l2 = ax_c2.get_legend_handles_labels()
    ax_c.legend(h1 + h2, l1 + l2, fontsize=7, loc="center left")
    ax_f.legend(fontsize=7, loc="upper left")
    ax_p.legend(fontsize=7, loc="lower right")
    tidy(fig)
    fig.savefig(HERE / "fig1_measured_ramp.png", dpi=200)

    # %% figure 2: D, joint fit with m free (effective rate), no offset

    fig, (ax_f, ax_p) = plt.subplots(1, 2, figsize=(11, 4.4), layout="constrained")
    ax_f.scatter(t_ev, r_ev, s=2, c="0.8", lw=0, label="events")
    ax_p.plot(t_q[show], whp[show], ".", ms=1.5, c="0.75", label="WHP (digitised)")
    ax_p.plot(T_P / DAY, P_OBS / 1e5, "k.", ms=4, label=f"hourly median, fitted (> {P_START} d)")
    i_main = TAUS.index(TAU_MAIN)
    for tau, ls, lw in ((0.5, ":", 1.2), (TAU_MAIN, "-", 2.2), (0.9, "--", 1.2)):
        d = derived(th["D", tau], tau)
        ax_f.plot(t_d / DAY, front(th["D", tau], t_d), "C3", ls=ls, lw=lw,
                  label=f"tau={tau}: k_n={d['k_n']:.0f} GPa/m, w_i={d['w_i']:.1f} um, f={d['f']:.1e}")
        ax_p.plot(t_d / DAY, pressure(th["D", tau], t_d) / 1e5, "C3", ls=ls, lw=lw,
                  label=f"tau={tau} (rms log {d['rms_whp']:.3f})")
    # band of the main fit
    fr = []
    for s in range(60):
        rng = np.random.default_rng(1000 + s)
        i = rng.integers(0, len(T_F), len(T_F))
        j = rng.integers(0, len(T_P), len(T_P))
        thb = fit("D", T_F[i], R_F[i], T_P[j], P_OBS[j], TAU_MAIN)
        fr.append((front(thb, t_d), pressure(thb, t_d) / 1e5))
    fr = np.array(fr)
    ax_f.fill_between(t_d / DAY, *np.percentile(fr[:, 0], [2.5, 97.5], axis=0), color="C3", alpha=0.2, lw=0)
    ax_p.fill_between(t_d / DAY, *np.percentile(fr[:, 1], [2.5, 97.5], axis=0), color="C3", alpha=0.2, lw=0)
    d = derived(th["D", TAU_MAIN])
    for ax in (ax_f, ax_p):
        ax.axvline(d["t_c"], c="C3", ls="-.", lw=0.8)
        ax.set(xscale="log", yscale="log", xlabel="time since injection start [d]")
    ax_f.set(ylim=(20, 1000), ylabel="distance [m]", title="D: joint fit, m free (effective rate)")
    ax_p.set(ylim=(5, 500), xlim=(0.1, 7), ylabel="wellhead pressure [bar]", title="WHP, no offset")
    ax_f.legend(fontsize=7, loc="upper left")
    ax_p.legend(fontsize=7, loc="upper left")
    tidy(fig)
    fig.savefig(HERE / "fig2_joint_free_m.png", dpi=200)

    # %% figure 3: D parameters vs tau

    fig, axs = plt.subplots(1, 5, figsize=(16, 3.3), layout="constrained")
    labs = ("k_n [GPa/m]", "w_i [um]", "D [m^2/s]", "t_c [d]", "f = m / m_measured")
    for j, ax in enumerate(axs):
        lo, hi = np.nanpercentile(bootD[:, :, j], [16, 84], axis=1)
        pt = [derived(th["D", t], t)[KEYS[j]] for t in TAUS]
        ax.fill_between(TAUS, lo, hi, color="C3", alpha=0.25, lw=0)
        ax.plot(TAUS, pt, "o-", c="C3")
        ax.set(xlabel="quantile tau", ylabel=labs[j], yscale="log" if j != 1 else "linear")
    fig.suptitle("D (joint, m free, no offset): parameters vs quantile, 68% bootstrap")
    tidy(fig)
    fig.savefig(HERE / "fig3_params_vs_tau.png", dpi=200)
    print("done")
