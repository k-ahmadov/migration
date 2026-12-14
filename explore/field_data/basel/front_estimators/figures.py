"""Figures from sweep.npz and synthetic.npz (run sweep.py, synthetic.py first)."""

import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path

HERE = Path(__file__).parent


import front_methods as fm
from data import RATE_CUT, R, T

plt.rcParams["text.usetex"] = False

sw = np.load(HERE / "sweep.npz")
sy = np.load(HERE / "synthetic.npz")
mle = sw["mle_point"][0]
a_m, b_m, ts_m, al_m, k_m, sig_m, eps_m = mle
mle_boot = sw["mle_boot"][0]
ts_band = np.nanpercentile(mle_boot[:, 2], [16, 84])
al_band = np.nanpercentile(mle_boot[:, 3], [16, 84])
C = dict(events="C0", time="C1", qr="C2", mle="k")
tt = np.geomspace(0.2, RATE_CUT, 300)


def front(a, b, t):
    return a * t**fm.ALPHA + b * t**fm.BETA


def q(x, p):
    return np.nanpercentile(x, p, axis=-1)


# %% 1. the cloud and the fronts

fig, axs = plt.subplots(1, 2, figsize=(11, 4.3), layout="constrained")
for ax, log in zip(axs, (False, True)):
    ax.scatter(T, R, s=3, c="0.75", lw=0, label="events (to rate cut)")
    te, re = fm.bins_events(T, R, n=50, p=75)
    ax.plot(te, re, "o", ms=3.5, c=C["events"], label="75th pct / 50 events (current)")
    te, re = fm.bins_time(T, R, dt=3 / 24, p=75)
    ax.plot(te, re, "s", ms=3.5, mfc="none", c=C["time"], label="75th pct / 3 h window")
    for tau, ls in ((0.5, ":"), (0.75, "--"), (0.9, "-.")):
        i = np.flatnonzero(np.isclose(sw["qr_pars"][:, 0], tau))[0]
        a, b = sw["qr_point"][i, :2]
        ax.plot(tt, front(a, b, tt), ls, c=C["qr"], lw=1.5, label=f"quantile regression tau={tau}")
    boot = np.array([front(a, b, tt) for a, b in mle_boot[:, :2]])
    ax.fill_between(tt, q(boot.T, 2.5), q(boot.T, 97.5), color="k", alpha=0.2, lw=0)
    ax.plot(tt, front(a_m, b_m, tt), "k-", lw=2, label=f"MLE edge R(t) (sigma={sig_m:.0f} m, k={k_m:.1f})")
    ax.set_xlabel("time since injection start [d]")
    ax.set_ylabel("distance [m]")
    if log:
        ax.set(xscale="log", yscale="log", ylim=(15, 1000))
axs[0].legend(fontsize=7, loc="upper left")
axs[0].set_title("Basel 2006: front estimators")
axs[1].set_title("same, log-log (sum model a t^1/2 + b t^7/5)")
fig.savefig(HERE / "fig1_cloud_fronts.png", dpi=200)

# %% 2. sensitivity to tuning: t_star and apparent exponent, bootstrap 68% bands

fig, axs = plt.subplots(2, 3, figsize=(13, 7), layout="constrained", sharey="row")
for row, (j, name) in enumerate(((2, "t* [d]"), (3, "apparent exponent alpha"))):
    for col, kind in enumerate(("events", "time", "qr")):
        ax = axs[row, col]
        P, B, pt = sw[f"{kind}_pars"], sw[f"{kind}_boot"], sw[f"{kind}_point"]
        if kind == "qr":
            x = P[:, 0] * 100
            lo, md, hi = q(B[:, :, j], 16), q(B[:, :, j], 50), q(B[:, :, j], 84)
            ax.fill_between(x, lo, hi, color=C["qr"], alpha=0.3, lw=0)
            ax.plot(x, md, "o-", c=C["qr"], label="Basel data (bootstrap median, 68%)")
            # synthetic with known front + Basel-like noise
            labs = list(sy["labels"])
            iq = [labs.index(f"qr ({t},)") for t in P[:, 0]]
            ax.plot(x, np.nanmedian(sy["res"][0, iq, :, j], axis=1), "x--", c="0.3",
                    label="synthetic: known front + noise")
            ax.plot(x, np.nanmedian(sy["res"][1, iq, :, j], axis=1), "+:", c="0.3",
                    label="synthetic: known front, no noise")
            ax.set_title("quantile regression, all events (no bins)")
        else:
            groups = np.unique(P[:, 0])
            cmap = plt.get_cmap("viridis", len(groups))
            for g_i, g in enumerate(groups):
                m = P[:, 0] == g
                x = P[m, 1]
                md = q(B[m, :, j], 50)
                lab = f"N={g:.0f}" if kind == "events" else f"dt={g:.0f} h"
                ax.plot(x, md, "o-", ms=3, c=cmap(g_i), label=lab)
                if (kind == "events" and g == 50) or (kind == "time" and g == 3):
                    ax.fill_between(x, q(B[m, :, j], 16), q(B[m, :, j], 84),
                                    color=cmap(g_i), alpha=0.25, lw=0)
            ax.set_title("percentile per N events" if kind == "events"
                         else "percentile per time window")
        band = ts_band if j == 2 else al_band
        ax.axhspan(*band, color="k", alpha=0.15, lw=0)
        ax.axhline(ts_m if j == 2 else al_m, c="k", lw=1.5, label="MLE edge (68%)")
        ax.set_xlabel("percentile p  /  quantile tau x 100")
        if j == 2:
            ax.set_yscale("log")
            ax.set_ylim(0.4, 40)
        else:
            ax.set_ylim(0.2, 1.2)
        if col == 0:
            ax.set_ylabel(name)
        ax.legend(fontsize=6.5, ncol=2 if kind != "qr" else 1)
fig.suptitle("Sensitivity of the fitted front to the estimator's tuning (Basel, to rate cut)")
fig.savefig(HERE / "fig2_sensitivity.png", dpi=200)

# %% 3. synthetic recovery: bias and spread of t_star per estimator

labs = list(sy["labels"])
fig, ax = plt.subplots(figsize=(11, 4.2), layout="constrained")
pos = np.arange(len(labs))
for nz, (off, col, name) in enumerate(((-0.18, "C3", "known front + Basel-like noise"),
                                       (0.18, "C0", "known front, no noise"))):
    data = [x[np.isfinite(x)] for x in sy["res"][nz, :, :, 2]]
    bp = ax.boxplot(data, positions=pos + off, widths=0.3, whis=(5, 95), showfliers=False,
                    patch_artist=True)
    for p in bp["boxes"]:
        p.set(facecolor=col, alpha=0.5)
    ax.plot([], [], "s", c=col, alpha=0.5, label=name)
ax.axhline(sy["t_star_true"], c="k", ls="--", label=f"true t* = {sy['t_star_true']:.2f} d")
ax.set_xticks(pos, [s.replace("events ", "ev N,p=").replace("time ", "win h,p=")
                    .replace("qr ", "QR ").replace("mle ()", "MLE edge") for s in labs],
              rotation=45, ha="right", fontsize=8)
ax.set_yscale("log")
ax.set_ylim(0.5, 20)
ax.set_ylabel("recovered t* [d]")
ax.set_title("Synthetic catalogues (Basel event times, 100 realisations): which estimator recovers t*?")
ax.legend(fontsize=8)
fig.savefig(HERE / "fig3_synthetic_recovery.png", dpi=200)

# %% 4. check of the MLE assumption: u = r / R(t) per time tercile, data vs model

rng = np.random.default_rng(1)
Rt = front(a_m, b_m, T)
u_dat = R / Rt
u_syn = []
for _ in range(50):
    r = Rt * rng.random(len(T)) ** (1 / (k_m + 1))
    r = np.abs(r + sig_m * rng.standard_normal(len(T)))
    o = rng.random(len(T)) < eps_m
    r[o] = rng.uniform(0, 1.2 * R.max(), o.sum())
    u_syn.append(r / Rt)
u_syn = np.array(u_syn)
edges = np.quantile(T, [0, 1 / 3, 2 / 3, 1])
fig, axs = plt.subplots(1, 3, figsize=(12, 3.6), layout="constrained", sharey=True)
uu = np.linspace(0, 2, 200)
for i, ax in enumerate(axs):
    m = (T >= edges[i]) & (T <= edges[i + 1])
    cdf_syn = np.array([np.mean(u[m][:, None] <= uu, axis=0) for u in u_syn])
    ax.fill_between(uu, q(cdf_syn.T, 2.5), q(cdf_syn.T, 97.5), color="k", alpha=0.25, lw=0,
                    label="model (95% of 50 synthetic)")
    ax.plot(uu, np.mean(u_dat[m][:, None] <= uu, axis=0), c="C3", label="Basel")
    ax.plot(uu, np.clip(uu, 0, 1) ** (k_m + 1), "k:", label="model without noise")
    ax.set_title(f"t = {edges[i]:.1f}-{edges[i + 1]:.1f} d (R ~ {np.median(Rt[m]):.0f} m)")
    ax.set_xlabel("r / R_MLE(t)")
axs[0].set_ylabel("CDF")
axs[0].legend(fontsize=7)
fig.suptitle("Is the cloud self-similar under the MLE edge model? (posterior-predictive check)")
fig.savefig(HERE / "fig4_selfsimilarity_check.png", dpi=200)
print("figures written")
