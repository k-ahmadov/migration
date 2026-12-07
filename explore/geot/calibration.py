"""Soultz 1993: calibration of the radial model, misfit against the pressure offset p0.

``explore/field_data/soultz/joint_fit.py`` up to its simulation cell is run here
(the closed-form surrogate fitted for each fixed p0), then its simulated sets
(``soultz_joint_fit_shut_in``, p0 = 0, 55, 70 bar scan sets) are scored.

(a) surrogate: rms log misfit of the front envelope and of the WHP for each
    fixed p0 (k_n, w_i, m re-fitted at each): without an offset the model
    misses both; the fit improves steadily with p0.
(b) simulations: profile of chi^2 in p0. For each simulated set, the front
    misfit is fixed and the WHP misfit is a function of p0 (the offset is added
    to the simulated pressure). chi^2 = sum over the two data sets of
    N_eff rms^2 / sigma^2, sigma = rms of that data set at the best fit,
    N_eff = N (1 - r) / (1 + r) with r the lag-1 autocorrelation of the best-fit
    residuals. Delta chi^2 <= 3.84: offsets compatible at 95 % (one parameter).
    Caveat: only three parameter sets are simulated and k_n, w_i, m are not
    re-fitted along p0, so the accepted band (63-65 bar) is narrower than a true
    profile would give; it is a check of the lowest offset, not its uncertainty.
"""

import matplotlib.pyplot as plt
import numpy as np

from fracinj import analysis, io, paths, plotting

SOURCE = paths.ROOT / "explore" / "field_data" / "soultz" / "joint_fit.py"
ns = {}
exec(SOURCE.read_text().split("# %% 3. radial simulations")[0], ns)
plotting.use_engineering_style()  # after joint_fit's imports, which load the global style

t_front, x_front, t_p, p_obs = ns["t_front"], ns["x_front"], ns["t_p"], ns["p_obs"]
scan, SIMULATED, SIM_DIR = ns["scan"], ns["SIMULATED"], ns["SIM_DIR"]
DELTA_CHI2 = 3.84
P0_GRID = np.linspace(0, 100, 401)  # bar


def rms(r):
    return np.sqrt(np.mean(r**2))


def lag1(r):
    return np.corrcoef(r[:-1], r[1:])[0, 1]


# %% (a) surrogate scan

p0_scan = np.array(sorted(scan))
rms_f = np.array([rms(np.log(x_front) - np.log(ns["front"](scan[p], t_front))) for p in p0_scan])
rms_p = np.array([rms(np.log(p_obs) - np.log(ns["pressure"](scan[p], t_p))) for p in p0_scan])

# %% (b) simulations: residuals as a function of p0

sims = {}
for p0_set in SIMULATED:
    run = io.read_halfspace(SIM_DIR / f"scan-p0-{p0_set}bar.hdf5")
    fr, pi = analysis.analyze_front(run, stress_front=True), analysis.analyze_p_inj(run)
    ok = fr.t > 0
    r_f = np.log(x_front) - np.log(np.interp(t_front, fr.t[ok], fr.y[ok]))
    dp = np.interp(t_p, pi.t, pi.y)
    r_p = np.log(p_obs)[None, :] - np.log(dp[None, :] + P0_GRID[:, None] * 1e5)  # (p0, t)
    sims[p0_set] = (r_f, r_p)

# best fit, its sigma and effective N per data set: start from the unweighted
# misfit, then take the chi^2 minimum until the best fit no longer changes
score = {s: rms(r_f) ** 2 + np.mean(r_p**2, axis=1) for s, (r_f, r_p) in sims.items()}
best = None
for _ in range(10):
    best_set = min(score, key=lambda s: score[s].min())
    i_best = int(np.argmin(score[best_set]))
    if best == (best_set, i_best):
        break
    best = (best_set, i_best)
    r_f_best, r_p_best = sims[best_set][0], sims[best_set][1][i_best]
    sig_f, sig_p = rms(r_f_best), rms(r_p_best)
    n_f = len(r_f_best) * (1 - lag1(r_f_best)) / (1 + lag1(r_f_best))
    n_p = len(r_p_best) * (1 - lag1(r_p_best)) / (1 + lag1(r_p_best))
    score = {
        s: n_f * rms(r_f) ** 2 / sig_f**2 + n_p * np.mean(r_p**2, axis=1) / sig_p**2
        for s, (r_f, r_p) in sims.items()
    }
chi2 = score
chi2_min = min(c.min() for c in chi2.values())
profile = np.min([c for c in chi2.values()], axis=0) - chi2_min
p0_low = P0_GRID[np.argmax(profile <= DELTA_CHI2)]
print(
    f"best: p0 = {P0_GRID[i_best]:.0f} bar on the {best_set} bar set; "
    f"N_eff front {n_f:.1f} of {len(r_f_best)}, WHP {n_p:.1f} of {len(r_p_best)}; "
    f"lowest p0 with Delta chi^2 <= {DELTA_CHI2}: {p0_low:.0f} bar"
)

# %% figure

fig = plt.figure(
    figsize=(plotting.DOUBLE_COLUMN, 0.4 * plotting.DOUBLE_COLUMN),
    layout="constrained",
    clear=True,
    num=1,
)
ax_a, ax_b = fig.subplots(1, 2)

ax_a.plot(p0_scan, rms_f, "o-", color="C0", label="Seismicity front")
ax_a.plot(p0_scan, rms_p, "s-", color="C1", label="Wellhead pressure")
ax_a.set(xlabel="Pressure offset $p_0$ (bar)", ylabel="rms log misfit", ylim=(0, None))
ax_a.legend(loc="upper right")
ax_a.set_title("(a) Closed-form surrogate, refitted at each $p_0$", loc="left")

colors = {0: "C2", 55: "C3", 70: "C4"}
for s, c in chi2.items():
    ax_b.plot(P0_GRID, c - chi2_min, color=colors.get(s, "k"), lw=1, alpha=0.6,
              label=f"Simulation of the {s} bar set")
ax_b.plot(P0_GRID, profile, color="k", lw=1.8, label="Profile (best set)")
ax_b.axhline(DELTA_CHI2, color="k", ls="--", lw=0.8)
ax_b.text(99, DELTA_CHI2 * 1.15, r"$\Delta\chi^2 = 3.84$ (95 %)", fontsize=7, ha="right")
ax_b.axvspan(p0_low, P0_GRID[np.flatnonzero(profile <= DELTA_CHI2).max()], color="C3", alpha=0.12)
ax_b.set(xlabel="Pressure offset $p_0$ (bar)", ylabel=r"$\Delta\chi^2$", yscale="log",
         ylim=(0.1, 1e7), xlim=(0, 100))
ax_b.legend(loc="upper left", fontsize=6.5)
ax_b.set_title("(b) Full simulations, profile in $p_0$", loc="left")

fig.canvas.draw_idle()
plt.pause(0.01)

# %%

plotting.save_figure(fig, "calibration", ext="pdf", subdir="geot/explore")
