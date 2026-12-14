"""ITI seminar (2026-12-14): the stress front, and its dimensionless migration.

3DEC runs in ``results/3dec/constant-pressure`` (plane strain, Delta P = 9 MPa),
rigid (k_n = 2000 GPa/m) and soft (k_n = 30 GPa/m).

cp-front-definition.pdf
    Soft run at a few times: pressure (left axis) and tensile stress -Delta sigma_n
    (twin axis). The front ell(t) is the position of the tensile stress peak
    (``detection.find_stress_front``).

cp-front-dimensionless-<b>.pdf
    Linear (left) and log-log (right) axes, same data; one file per slide build,
    b = 0 linear only, 1 + log-log:
    ell / L against t / t_c for both runs, with the constant-pressure (constant
    injection aperture) scales of ``physics.constant_aperture``:

        w_inj = w_i + Delta P / k_n,   D = k_n w_inj^3 / (12 mu),   t_c = L^2 / D.

    Then ell / L = zeta_f (t / t_c)^(1/2), with no fitting:
      rigid: zeta_f = 2.32, the tensile peak of the stress induced by the linear
             (erfc) pressure, ``closed_form.rigid_stress_front("dirichlet")``;
      soft:  zeta_f = aperture front of the n = 3 similarity solution with
             theta_inf = w_i / w_inj (first point back within 3 % of w_i).
    Rigid points stop once its pressure reaches 0.1 % of Delta P at x = L; soft ones once the
    peak reaches L (``find_stress_front``).

Usage: python scripts/seminar/cp_stress_front.py [out_dir]  (default: deck figures/)
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from fracinj import detection, io, paths, physics
from fracinj.solvers import closed_form, similarity

TOL_BLUE = "#4477AA"
TOL_RED = "#EE6677"
RESULTS = paths.results_dir("3dec", "constant-pressure")
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else (
    paths.ROOT / "tex" / "2026-12-14_iti_seminar" / "figures")
DEF_TIMES = (2.0, 10.0, 30.0)  # s, soft run
SHADES = (0.35, 0.65, 1.0)  # alpha, early -> late

plt.style.use("default")  # undo the global style set in fracinj/__init__.py
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "savefig.dpi": 300})


def load(name):
    run = io.read_pickle(RESULTS / f"{name}.pkl")
    x, p = io.sort_fields(run.x_sc, run.p)
    _, sn = io.sort_fields(run.x_sc, run.sn)
    return run, x, p, sn


# %% front definition: soft run

run, x, p, sn = load("soft")
fig, ax = plt.subplots(figsize=(3.6, 2.0), layout="constrained")
tw = ax.twinx()
for t, a in zip(DEF_TIMES, SHADES):
    i = np.argmin(np.abs(run.t - t))
    k = np.argmin(sn[i])  # most tensile point
    ax.plot(x, p[i] / 1e6, color=TOL_BLUE, alpha=a, lw=1.5)
    tw.plot(x, -sn[i] / 1e6, color=TOL_RED, alpha=a, lw=1.5)
    tw.plot(x[k], -sn[i, k] / 1e6, "o", ms=5, mfc="k", mec="white", zorder=5)
    tw.plot([x[k]] * 2, [-0.1, -sn[i, k] / 1e6], ":", color="k", lw=0.8)
    tw.text(x[k], -sn[i, k] / 1e6 + 0.015, f"{t:g} s", ha="center", va="bottom",
            fontsize=8)
ax.set(xlim=(0, 100), xlabel="Distance (m)", ylim=(-3.2, 9.6), yticks=(0, 3, 6, 9))
ax.set_ylabel("Pressure (MPa)", color=TOL_BLUE)
ax.tick_params(axis="y", colors=TOL_BLUE)
ax.spines["left"].set_color(TOL_BLUE)
tw.set_ylim(-0.1, 0.3)  # zeros aligned with the pressure axis
tw.set_ylabel(r"$-\Delta\sigma_n$ (MPa)", color=TOL_RED)
tw.tick_params(axis="y", colors=TOL_RED)
tw.spines["right"].set_color(TOL_RED)
fig.savefig(OUT / "cp-front-definition.pdf")
plt.close(fig)

# %% dimensionless front, both runs

fig, (ax_lin, ax) = plt.subplots(1, 2, figsize=(5.6, 2.3), layout="constrained")
t_line = np.geomspace(4e-4, 2, 50)
t_max = 0.0  # last plotted t_hat, for the linear x range
for name, mfc in (("rigid", "none"), ("soft", "k")):
    run, x, p, sn = load(name)
    prm = run.params
    w_inj = prm.w_i + prm.DP / prm.k_n
    sc = physics.characteristic_scales(
        "aperture", "length", L=prm.L, a=physics.mobility(prm), w_0=w_inj, n=3)
    ell, n_keep = detection.find_stress_front(x, sn, prm.L)
    if name == "rigid":  # pressure reaches x = L: the boundary takes over
        n_keep = min(n_keep, int(np.argmax(p[:, -1] > 1e-3 * prm.DP)))
        zeta_f = closed_form.rigid_stress_front("dirichlet")
    else:
        f = prm.w_i / w_inj
        sol = similarity.solve(3, "dirichlet", theta_inf=f, zeta_max=4)
        theta = (sol.theta - f) / (1 - f)
        zeta_f = sol.zeta[np.argmax(theta < 0.03)]
    t_hat, ell_hat = run.t[:n_keep] / sc.t_c, ell[:n_keep] / prm.L
    j = np.unique(np.searchsorted(t_hat, np.geomspace(t_hat[0], t_hat[-1], 30)))
    j = j[j < n_keep]  # markers evenly spaced in log t
    ax.plot(t_hat[j], ell_hat[j], "o", ms=3.5, mfc=mfc, mec="k", mew=0.7)
    ax.plot(t_line, zeta_f * np.sqrt(t_line), "--", color=TOL_BLUE, lw=1.2, zorder=-1)
    jl = np.unique(np.searchsorted(t_hat, np.linspace(t_hat[0], t_hat[-1], 15)))
    jl = jl[jl < n_keep]  # markers evenly spaced in t on the linear axes
    ax_lin.plot(t_hat[jl], ell_hat[jl], "o", ms=3.5, mfc=mfc, mec="k", mew=0.7,
                label=f"{name} (3DEC)")
    ax_lin.plot(np.r_[0, t_line], zeta_f * np.sqrt(np.r_[0, t_line]), "--",
                color=TOL_BLUE, lw=1.2, zorder=-1)
    t_max = max(t_max, t_hat[j][-1])
    print(f"{name}: t_c = {sc.t_c:.3g} s, zeta_f = {zeta_f:.3f}, "
          f"t_hat {t_hat[0]:.2g}-{t_hat[-1]:.2g}")
    above = name == "rigid"  # rigid label above its line, soft below
    t_lab = 1.5 if above else 0.03
    ax.text(t_lab, zeta_f * np.sqrt(t_lab) * (1.15 if above else 0.7),
            rf"${zeta_f:.2f}\,\hat{{t}}^{{1/2}}$", color=TOL_BLUE,
            ha="right" if above else "left", va="bottom" if above else "top",
            fontsize=11)

ax.set(xscale="log", yscale="log", xlim=(4e-4, 2), ylim=(1e-2, 4),
       xlabel=r"$\hat t = t / t_*$", ylabel=r"$\hat\ell = \ell / L$")
ax_lin.legend(frameon=False, loc="lower right", fontsize=11)  # empty below the soft curve
ax_lin.set(xlim=(0, 1.05 * t_max), ylim=(0, 1.05), xticks=(0, 0.4, 0.8), yticks=(0, 0.5, 1), xlabel=r"$\hat t = t / t_*$",
           ylabel=r"$\hat\ell = \ell / L$")
ax_lin.spines["right"].set_visible(False)
ax.spines["right"].set_visible(False)
for a in (ax_lin, ax):
    a.xaxis.label.set_size(11)
    a.yaxis.label.set_size(11)
    a.tick_params(labelsize=11)
# freeze the layout with both panels in place, so the builds overlay exactly
fig.canvas.draw()
fig.set_layout_engine("none")
for build in (0, 1):
    ax.set_visible(build == 1)
    fig.savefig(OUT / f"cp-front-dimensionless-{build}.pdf")
plt.close(fig)
