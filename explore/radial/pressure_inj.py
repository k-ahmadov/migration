"""Dimensionless injection-point pressure of the radial ramp runs, with asymptotes.

Radial counterpart of ``explore/ramp_injection/pressure_inj.py``. Intrinsic
scales as in ``explore/radial/dimensionless.py``:

    t_* = k w_i^4 / m_pq,   x_* = sqrt(D t_*),   p_c = k_n w_i,

with k = k_n / (12 mu), D = k w_i^3, m_pq = m_q / (2 pi). A point source makes
the pressure log-singular, so p_inj is read at the effective well radius of the
source cell, r_w = e^-2 dr, and the asymptotes carry logs of rho = r_w / x_*:

    rigid (t << t_*):  p = (t/2) [ln(4 t / rho^2) - gamma - 1]
    soft  (t >> t_*):  p = t^(1/4) [(7/2) ln t - 4 ln rho + C]^(1/4)

(no fitting; C from the n = 3 similarity solution). The soft branch is the
aperture w / w_i with w_i neglected, as the planar soft asymptote; the
overpressure (w - w_i) / w_i would subtract 1, which makes the branch cross
zero at early times and the harmonic sum singular. Where the log bracket is
negative (early, small rho) the soft branch is undefined and the harmonic sum
is the rigid branch. rho differs per run, so
each run has its own pair of asymptotes. As in the planar case the rigid
branch grows faster (~t vs ~t^(1/4)), the runs follow the smaller one, and the
harmonic sum 1/p = 1/p_rigid + 1/p_soft is the composite.
"""

import matplotlib.pyplot as plt
import numpy as np

from fracinj import io, paths, physics, plotting
from fracinj.solvers import similarity

MQ_VALUES = np.geomspace(1e-14, 1e-9, 6)
RESULT_DIR = paths.results_dir("halfspace", "radial", "ramp_sweep")
MARKERS = ["o", "s", "^", "D", "v", "p", "<", ">"]


def intrinsic_scales(p) -> tuple[float, float]:
    """(t_*, x_*) of the radial ramp."""
    k = physics.mobility(p)
    m_pq = p.m_q / (2 * np.pi)
    t_s = k * p.w_i**4 / m_pq
    return t_s, np.sqrt(physics.diffusivity(p) * t_s)


# %% data

runs = [io.read_halfspace(RESULT_DIR / f"m_q-{m_q:.0e}.hdf5") for m_q in MQ_VALUES]
scales = [intrinsic_scales(run.params) for run in runs]

series = []  # (t / t_*, p_inj / (k_n w_i)) per run
rhos = []  # r_w / x_* per run
for run, (t_s, x_s) in zip(runs, scales):
    x, p = io.sort_fields(run.x_sc, run.p)
    keep = run.t > 0
    series.append((run.t[keep] / t_s, p[keep, 0] / (run.params.k_n * run.params.w_i)))
    rhos.append(np.exp(-2) * (x[1] - x[0]) / x_s)

# %% asymptotes (log-corrected, at r_w) and their harmonic sum

soft = similarity.solve(n=3, bc="neumann", i=1, geometry="radial")
z0 = soft.zeta[0]
C_SOFT = float(soft(z0)[0]) ** 4 + 4 * np.log(z0)  # theta^4 ~ C - 4 ln zeta


def p_rigid(t, rho):
    return t / 2 * (np.log(4 * t / rho**2) - np.euler_gamma - 1)


def p_soft(t, rho):
    """Soft branch; NaN where the log bracket is negative (branch undefined)."""
    bracket = 3.5 * np.log(t) - 4 * np.log(rho) + C_SOFT
    return np.where(bracket > 0, t**0.25 * np.abs(bracket) ** 0.25, np.nan)


def p_harmonic(t, rho):
    """1/p = 1/p_rigid + 1/p_soft; the rigid branch alone where p_soft is undefined."""
    return 1 / (1 / p_rigid(t, rho) + np.nan_to_num(1 / p_soft(t, rho)))


# %% figure

CW, GR = 3.25, 1.618
fig = plt.figure(
    figsize=(1.4 * CW, 1.5 * CW / GR), dpi=300, layout="constrained", clear=True, num=1
)
ax = fig.subplots()

run_handles, l_rigid, l_soft, l_harm = [], None, None, None
for i, ((t, p), rho, run) in enumerate(zip(series, rhos, runs)):
    (h,) = ax.plot(
        t,
        p,
        marker=MARKERS[i % len(MARKERS)],
        mfc="k" if i % 2 == 0 else "none",
        mec="k",
        mew=0.6,
        ms=3,
        ls="none",
        markevery=0.08,
        label=rf"${plotting.sci_latex(run.params.m_q)}$",
    )
    run_handles.append(h)

    t_line = np.geomspace(t[0], t[-1], 200)
    (l_rigid,) = ax.plot(
        t_line, p_rigid(t_line, rho), color="tab:gray", ls=":", lw=0.8,
        label=r"Rigid, $\propto \hat t \ln(\hat t/\rho^2)$",
    )
    (l_soft,) = ax.plot(
        t_line, p_soft(t_line, rho), color="tab:gray", ls="--", lw=0.8,
        label=r"Soft, $\propto \hat t^{1/4} \ln^{1/4}(\hat t^{7/2}/\rho^4)$",
    )
    (l_harm,) = ax.plot(
        t_line, p_harmonic(t_line, rho), color="C0", lw=1.0, label="Harmonic sum"
    )

ax.axvline(1, color="0.3", lw=0.6)

_, p_all = np.concatenate([s for s, _ in series]), np.concatenate([p for _, p in series])
ax.set(
    xscale="log",
    yscale="log",
    ylim=(p_all.min() / 2, p_all.max() * 2),
    xlabel=r"Dimensionless time $\hat t = t / t_*$",
    ylabel=r"Dimensionless pressure $\hat p = p_\mathrm{inj} / k_n w_i$",
)
ax.legend(handles=[l_rigid, l_soft, l_harm], loc="upper left", fontsize="x-small")
fig.legend(
    handles=run_handles,
    loc="outside upper center",
    ncols=3,
    frameon=False,
    fontsize="x-small",
    title=r"$m_q$ (m$^3$/s$^2$)",
    title_fontsize="x-small",
)

fig.canvas.draw_idle()
plt.pause(0.01)

# %%

# plotting.save_figure(fig, "radial-ramp-inj-pressure", ext="pdf")
