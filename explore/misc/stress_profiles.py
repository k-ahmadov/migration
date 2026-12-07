from fractions import Fraction
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import ConnectionPatch

from fracinj import analysis, io, physics, plotting

RUN_PATH = "/home/kahmadov/phd/migration/results/halfspace/ramp/long/m_q-1e-13.hdf5"
# %%

run = io.read_halfspace(Path(RUN_PATH))
# %%
T_STAR = physics.ramp_rate_fixed_aperture_cubic(run.params).t_c  # 0.63 days
T_SOFT = 10 * T_STAR
T_RIGID = 0.5 * T_STAR
HOURS = 3600
DAYS = 86_400
KM = 1000
# %%


def tensile_profiles(t_targets):
    """Normal-stress profiles at the run times nearest t_targets, compressive part -> NaN."""
    sn = run.sn[np.searchsorted(run.t, t_targets)]
    sn[sn > 0] = np.nan
    return sn


def plot_profiles(ax, t, x, sn, span, every=3, fmt="{:.0f}"):
    """Waterfall of -sn(x), each profile offset to its time t.

    The full stress range spans `span` profile spacings; returns the stress -> time-axis scale.
    """
    norm = (np.nanmax(sn) - np.nanmin(sn)) / (span * np.diff(t).mean())
    for i, (ti, s) in enumerate(zip(t, sn)):
        trace = ti - s / norm
        ax.fill_betweenx(x, ti, trace, color="0.9", rasterized=True)
        ax.plot(trace, x, "k")
        ax.plot(
            [ti, ti], [0, x[np.argmax(~np.isnan(s))]], "k", lw=0.3
        )  # up to first tensile point
        if i % every == 0:
            ax.text(
                ti,
                -0.01,
                fmt.format(ti),
                transform=ax.get_xaxis_transform(),
                ha="center",
                va="top",
            )
    ax.set(xticks=[])
    ax.tick_params(axis="both", top=False, bottom=False, right=False, which="both")
    ax.spines[["bottom", "right", "top"]].set_visible(False)
    return norm


def plot_front(ax, t, ell, alpha):
    """Analytical front with a power-law legend entry and an inline label along the curve."""
    alpha = Fraction(alpha).limit_denominator(100)
    ax.plot(t, ell, "-", label=rf"$\ell \propto t^{{{alpha}}}$")


def scale_bar(ax, t0, norm, sn_bar):
    """Horizontal stress scale bar of sn_bar (Pa) above the axes, starting at time t0."""
    length = sn_bar / norm
    tr = ax.get_xaxis_transform()
    ax.plot(
        [t0, t0 + length],
        [1.04] * 2,
        transform=tr,
        clip_on=False,
        color="k",
        lw=1,
        solid_capstyle="butt",
        marker="|",
        ms=3,
        mew=0.8,
    )
    ax.text(
        t0 + length / 2,
        1.07,
        f"{sn_bar / 1e3:g} kPa",
        transform=tr,
        ha="center",
        va="bottom",
        fontsize="x-small",
    )
    ax.text(
        0.99 * t0,
        1.04,
        r"$-\sigma_{\mathrm{n}}$ ",
        transform=tr,
        ha="right",
        va="center",
        fontsize="x-small",
    )


# %%
# late time (soft): from T_SOFT, dropping the last step (finite-size effects)
t_soft = np.linspace(T_SOFT, run.t[-1], 21)[:-1]
sn_soft = tensile_profiles(t_soft)
soft_front = analysis.front_soft_ramp(run, stress_front=True)

# early time (rigid): up to T_RIGID, dropping t = 0 (no stress yet)
t_rigid = np.linspace(0, T_RIGID, 21)[1:]
sn_rigid = tensile_profiles(t_rigid)
rigid_front = analysis.front_rigid_ramp(run, stress_front=True)

ell = run.x_sc[np.nanargmin(run.sn, axis=1)]  # used in the last cell

# %%

CW, GR = 3.25, 1.618
fig = plt.figure(
    figsize=(2 * CW, 1.25 * CW / GR), dpi=200, layout="constrained", clear=True, num=1
)
ax_r, ax_s = fig.subplots(1, 2)

# left: early time (rigid)
t = t_rigid / HOURS
norm = plot_profiles(ax_r, t, run.x_sc / KM, sn_rigid, span=1.0, every=4, fmt="{:.1f}")
plot_front(
    ax_r, rigid_front.t / HOURS, rigid_front.analytical() / KM, rigid_front.alpha_ana
)
scale_bar(ax_r, t[-1], norm, float(f"{np.nanmax(-sn_rigid) / 1:.0e}"))
ax_r.set(ylabel="Distance $x$ (km)", ylim=(0, 0.2), xlim=(0, 1.06 * t[-1]))
ax_r.text(
    0.5, -0.10, "Time $t$ (hours)", transform=ax_r.transAxes, ha="center", va="top"
)
ax_r.annotate(
    r"(a) Early-time",
    (0, 1.05),
    xycoords="axes fraction",
    bbox={"facecolor": "white", "edgecolor": "none", "pad": 0},
)
# right: late time (soft)
t = t_soft / DAYS
norm = plot_profiles(ax_s, t, run.x_sc / KM, sn_soft, span=1.5)
plot_front(
    ax_s, soft_front.t / DAYS, soft_front.analytical() / KM, soft_front.alpha_ana
)
scale_bar(ax_s, t[-1], norm, float(f"{np.nanmax(-sn_soft) / 1:.0e}"))
ax_s.set(
    ylabel="Distance $x$ (km)", ylim=(0, run.params.L / KM), xlim=(t[0] - 1.2, None)
)
ax_s.text(
    0.45, -0.10, "Time $t$ (days)", transform=ax_s.transAxes, ha="center", va="top"
)
ax_s.annotate(
    r"(b) Late-time",
    (0, 1.05),
    xycoords="axes fraction",
    bbox={"facecolor": "white", "edgecolor": "none", "pad": 0},
)

# zoom lines: (a)'s right corners -> (a)'s distance range on (b)'s left axis
for y in (0, 1):
    fig.add_artist(
        ConnectionPatch(
            (0.95, y),
            (0, y * ax_r.get_ylim()[1]),
            ax_r.transAxes,
            ax_s.get_yaxis_transform(),
            color="k",
            lw=0.3,
        )
    )

for ax in (ax_r, ax_s):
    ax.legend(
        frameon=True,
        framealpha=1,
        edgecolor="k",
        fancybox=False,
        loc="upper left",
        linewidth=0.3,
    )
fig.canvas.draw_idle()
plt.pause(0.01)
# plotting.save_figure(fig, "stress-profiles-early-late", ext="pdf")


# %%

CW, GR = 3.4, 1.618
fig = plt.figure(
    figsize=(CW, CW / GR), dpi=150, layout="constrained", clear=True, num=2
)
ax = fig.subplots()
ax.plot(run.t / T_STAR, ell, "C6.", ms=1)
ax.plot(rigid_front.t / T_STAR, rigid_front.analytical())
ax.plot(soft_front.t / T_STAR, 1.09 * soft_front.analytical())
ax.set(
    xlabel="x label",
    ylabel="y label",
    xscale="log",
    yscale="log",
    title="title",
)
fig.canvas.draw_idle()
plt.pause(0.01)
