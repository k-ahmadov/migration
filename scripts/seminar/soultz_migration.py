"""ITI seminar (2026-12-14): Soultz 1993 injection rate and seismicity migration.

Two versions of the same figure, shown as a build on one slide:
(1) flow rate and event distance against time; (2) the same with the
Shapiro et al. (2002) triggering front r = sqrt(4 pi D t), with the
diffusivity they report for Soultz 1993, D = 0.05 m^2/s (not fitted here).
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from fracinj import io, paths

TOL_RED = "#EE6677"  # Paul Tol bright red, the deck's seismicity colour
DAY = 86_400
D = 0.05  # m^2/s, Shapiro et al. (2002)
SHUT_IN = 15.14  # d since the first event
T_MAX = 18.0  # d
HYDRAULIC = (
    paths.DATA / "SSFS1993-Hydraulic" / "SSFS1993-Hydraulic_september"
    / "SSFS1993-Hydraulic_september.csv"
)
CATALOGUE_T0 = pd.Timestamp("1993-09-02 16:19:11.72")  # first event, local time
OUT = paths.ROOT / "tex" / "2026-12-14_iti_seminar" / "figures"

plt.style.use("default")  # undo the global style set in fracinj/__init__.py
plt.rcParams.update(
    {
        "font.size": 9,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "legend.frameon": False,
        "savefig.dpi": 300,
    }
)

# %% data: days since the first event

hyd = pd.read_csv(HYDRAULIC, sep=";", parse_dates=["datetime"])
q = hyd["q_in_comb_max (l/s)"].to_numpy()
t_q = (hyd["datetime"] - CATALOGUE_T0).dt.total_seconds().to_numpy() / DAY
keep_q = (t_q > 0) & (t_q < T_MAX)

t_ev, r_ev = io.load("soultz")
t_ev = t_ev / DAY

# %% figures


def make_figure(with_front: bool):
    fig = plt.figure(figsize=(2.6, 2.6), layout="constrained")
    ax_q, ax_r = fig.subplots(2, 1, sharex=True, height_ratios=(1, 2))

    ax_q.plot(t_q[keep_q], q[keep_q], color="k", lw=0.8)
    ax_q.set(ylabel="Flow rate\n(l/s)", ylim=(0, 45))

    ax_r.scatter(t_ev, r_ev, s=1, color="0.6", lw=0, rasterized=True)
    if with_front:
        t = np.linspace(0, SHUT_IN, 200)
        ax_r.plot(t, np.sqrt(4 * np.pi * D * t * DAY), color=TOL_RED, lw=1.8,
                  label=r"$\ell \propto t^{1/2}$")
        ax_r.legend(loc="upper left")
    ax_r.set(
        xlabel="Time (days)",
        ylabel="Distance (m)",
        xlim=(0, T_MAX),
        ylim=(0, 1400),
    )
    return fig


for with_front, name in ((False, "soultz-migration"), (True, "soultz-migration-sqrt")):
    make_figure(with_front).savefig(OUT / f"{name}.pdf")
