"""ITI seminar (2026-12-14): when does a fracture switch from rigid to soft?

Peak tensile stress at the front, max(-sigma_n), from the semi-analytical solution
(constant pressure P_0 = 9 MPa, E' = 64 GPa, w_i = 0.1 mm, mu = 1 mPa s, t = 3 s),
swept over k_n, against the scaling law

    max(-sigma_n) ~ E' P_0 mu^1/2 / (alpha_p k_n^3/2 w_i^3/2 t^1/2),  alpha_p = 7.5.

Regimes: soft max(-sigma_n) > 3 bar, rigid < 1 bar, transition in between, i.e.
k_n between k(3 bar) and k(1 bar). Then the same bands on measured fracture
stiffness vs length (Hobday & Worthington 2012, digitised).

Sources (in ~/phd/coupling): the sweep values below are copied from
parameter-sensitivity/data.pkl (results["soft"]["kn"]; it needs joblib);
the field data are read from data/hobday-worthington-stiffness-data.csv.

Writes transition-peaks.pdf and transition-field.pdf.
Usage: python scripts/seminar/transition_stiffness.py [out_dir]  (default: deck figures/)
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from fracinj import paths

TOL_BLUE = "#4477AA"
TOL_RED = "#EE6677"
TOL_GREEN = "#228833"
GRAY = "0.8"
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else (
    paths.ROOT / "tex" / "2026-12-14_iti_seminar" / "figures")
FIELD = Path.home() / "phd" / "coupling" / "data" / "hobday-worthington-stiffness-data.csv"

E_, P0, W_I, MU, T, ALPHA_P = 64e9, 9e6, 1e-4, 1e-3, 3.0, 7.5
KN = np.array([15, 25, 40, 60, 80, 100, 125, 150, 175, 200, 250, 300])  # GPa/m
PEAK = np.array([6.031, 3.389, 1.774, 0.96, 0.613, 0.429,  # bar
                 0.305, 0.229, 0.178, 0.144, 0.102, 0.076])
SOFT, RIGID = 3.0, 1.0  # bar


def peak(kn):  # scaling law, kn in GPa/m -> bar
    return E_ * P0 * MU**0.5 / (ALPHA_P * (kn * 1e9 * W_I) ** 1.5 * T**0.5) / 1e5


def stiffness(sn):  # inverse: bar -> GPa/m
    return (E_ * P0 * MU**0.5 / (ALPHA_P * sn * 1e5 * W_I**1.5 * T**0.5)) ** (2 / 3) / 1e9


K_SOFT, K_RIGID = stiffness(SOFT), stiffness(RIGID)  # ~28 and ~58 GPa/m
print(f"transition: {K_SOFT:.0f}-{K_RIGID:.0f} GPa/m")

plt.style.use("default")  # undo the global style set in fracinj/__init__.py
plt.rcParams.update({"font.size": 8, "axes.spines.top": False,
                     "axes.spines.right": False, "savefig.dpi": 300})

# peak tensile stress vs k_n
fig, ax = plt.subplots(figsize=(2.3, 1.6), layout="constrained")
ax.axhspan(SOFT, 7, color=TOL_RED, alpha=0.25, lw=0)
ax.axhspan(RIGID, SOFT, color=GRAY, alpha=0.5, lw=0)
ax.axhspan(0, RIGID, color=TOL_GREEN, alpha=0.2, lw=0)
k = np.linspace(12, 310, 300)
ax.plot(k, peak(k), "--", color=TOL_BLUE, lw=1.5, label="scaling law")
ax.plot(KN, PEAK, "kx", ms=4, label="semi-analytical")
ax.text(290, 3.2, "soft", color=TOL_RED, ha="right", va="bottom", fontweight="bold")
ax.text(290, 0.35, "rigid", color=TOL_GREEN, ha="right", va="bottom", fontweight="bold")
ax.set(xlabel=r"$k_n$ (GPa/m)", ylabel=r"$\max(-\sigma_n)$ (bar)", xlim=(0, 310),
       ylim=(0, 7))
ax.legend(frameon=False, loc="upper right", bbox_to_anchor=(1, 0.92), fontsize=7)
fig.savefig(OUT / "transition-peaks.pdf")
plt.close(fig)

# field data: stiffness vs fracture length
length, kn = np.loadtxt(FIELD, delimiter=",", skiprows=1).T
fig, ax = plt.subplots(figsize=(2.3, 1.6), layout="constrained")
ax.axhspan(1, K_SOFT, color=TOL_RED, alpha=0.25, lw=0)
ax.axhspan(K_SOFT, K_RIGID, color=GRAY, alpha=0.5, lw=0)
ax.axhspan(K_RIGID, 1e6, color=TOL_GREEN, alpha=0.2, lw=0)
ax.plot(length, kn / 1e9, "o", color=TOL_BLUE, ms=3, mew=0)
ax.text(3e-2, 12, "soft", color=TOL_RED, va="center", fontweight="bold")
ax.text(3e2, 5e4, "rigid", color=TOL_GREEN, ha="right", va="center", fontweight="bold")
ax.set(xscale="log", yscale="log", xlim=(2e-2, 4e2), ylim=(3, 2e5),
       xlabel="Fracture length (m)", ylabel=r"$k_n$ (GPa/m)")
fig.savefig(OUT / "transition-field.pdf")
plt.close(fig)
