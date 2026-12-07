"""Guglielmi et al. (Science 2015), Tournemire fault: can the radial model give the
measured fault-normal displacement from the measured injection pressure?

Model (the same physics as ``run_simulation`` with ``radial = 1``, linearised):

1. Pressure: linear radial diffusion, ``dp/dt = D (1/r) d/dr (r dp/dr)``, on
   ``[r_b, R]`` with the measured chamber pressure as a Dirichlet condition at the
   borehole wall ``r_b``. Linear, because the injectivity Q/p is nearly constant
   over the test (cubic-law opening of 0.65 mm would raise it by orders of magnitude).
   Transmissivity ``T`` and diffusivity ``D`` are fitted to the measured flow rate,
   ``Q = -2 pi r_b T dp/dr``.
2. Opening: elastic joint (normal stiffness ``k_n``) between two half-spaces,
   ``fracinj.solvers.elastic.solve_elastic_joint_axisym``, evaluated at r = 0.
   ``k_n`` is fitted to the measured normal displacement for a few ``E'``.
   (``E' -> 0`` or ``k_n L / E' -> 0`` recovers the local law v = p / k_n.)
"""

# %% data

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.linalg import solve_banded

from fracinj import paths
from fracinj.solvers.elastic import solve_elastic_joint_axisym

df = pd.read_excel(paths.DATA / "aab0476_databases1.xlsx", usecols=range(5)).dropna()
t_d = df.iloc[:, 0].to_numpy(float)  # s
q_d = df.iloc[:, 1].to_numpy(float) / 6e4  # L/min -> m^3/s
p_d = df.iloc[:, 2].to_numpy(float) * 1e5  # bar -> Pa
us_d = df.iloc[:, 3].to_numpy(float) * 1e-3  # m
un_d = df.iloc[:, 4].to_numpy(float) * 1e-3  # m
SHUT_IN = 1430.0  # s, start of the pressure decline
loading = t_d <= SHUT_IN

print("injectivity Q/p (L/min/bar):", np.round(q_d[1:] * 6e4 / (p_d[1:] / 1e5), 2)[::6])

# %% pressure: linear radial diffusion with the measured pressure at r_b

R_B = 0.05  # m, borehole radius
R_MAX = 400.0  # m, no-flux outer boundary (far beyond the front)
r = np.geomspace(R_B, R_MAX, 400)
t = np.linspace(0, t_d[-1], 2051)
p_bc = np.interp(t, t_d, p_d)

faces = 0.5 * (r[:-1] + r[1:])
edges = np.concatenate(([r[0]], faces, [r[-1]]))
area = faces / np.diff(r)  # per radian
vol = 0.5 * np.diff(edges**2)


def diffuse(D: float) -> np.ndarray:
    """Implicit Euler, Dirichlet p_bc at r_b; returns p(t, r) in Pa."""
    dt = t[1] - t[0]
    g = D * dt * area
    ab = np.zeros((3, r.size))
    ab[0, 1:] = -g / vol[:-1]
    ab[2, :-1] = -g / vol[1:]
    ab[1] = 1.0
    ab[1, :-1] += g / vol[:-1]
    ab[1, 1:] += g / vol[1:]
    ab[1, 0] = 1.0  # Dirichlet row: A[0, 0] = 1, A[0, 1] = 0
    ab[0, 1] = 0.0
    p = np.zeros((t.size, r.size))
    for n in range(1, t.size):
        rhs = p[n - 1].copy()
        rhs[0] = p_bc[n]
        p[n] = solve_banded((1, 1), ab, rhs)
    return p


def flow_rate(p: np.ndarray, T: float) -> np.ndarray:
    """Q = 2 pi r T (-dp/dr) at the first face (m^3/s)."""
    return 2 * np.pi * faces[0] * T * (p[:, 0] - p[:, 1]) / (r[1] - r[0])


# D is weakly constrained by Q (the injectivity is nearly constant): fix it, fit T
D_FIT = 0.1  # m^2/s; 0.01-1 all give a 5-10 % rms misfit in Q
p_rt = diffuse(D_FIT)
q_unit = flow_rate(p_rt, 1.0)
qu = np.interp(t_d, t, q_unit)[loading]
T_fit = qu @ q_d[loading] / (qu @ qu)
q_m = T_fit * q_unit
print(f"T = {T_fit:.3g} m^3/(Pa s), D = {D_FIT} m^2/s, sqrt(4 D t_shut-in) = {np.sqrt(4 * D_FIT * SHUT_IN):.0f} m")

# %% opening at the well: elastic joint between two half-spaces

r_u = np.linspace(0.0, 200.0, 2001)  # m, uniform (length unit of the elastic solve: 1 m)
keep = np.arange(0, t.size, 10)
p_u = np.array([np.interp(r_u, r, row, left=row[0]) for row in p_rt[keep]])
E_PRIMES = [np.inf, 50e9, 20e9, 5e9]  # Pa; inf: local law v = p / k_n
K_N = np.geomspace(1e8, 1e12, 17)  # Pa/m, scanned


def opening(k_n: float, Ep: float) -> np.ndarray:
    """Opening at r = 0 (m) at the kept times."""
    if np.isinf(Ep):
        return p_u[:, 0] / k_n
    _, V = solve_elastic_joint_axisym(r_u, p_u, Ep / (4 * k_n), r_eval=np.array([0.0]))
    return V[:, 0] / k_n  # V = k_n v / P with P = 1 Pa


def fit_k_n(Ep: float):
    """Best k_n on the grid (loading phase); returns k_n, opening, relative rms."""
    best = None
    for k_n in K_N:
        v = opening(k_n, Ep)
        rms = np.sqrt(np.mean((np.interp(t_d, t[keep], v) - un_d)[loading] ** 2)) / un_d.max()
        if best is None or rms < best[2]:
            best = (k_n, v, rms)
    return best


fits = {Ep: fit_k_n(Ep) for Ep in E_PRIMES}
for Ep, (k_n, _, rms) in fits.items():
    print(f"E' = {Ep:.3g} Pa: k_n = {k_n:.3g} Pa/m, L_k = {Ep / (4 * k_n):.3g} m, rms = {rms:.3f}")

# %% alternative: reversible joint closure + irreversible slip dilatancy, un = p/k_n + tan(psi) us

coef, *_ = np.linalg.lstsq(np.c_[p_d, us_d], un_d, rcond=None)
un_dil = np.c_[p_d, us_d] @ coef
print(f"p/k_n + tan(psi) us: k_n = {1 / coef[0]:.3g} Pa/m, tan(psi) = {coef[1]:.2f}")

# %% figure

fig, axs = plt.subplots(1, 3, figsize=(11, 3.4), layout="constrained", num=1, clear=True)

ax = axs[0]
ax.plot(t_d, p_d / 1e6, "o", ms=3, color="C0", label="p (data)")
ax.set(xlabel="t (s)", ylabel="p (MPa)")
ax2 = ax.twinx()
ax2.plot(t_d, q_d * 6e4, "s", ms=3, color="C2", label="Q (data)")
ax2.plot(t, q_m * 6e4, color="C2", lw=1, label="Q (model)")
ax2.set_ylabel("Q (L/min)")
ax.axvline(SHUT_IN, color="0.6", lw=0.8, ls=":")
ax.set_title(f"Flow: T = {T_fit:.2g} m³/(Pa s), D = {D_FIT} m²/s", fontsize=9)
ax2.legend(loc="lower right", frameon=False, fontsize=8)

ax = axs[1]
ax.plot(t_d, un_d * 1e3, "ko", ms=3, label="data")
for i, (Ep, (k_n, un_m, rms)) in enumerate(fits.items()):
    lab = "local, v = p/k_n" if np.isinf(Ep) else f"E' = {Ep / 1e9:.0f} GPa"
    ax.plot(t[keep], un_m * 1e3, color=f"C{i}", lw=1.2, label=f"{lab}, k_n = {k_n:.2g}")
ax.plot(t_d, un_dil * 1e3, "k--", lw=1, label=r"$p/k_n + \tan\psi\,u_s$")
ax.axvline(SHUT_IN, color="0.6", lw=0.8, ls=":")
ax.set(xlabel="t (s)", ylabel="normal displacement (mm)", title="Opening at the well")
ax.legend(frameon=False, fontsize=7)

ax = axs[2]
ax.plot(p_d / 1e6, un_d * 1e3, "k-o", ms=3, label="data")
for i, (Ep, (k_n, un_m, rms)) in enumerate(fits.items()):
    ax.plot(p_u[:, 0] / 1e6, un_m * 1e3, color=f"C{i}", lw=1)
ax.set(xlabel="p (MPa)", ylabel="normal displacement (mm)", title="Opening vs pressure")
ax.legend(frameon=False, fontsize=8)

fig.savefig(paths.figure_path("guglielmi_normal_displacement", subdir="guglielmi", ext="png"), dpi=200)
plt.show()
