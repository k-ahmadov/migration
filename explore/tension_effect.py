"""Is the tension ahead of the pressure front important for Coulomb failure?

(a) Coulomb stress change: the full -f (sigma_n - p) against the tension part
    -f sigma_n alone. Ahead of the front the tension is all there is, but it
    is ~1e-4 of the pressure term.
(b) Rate-and-state (Dieterich 1994) seismicity rate driven by each of the two,
    with a small A*sigma (favourable to the tension). The tension adds a few
    percent at most; the pressure adds orders of magnitude.
"""

import matplotlib.pyplot as plt
import numpy as np

from fracinj import io, paths
from fracinj.solvers.seismicity_rate import solve_seismicity_rate

# %%
RUN_PATH = paths.results_dir("halfspace", "ramp", "long") / "m_q-1e-13.hdf5"
run = io.read_halfspace(RUN_PATH)

# %%

f = 0.7  # friction coefficient
s0 = 1e3 / 3.15e7  # background (tectonic) stressing rate, 1 kPa/yr (Pa/s)
A_sigma = 1e4  # A * sigma (Pa); small, i.e. favourable to the tension
t_a = A_sigma / s0  # relaxation time (s)

i = 1900  # time to show
x_front = run.x_sc[np.argmax(run.p[i] < 1e3)]  # pressure front: p = 1 kPa

x_lim = (0.5 * x_front, run.params.L)  # zoom on the front

# rate-state on a coarse subset of the grid inside the zoom (the ODE is per point)
k = np.unique(np.searchsorted(run.x_sc, np.linspace(*x_lim, 150)[:-1]))
x = run.x_sc[k]

dcfs_full = -f * (run.sn[:, k] - run.p[:, k])
dcfs_tension = -f * run.sn[:, k]


def seismicity_rate(dcfs):
    """Rate normalised by the background, at time index ``i``."""
    rate = s0 + np.gradient(dcfs, run.t, axis=0).T  # (n_points, n_t)
    return solve_seismicity_rate(run.t, rate, s0, t_a).y[:, i]


R_full = seismicity_rate(dcfs_full)
R_tension = seismicity_rate(dcfs_tension)

# %%

CW, GR = 3.25, 1.618
fig = plt.figure(
    figsize=(CW, 2 * CW / GR), dpi=300, layout="constrained", clear=True, num=1
)
ax1, ax2 = fig.subplots(2, 1, sharex=True)

ax1.plot(run.x_sc, -f * (run.sn[i] - run.p[i]), "k-", label=r"$-f(\sigma_n - p)$")
ax1.plot(run.x_sc, -f * run.sn[i], "C1--", label=r"$-f\sigma_n$ (tension)")
ax1.axhline(A_sigma, color="0.5", ls=":", lw=0.8)
ax1.text(0.02, A_sigma, r"$A\sigma$", transform=ax1.get_yaxis_transform(), color="0.5", va="bottom")
ax1.set(ylabel=r"$\Delta \mathrm{CFS}$ (Pa)", yscale="log", ylim=(1, None))


ax2.plot(x, R_full - 1, "k-", label=r"$-f(\sigma_n - p)$")
ax2.plot(x, R_tension - 1, "C1--", label=r"$-f\sigma_n$ (tension)")
ax2.set(
    xlabel="Distance (m)",
    ylabel=r"Excess rate $R/r - 1$",
    yscale="log",
    xlim=x_lim,
    ylim=(1e-3, None),
)
ax2.legend(loc="center right", fontsize="small", frameon=False)

for ax in (ax1, ax2):
    ax.axvline(x_front, color="0.5", ls="--", lw=0.8, zorder=0)
ax1.text(x_front, 0.95, r" $x_p$", transform=ax1.get_xaxis_transform(), va="top", color="0.5")
fig.suptitle(rf"$t = {run.t[i] / 86400:.0f}$ days", fontsize="medium")

fig.canvas.draw_idle()
plt.pause(0.01)

# %%

# fig.savefig(paths.figure_path("tension-effect", ext="png"))
