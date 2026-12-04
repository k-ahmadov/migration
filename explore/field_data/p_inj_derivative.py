"""Time derivative of the fluid pressure at the injection point."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from fracinj import analysis, io, paths, physics

# %%

RUN_PATH = paths.results_dir("halfspace", "ramp", "long") / "m_q-1e-13.hdf5"
run = io.read_halfspace(RUN_PATH)

# %%
t = run.t
_, p = io.sort_fields(run.x_sc, run.p)
dpdt = np.gradient(p[:, 0], t)  # handles the non-uniform time steps
t_c = physics.cubic_scales(run.params).t_c

# Asymptotes p_inj = A t^alpha  ->  dp/dt = alpha A t^(alpha - 1)
rig = analysis.p_inj_rigid_ramp(run)
soft = analysis.p_inj_soft_ramp(run)
dpdt_rig = rig.alpha_ana * rig.A_ana * t ** (rig.alpha_ana - 1)
dpdt_soft = soft.alpha_ana * soft.A_ana * t ** (soft.alpha_ana - 1)

# %%

CW, GR = 3.25, 1.618
fig, ax = plt.subplots(figsize=(CW, CW / GR), dpi=300, layout="constrained")
ax.loglog(t, dpdt, label="Numerical")
ax.loglog(t, dpdt_rig, "k--", lw=0.8, label=r"Rigid, $t^{1/2}$")
ax.loglog(t, dpdt_soft, "k:", lw=0.8, label=r"Soft, $t^{-2/5}$")
ax.axvline(t_c, color="0.6", lw=0.8, label="$t_c$")
ax.set(ylim=(0.5 * dpdt.min(), 5 * dpdt.max()), xlabel="Time (s)", ylabel=r"$\mathrm{d}p_\mathrm{inj}/\mathrm{d}t$ (Pa/s)")
ax.legend(frameon=False)
plt.show()

# %%


def bourdet(t, p, L):
    """Bourdet derivative dp/d(ln t), smoothed over ``L`` in ln t.

    Weighted mean of the slopes to the first points at least ``L`` away on
    either side. NaN where there is no such point (within ``L`` of the ends).
    """
    x = np.log(t)
    out = np.full(len(t), np.nan)
    for j in range(len(t)):
        a = np.searchsorted(x, x[j] - L, side="right") - 1
        b = np.searchsorted(x, x[j] + L, side="left")
        if a < 0 or b >= len(t):
            continue
        dx1, dx2 = x[j] - x[a], x[b] - x[j]
        s1, s2 = (p[j] - p[a]) / dx1, (p[b] - p[j]) / dx2
        out[j] = (s1 * dx2 + s2 * dx1) / (dx1 + dx2)
    return out


# %% Basel 2006: derivative of the wellhead pressure, injection phase

hyd = pd.read_csv(paths.DATA / "basel1_2006_digitized_WHP_and_rate.csv", comment="#")
hyd = hyd[hyd["phase"] == "injection"]
t_basel = hyd["hours_since_injection_start"].to_numpy()  # h
whp = hyd["whp_bar"].to_numpy()  # bar
dwhp_dt = np.gradient(whp, t_basel)  # bar/h

fig2, ax = plt.subplots(figsize=(CW, CW / GR), dpi=300, layout="constrained")
ax.plot(t_basel / 24, dwhp_dt, lw=0.8)
ax.axhline(0, color="0.6", lw=0.8)
ax.set(
    xlabel="Time since injection start (days)",
    ylabel=r"$\mathrm{d}(\mathrm{WHP})/\mathrm{d}t$ (bar/h)",
)
plt.show()

# %% Basel 2006: Bourdet derivative, without the stops and the rate cut
# (zero-rate samples and everything after the first drop below 0.7 x peak rate
# following the peak, as in explore/basel/basel_whp.py)

L_SMOOTH = 0.3  # smoothing window in ln t

q = hyd["flow_rate_Lpm"].to_numpy()
i_peak = np.argmax(q)
rate_cut = t_basel[i_peak:][q[i_peak:] < 0.7 * q[i_peak]].min()
keep = (q > 0) & (t_basel < rate_cut)
t_b, whp_b = t_basel[keep], whp[keep]
dwhp_dlnt = bourdet(t_b, whp_b, L_SMOOTH)

fig3, ax = plt.subplots(figsize=(CW, CW / GR), dpi=300, layout="constrained")
pos = dwhp_dlnt > 0
ax.loglog(t_b[pos] / 24, dwhp_dlnt[pos], ".", ms=2, label="Positive")
neg = dwhp_dlnt < 0
ax.loglog(t_b[neg] / 24, -dwhp_dlnt[neg], ".", ms=2, color="r", label="Negative (abs.)")
ax.set(
    xlabel="Time since injection start (days)",
    ylabel=r"$\mathrm{d}(\mathrm{WHP})/\mathrm{d}\ln t$ (bar)",
)
ax.legend(frameon=False)
plt.show()
