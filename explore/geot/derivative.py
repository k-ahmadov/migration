"""Soultz 1993: pressure-derivative (Bourdet) diagnostic plot, data vs the radial model.

Log-log plot of the overpressure Delta p and of its Bourdet derivative
dDelta p / d ln t against time, the standard well-test diagnostic. The
derivative does not see a constant offset, so unlike Delta p = WHP - P0 it is
free of the offset P0 of the model fit: it tests the model's *shape* alone.

Model, closed form and linear diffusion as ``scripts/geot/fig4_soultz.py`` (its
data and model cells are run here). Expected derivative slopes on the ramp:
rigid ~ t ln t -> derivative slope ~1, soft ~ t^(1/4) -> slope ~1/4.

Data: hourly medians of WHP while injecting, up to shut-in. Derivative after
Bourdet et al. (1989), smoothed over L_SMOOTH in ln t
(``explore/field_data/p_inj_derivative.py``). The rate steps make the data
derivative jump: each step is a new transient, which a ramp model smooths over.
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from fracinj import paths, plotting

SOURCE = paths.ROOT / "scripts" / "geot" / "fig4_soultz.py"
ns = {}
exec(SOURCE.read_text().split("# %% figure")[0], ns)  # data, model cells and style

DAY = 86_400
L_SMOOTH = 0.5  # smoothing window in ln t (data; the model uses L_SMOOTH / 4)
BIN = 1 / 24  # d: hourly medians
P0, FIT_END = ns["P0"], ns["FIT_END"]


def bourdet(t, p, L):
    """Bourdet derivative dp/d(ln t), smoothed over ``L`` in ln t (NaN near the ends)."""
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


# %% data: hourly medians while injecting, up to shut-in

t_q, whp = ns["t_q"], ns["whp"]
win = ns["show"] & (t_q < FIT_END)
med = (
    pd.DataFrame({"bin": np.floor(t_q[win] / BIN), "t": t_q[win], "p": whp[win]})
    .groupby("bin")
    .median()
)
t_d, p_d = med["t"].to_numpy(), med["p"].to_numpy()
der_d = bourdet(t_d, p_d, L_SMOOTH)

# %% model, closed form, linear diffusion (derivatives on their own time grids)

t_m, dp_m = ns["t_p"], ns["p_m"] - P0  # simulated overpressure (bar)
der_m = bourdet(t_m, dp_m, L_SMOOTH / 4)
t_s = ns["t_s"]
der_harm = np.gradient(ns["p_harm"], np.log(t_s))
c0, c1, c2 = ns["coef"]
der_lin = t_s * (c1 + c2 * (np.log(t_s) + 1))  # d/d ln t of c0 + c1 t + c2 t ln t

# %% figure

fig = plt.figure(
    figsize=(plotting.SINGLE_COLUMN * 1.3, plotting.SINGLE_COLUMN),
    layout="constrained",
    clear=True,
    num=1,
)
ax = fig.subplots()

pos = p_d - P0 > 0
ax.plot(t_d[pos], p_d[pos] - P0, "o", ms=2.5, mfc="none", mec="0.4", mew=0.6,
        label=rf"$\Delta p$ = WHP $-$ {P0:.0f} bar")
ok = der_d > 0
ax.plot(t_d[ok], der_d[ok], "s", ms=2.5, color="k", label=r"d$\Delta p$/d ln $t$")
ax.plot(t_m, dp_m, color="C3", lw=1.2, ls="--", label=r"Model $\Delta p$")
ax.plot(t_m, der_m, color="C3", lw=1.8, label="Model derivative")
ax.plot(t_s, der_harm, color="k", ls=":", lw=1.2, label="Closed form derivative")
ax.plot(t_s, der_lin, color="C2", ls="-.", lw=1, label="Linear diffusion derivative")

# slope guides: rigid ~1, soft ~1/4
t_ref = np.array([0.05, 0.5])
ax.plot(t_ref, 0.4 * t_ref / t_ref[0], color="0.5", lw=0.8)
ax.text(t_ref[1], 0.4 * t_ref[1] / t_ref[0], " slope 1", color="0.4", va="center", fontsize=7)
t_ref = np.array([2, 15])
ax.plot(t_ref, 1.2 * (t_ref / 2) ** 0.25, color="0.5", lw=0.8)
ax.text(t_ref[0], 1.2, "slope 1/4 ", color="0.4", va="center", ha="right", fontsize=7)

ax.set(
    xscale="log",
    yscale="log",
    xlim=(0.02, 20),
    ylim=(0.3, 200),
    xlabel="Time since first event (days)",
    ylabel=r"$\Delta p$, d$\Delta p$/d ln $t$ (bar)",
)
ax.grid(True, which="both", lw=0.4)
ax.legend(loc="upper left", fontsize=6.5)

fig.canvas.draw_idle()
plt.pause(0.01)

# %%

plotting.save_figure(fig, "derivative", ext="pdf", subdir="geot/explore")
