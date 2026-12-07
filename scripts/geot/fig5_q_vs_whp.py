"""Fig. 5 -- Soultz 1993: wellhead pressure against injection rate, data vs the model.

From ``explore/field_data/soultz/q_vs_whp.py``. Same model and offset as
``fig4_soultz.py``: its data and model cells are run here, so a change of model
there carries over. The model is driven by the ramp Q = m_Q t, so its WHP at
rate Q is its WHP at t = Q / m_Q. Only the ramp is shown (up to shut-in); data
coloured by time.
"""

import matplotlib.pyplot as plt
import numpy as np

from fracinj import paths, plotting

SOURCE = paths.ROOT / "scripts" / "geot" / "fig4_soultz.py"

ns = {}
exec(SOURCE.read_text().split("# %% figure")[0], ns)  # data and model cells (and style)
t_q, q, whp, m_Q, P0 = ns["t_q"], ns["q"], ns["whp"], ns["m_Q"], ns["P0"]
data = ns["show"] & (t_q < ns["FIT_END"])

# %% figure

fig = plt.figure(
    figsize=(plotting.SINGLE_COLUMN, 0.85 * plotting.SINGLE_COLUMN),
    layout="constrained",
    clear=True,
    num=1,
)
ax = fig.subplots()

sc = ax.scatter(q[data], whp[data], c=t_q[data], s=2, cmap="viridis", rasterized=True)
ax.plot(m_Q * ns["t_p"], ns["p_m"], color="C3", lw=1.8, label=f"Model (+ {P0:.0f} bar)")
ax.plot(m_Q * ns["t_s"], ns["p_harm"], color="k", ls="--", lw=0.9, label="Closed form")
ax.plot(m_Q * ns["t_s"], ns["p_lin"], color="C2", ls="-.", lw=1, label="Linear diffusion (fitted)")
ax.set(
    xlabel="Injection rate (l/s)",
    ylabel="Wellhead pressure (bar)",
    xlim=(0, 1.05 * q[data].max()),
    ylim=(0, 1.15 * max(whp[data].max(), np.nanmax(ns["p_m"]))),
)
ax.legend(loc="lower right")
fig.colorbar(sc, ax=ax, label="Time since first event (days)", pad=0.01)

fig.canvas.draw_idle()
plt.pause(0.01)

# %%

plotting.save_figure(fig, "fig5-q-vs-whp", ext="pdf", subdir="geot")
