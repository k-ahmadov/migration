"""Basel 2006: WHP against injection rate, data (coloured by time) vs the model.

Same model and offset as ``data_vs_model.py``: its data and model cells are run here, so a
change of model there carries over. The model is driven by the ramp Q = m_Q t,
so its WHP at rate Q is its WHP at t = Q / m_Q. Only the ramp is shown (up to the rate cut).
"""

import matplotlib.pyplot as plt
import numpy as np

from fracinj import paths, plotting

SOURCE = paths.ROOT / "explore/field_data/basel/data_vs_model.py"

ns = {}
exec(SOURCE.read_text().split("# %% figure")[0], ns)  # data and model cells
t_q, q, whp, m_Q, P0 = ns["t_q"], ns["q"], ns["whp"], ns["m_Q"], ns["P0"]
data = ns["is_injection"] & (q > 0) & (t_q > 0) & (t_q < ns["RATE_CUT"])

# %% figure

CW = 3.25
fig = plt.figure(figsize=(CW, 0.8 * CW), dpi=300, layout="constrained", clear=True, num=1)
ax = fig.subplots()

sc = ax.scatter(q[data], whp[data], c=t_q[data], s=1, cmap="viridis", rasterized=True)
ax.plot(m_Q * ns["t_p"], ns["p_m"], color="C0", lw=1.5, label=rf"Model $+\ {P0:.0f}$ bar")
ax.plot(m_Q * ns["t_s"], ns["p_harm"], color="C2", ls="--", lw=1, label="Harmonic sum")
ax.plot(m_Q * ns["t_s"], ns["p_lin"], color="C3", ls="-.", lw=1, label="Linear diffusion")
ax.set(
    xlabel="Injection rate $Q$ (l/s)",
    ylabel="WHP (bar)",
    xlim=(0, 1.05 * q[data].max()),
    ylim=(0, 1.15 * max(whp[data].max(), np.nanmax(ns["p_m"]))),
)
ax.legend(loc="lower right", frameon=False)
fig.colorbar(sc, ax=ax, label="Time since injection start (days)")

fig.canvas.draw_idle()
plt.pause(0.01)

# %%

# plotting.save_figure(fig, "basel-q-vs-whp", ext="pdf")
plotting.copy_figure(fig)
