"""Vendenheim (Strasbourg): distance-time plots of the relocated seismicity.

Data, origin and episodes: see ``catalogue.py``.
"""

# %%
import sys

import matplotlib.pyplot as plt

from fracinj import paths

sys.path.insert(0, str(paths.ROOT / "explore" / "field_data" / "strasbourg"))
from catalogue import EPISODES, load_catalogue, select  # noqa: E402

# %%
cat = load_catalogue()
episodes = [(ep, *select(cat, ep)) for ep in EPISODES]

# %%  Plot: one panel per episode
fig, axes = plt.subplots(
    1, len(EPISODES), figsize=(7, 2.8), dpi=200, clear=True, num=1, layout="constrained"
)
for (ep, ev, t0), ax in zip(episodes, axes):
    origin = "first event" if ep.t0 is None else "first injection"
    ax.scatter(ev["days"], ev["distance"], s=4, color="0.5", rasterized=True)
    ax.set(
        title=f"Vendenheim {ep.name}\n$t=0$: {t0:%d/%m/%Y %H:%M} local",
        xlabel=f"Time since {origin} (days)",
        ylabel="Distance from near-well events (m)",
        ylim=(-200, 6e3),
    )
    ax.spines[["right", "top"]].set_visible(False)
    ax.tick_params(top=False, right=False, which="both")

fig.canvas.draw_idle()
plt.pause(0.01)

# %%
