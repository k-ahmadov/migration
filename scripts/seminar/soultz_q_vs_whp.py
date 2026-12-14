"""ITI seminar (2026-12-14): Soultz 1993 wellhead pressure against injection rate.

Data only (no model), up to shut-in: the rate rises ~6x while the wellhead
pressure rises by ~25%, i.e. the injectivity increases. Same data selection
as ``scripts/geot/fig4_soultz.py``.
"""

import matplotlib.pyplot as plt
import pandas as pd

from fracinj import paths

DAY = 86_400
SHUT_IN = 15.14  # d since the first event
Q_MIN = 0.05  # l/s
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
        "savefig.dpi": 300,
    }
)

hyd = pd.read_csv(HYDRAULIC, sep=";", parse_dates=["datetime"])
q = hyd["q_in_comb_max (l/s)"].to_numpy()
whp = hyd["p_wellhead (bar)"].to_numpy()
t = (hyd["datetime"] - CATALOGUE_T0).dt.total_seconds().to_numpy() / DAY
keep = (t > 0) & (t < SHUT_IN) & (q > Q_MIN) & (whp > 1)  # injecting
# drop the pressure drops of the brief stops between rate steps: samples more
# than DROP below the running median (~3 h window at the 6 min sampling)
DROP = 5  # bar
trend = pd.Series(whp).rolling(31, center=True, min_periods=1).median().to_numpy()
keep &= whp > trend - DROP

fig, ax = plt.subplots(figsize=(2.6, 2.2), layout="constrained")
ax.scatter(q[keep], whp[keep], s=1, color="0.4", lw=0, rasterized=True)
ax.set(
    xlabel="Injection rate (l/s)",
    ylabel="Wellhead pressure (bar)",
    xlim=(0, 40),
    ylim=(0, 120),
)

fig.savefig(OUT / "soultz-q-vs-whp.pdf")
