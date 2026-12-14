# %%
"""Cross-check the Basel hydraulics of Clasen Repolles et al. (2025, JGR) against
our digitization of Haring et al. (2008) Fig. 5.

The .h5 files are pandas fixed-format HDFStores; they are read with h5py so that
pytables is not needed.
"""

import h5py
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from fracinj import paths

CR_DIR = paths.DATA / "clasen_repolles" / "Basel"
DIGITIZED = paths.DATA / "basel1_2006_digitized_WHP_and_rate.csv"


def read_pandas_fixed(path, key: str) -> pd.DataFrame:
    """Read a numeric pandas fixed-format HDF5 frame without pytables."""
    with h5py.File(path) as f:
        g = f[key]
        index = pd.to_datetime(g["axis1"][:])
        cols = {}
        i = 0
        while f"block{i}_items" in g:
            names = [n.decode() for n in g[f"block{i}_items"][:]]
            values = g[f"block{i}_values"]
            if values.dtype != object:  # skip pickled object blocks (e.g. 'Source')
                for name, col in zip(names, np.asarray(values).T):
                    cols[name] = col
            i += 1
    return pd.DataFrame(cols, index=index)


hyd = read_pandas_fixed(CR_DIR / "Hydr_Basel.h5", "hydraulics")
hyd["whp_bar"] = hyd["pressure"] / 1e5  # Pa -> bar
hyd["q_Lpm"] = hyd["flow"] * 6e4  # m3/s -> L/min

dig = pd.read_csv(DIGITIZED, comment="#", parse_dates=["datetime"]).set_index("datetime")

# %% time base: shift the CR labels onto the digitized (local-time) axis
# The CR catalogue is UTC (identical to supp2). The hydraulics are on an 80-min
# grid; the best pressure match is at +35 min, between UTC (+60) and local (0).
OFFSET = pd.Timedelta(minutes=35)
t_dig = (dig.index - dig.index[0]).total_seconds().to_numpy()
t_cr = (hyd.index + OFFSET - dig.index[0]).total_seconds().to_numpy()
inside = (t_cr >= 0) & (t_cr <= t_dig[-1])
cmp = hyd.loc[inside, ["whp_bar", "q_Lpm"]].copy()
cmp["whp_dig"] = np.interp(t_cr[inside], t_dig, dig["whp_bar"])
cmp["q_dig"] = np.interp(t_cr[inside], t_dig, dig["flow_rate_Lpm"])

dp = cmp.whp_bar - cmp.whp_dig
print(f"WHP: rms {np.sqrt(np.mean(dp**2)):.2f} bar, median |dp| {dp.abs().median():.2f} bar")
for name, sel in [
    ("injection", (cmp.q_dig > 200) & (cmp.q_Lpm > 200)),
    ("bleed-off", (cmp.q_dig < -100) & (cmp.q_Lpm < -100)),
]:
    ratio = cmp.q_Lpm[sel] / cmp.q_dig[sel]
    print(f"Q {name}: CR/digitized median {ratio.median():.3f} (IQR {ratio.quantile(.25):.3f}-{ratio.quantile(.75):.3f})")

dt = 80 * 60
q = hyd["flow"].to_numpy()
q_d = dig["flow_rate_Lpm"].to_numpy() / 6e4
print(f"injected volume: CR {q[q > 0].sum() * dt:.0f} m3, digitized {np.trapezoid(np.clip(q_d, 0, None), t_dig):.0f} m3")
print(f"returned volume: CR {-q[q < 0].sum() * dt:.0f} m3, digitized {np.trapezoid(np.clip(-q_d, 0, None), t_dig):.0f} m3")

# %% figure
fig, axes = plt.subplots(3, 1, figsize=(9, 8), sharex=True, height_ratios=[2, 2, 1])
x_cr = hyd.index + OFFSET
axes[0].plot(dig.index, dig.whp_bar, "k-", lw=1, label="digitized (Häring 2008)")
axes[0].plot(x_cr, hyd.whp_bar, "o", ms=3, color="C1", label="Clasen Repolles 2025 (+35 min)")
axes[0].set_ylabel("WHP [bar]")
axes[1].plot(dig.index, dig.flow_rate_Lpm, "k-", lw=1)
axes[1].plot(x_cr, hyd.q_Lpm, "o", ms=3, color="C1")
axes[1].set_ylabel("Q [L/min]")
axes[2].plot(cmp.index + OFFSET, dp, "o-", ms=3, color="C0", label="ΔWHP [bar]")
axes[2].axhline(0, color="k", lw=0.5)
axes[2].set_ylabel("CR − dig.\n[bar]")
axes[2].set_ylim(-15, 15)
axes[0].legend()
fig.autofmt_xdate()
fig.tight_layout()
out = paths.ROOT / "explore" / "field_data" / "basel" / "clasen_repolles_check.png"
fig.savefig(out, dpi=150)
print("saved", out)
