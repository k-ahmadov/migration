"""Flow rate against injection pressure: ramp model run, Basel 2006, Soultz 1993."""

import matplotlib.pyplot as plt
import pandas as pd

from fracinj import io, paths, physics

# %%

RUN_PATH = paths.results_dir("halfspace", "ramp", "long") / "m_q-1e-13.hdf5"
run = io.read_halfspace(RUN_PATH)

_, p = io.sort_fields(run.x_sc, run.p)
p_inj = p[:, 0] / 1e6  # MPa
q = run.params.m_q * run.t  # linear ramp, m^2/s (per unit width)
q_c = run.params.m_q * physics.cubic_scales(run.params).t_c

# %%

CW, GR = 3.25, 1.618
fig, ax = plt.subplots(figsize=(CW, CW / GR), dpi=300, layout="constrained")
ax.plot(p_inj, q)
ax.axhline(q_c, color="0.6", lw=0.8, label="$m_q t_c$")
ax.set(xlabel="Injection pressure (MPa)", ylabel=r"Flow rate (m$^2$/s)")
ax.legend(frameon=False)
plt.show()

# %% Basel 2006 and Soultz 1993: flow rate against wellhead pressure, injection phase

hyd = pd.read_csv(paths.DATA / "basel1_2006_digitized_WHP_and_rate.csv", comment="#")
hyd = hyd[hyd["phase"] == "injection"]
t_basel = hyd["hours_since_injection_start"].to_numpy() / 24  # days
q_basel = hyd["flow_rate_Lpm"].to_numpy() / 60  # l/s
whp = hyd["whp_bar"].to_numpy() / 10  # MPa

# Soultz: from the first rate above 0.05 l/s to shut-in (15.14 d after the first
# event), zero-rate samples dropped, as in explore/field_data/soultz/whp.py
Q_START = 0.05  # l/s
FIRST_EVENT = pd.Timestamp("1993-09-02 16:19:11.72")  # local time
SHUT_IN = FIRST_EVENT + pd.Timedelta(days=15.14)

hyd_s = pd.read_csv(
    paths.DATA
    / "SSFS1993-Hydraulic"
    / "SSFS1993-Hydraulic_september"
    / "SSFS1993-Hydraulic_september.csv",
    sep=";",
    parse_dates=["datetime"],
)
injecting = (hyd_s["q_in_comb_max (l/s)"] > Q_START) & (hyd_s["p_wellhead (bar)"] > 1)
start = hyd_s["datetime"][hyd_s["q_in_comb_max (l/s)"] > Q_START].iloc[0]
hyd_s = hyd_s[injecting & (hyd_s["datetime"] < SHUT_IN)]
t_soultz = (hyd_s["datetime"] - start).dt.total_seconds().to_numpy() / 86_400  # days
q_soultz = hyd_s["q_in_comb_max (l/s)"].to_numpy()  # l/s
whp_soultz = hyd_s["p_wellhead (bar)"].to_numpy() / 10  # MPa

fig2, axes = plt.subplots(
    2, 1, figsize=(CW, 2 * CW / GR), dpi=300, layout="constrained"
)
for ax, title, t_, p_, q_ in [
    (axes[0], "Basel 2006", t_basel, whp, q_basel),
    (axes[1], "Soultz 1993", t_soultz, whp_soultz, q_soultz),
]:
    ax.plot(p_, q_, color="0.8", lw=0.5, zorder=1, rasterized=True)  # path in time
    sc = ax.scatter(p_, q_, c=t_, s=3, zorder=2, rasterized=True)
    fig2.colorbar(sc, ax=ax, label="Time (days)")
    ax.set(xlabel="Wellhead pressure (MPa)", ylabel="Flow rate (l/s)", title=title)
plt.show()
