"""Injection strategy: constant rate vs linear ramp at equal injected volume (radial model).

Two simulations with the Soultz model fracture (k_n, w_i of
``scripts/geot/fig4_soultz.py``, ``sims.py``): its ramp Q = m t, and a constant
rate q_0 = m T_SI / 2 that has injected the same volume by shut-in T_SI =
15.14 d. Both run to 30 d without stopping.

Rates and volumes are the model's *effective* ones: the Soultz fit drives the
fracture with a fraction f ~ 5e-4 of the injected ramp (``joint_fit.py``).

(a) rate, (b) injected volume, (c) stress-front radius, (d) well overpressure
(no offset). Constant-pressure injection is not shown: the FVM solver has no
pressure-controlled source (``Parameters.DP`` is not used by ``run_simulation``).
"""

import sys

import matplotlib.pyplot as plt
import numpy as np

from fracinj import analysis, paths, plotting

sys.path.insert(0, str(paths.ROOT / "explore" / "geot"))
from sims import DAY, T_SI, all_runs  # noqa: E402

plotting.use_engineering_style()

STYLE = {"ramp": {"color": "C0", "label": "Linear ramp"},
         "constant": {"color": "C1", "label": "Constant rate"}}

# %% runs

runs = all_runs()
curves = {}
for name in STYLE:
    run, prm = runs[name], runs[name].params
    fr, pi = analysis.analyze_front(run, stress_front=True), analysis.analyze_p_inj(run)
    t = run.t[run.t > 0]
    rate = prm.m_q * t if prm.m_q > 0 else np.full_like(t, prm.q_0)  # m^3/s
    vol = prm.m_q * t**2 / 2 if prm.m_q > 0 else prm.q_0 * t  # m^3
    ok = fr.t > 0
    curves[name] = {
        "t": t / DAY, "rate": rate * 1e6, "vol": vol,  # ml/s, m^3
        "t_f": fr.t[ok] / DAY, "ell": fr.y[ok],
        "t_p": pi.t[pi.t > 0] / DAY, "p": pi.y[pi.t > 0] / 1e5,  # bar
    }
for name, c in curves.items():
    print(
        f"{name:8s}: V(T_SI) = {np.interp(T_SI, c['t'], c['vol']):.2f} m^3, "
        f"front {np.interp(T_SI, c['t_f'], c['ell']):.0f} m, "
        f"well overpressure {np.interp(T_SI, c['t_p'], c['p']):.1f} bar at shut-in time"
    )

# %% figure

fig = plt.figure(
    figsize=(plotting.DOUBLE_COLUMN, 0.62 * plotting.DOUBLE_COLUMN),
    layout="constrained",
    clear=True,
    num=1,
)
(ax_q, ax_v), (ax_f, ax_p) = fig.subplots(2, 2, sharex=True)

for name, c in curves.items():
    st = STYLE[name]
    ax_q.plot(c["t"], c["rate"], color=st["color"], label=st["label"])
    ax_v.plot(c["t"], c["vol"], color=st["color"])
    ax_f.plot(c["t_f"], c["ell"], color=st["color"])
    ax_p.plot(c["t_p"], c["p"], color=st["color"])

for ax in (ax_q, ax_v, ax_f, ax_p):
    ax.axvline(T_SI, color="k", ls="--", lw=0.8)
ax_v.annotate("equal volume", (T_SI, np.interp(T_SI, curves["ramp"]["t"], curves["ramp"]["vol"])),
              xytext=(8, -14), textcoords="offset points", arrowprops={"arrowstyle": "-", "lw": 0.6})

ax_q.set(ylabel="Effective rate (ml/s)", ylim=(0, None), xlim=(0, 30))
ax_v.set(ylabel=r"Injected volume (m$^3$)", ylim=(0, None))
ax_f.set(ylabel="Stress-front radius (m)", xlabel="Injection time (days)", ylim=(0, None))
ax_p.set(ylabel="Well overpressure (bar)", xlabel="Injection time (days)", ylim=(0, None))
ax_q.legend(loc="upper left")
for ax, title in zip((ax_q, ax_v, ax_f, ax_p),
                     ("(a) Rate", "(b) Volume", "(c) Seismicity front", "(d) Well pressure")):
    ax.set_title(title, loc="left")

fig.canvas.draw_idle()
plt.pause(0.01)

# %%

plotting.save_figure(fig, "strategies", ext="pdf", subdir="geot/explore")
