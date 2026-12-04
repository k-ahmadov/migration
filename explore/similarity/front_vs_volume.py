"""Stress-front position against injected volume (ramp run)."""

import matplotlib.pyplot as plt

from fracinj import analysis, io, paths, physics

# %%

RUN_PATH = paths.results_dir("halfspace", "ramp", "long") / "m_q-1e-13.hdf5"
run = io.read_halfspace(RUN_PATH)

front = analysis.analyze_front(run, stress_front=True)  # up to the fracture end
m_q = run.params.m_q
volume = m_q * front.t**2 / 2  # integral of q = m_q t, m^2 (per unit width)
V_c = m_q * physics.cubic_scales(run.params).t_c ** 2 / 2

# %%

CW, GR = 3.25, 1.618
fig, ax = plt.subplots(figsize=(CW, CW / GR), dpi=300, layout="constrained")
ax.loglog(volume, front.y)
ax.axvline(V_c, color="0.6", lw=0.8, label="$V(t_c)$")
ax.set(xlabel=r"Injected volume (m$^2$)", ylabel="Front position (m)")
ax.legend(frameon=False)
plt.show()
