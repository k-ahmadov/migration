import matplotlib.pyplot as plt

from fracinj import io, paths

# %%
RUN_PATH = paths.results_dir("halfspace", "ramp", "long") / "m_q-1e-13.hdf5"
run = io.read_halfspace(RUN_PATH)

# %%

sn0 = 30e6
tau0 = 20e6
f = 0.7

cs = tau0 - f * (sn0 + run.sn - run.p)
dcs = -f * (run.sn - run.p)

# %%

CW, GR = 3.25, 1.618
fig = plt.figure(
    figsize=(CW, CW / GR), dpi=300, layout="constrained", clear=True, num=1
)
ax = fig.subplots()
ax.plot(run.x_sc, dcs[1900], "C2", label = r"$ -f  (\sigma_{\mathrm{n}} - p) $")
ax.plot(run.x_sc, f * run.p[1900], "C0--", label=r"$f p $")
ax.plot(run.x_sc, -f * run.sn[1900], "C1--", label=r"$-f \sigma_{\mathrm{n}}$")
ax.set(xlabel="Distance (m)", ylabel="Stress (Pa)", xscale="log", yscale="log")
ax.legend()
fig.canvas.draw_idle()
plt.pause(0.01)

# %%

# fig.savefig("/home/kahmadov/phd/migration/figures/coulomb-stress/log.png")

