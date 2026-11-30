"""Pool the simulated stress fronts of the ramp runs on dimensionless axes.

Same runs, scales and front detection as ``scripts/fig4_dimensionless.py``
(1D, planar) and ``explore/radial/dimensionless.py`` (radial). Writes
``fronts.npz`` next to this file with t_hat = t / t_*, ell_hat = ell / x_*.

Run from the repo root:  python tex/2026-11-26_crossover-vs-sum/code/extract_fronts.py
"""

from pathlib import Path

import numpy as np

from fracinj import analysis, detection, io, paths, physics

OUT = Path(__file__).with_name("fronts.npz")


def pooled(ts, ys):
    t, y = np.concatenate(ts), np.concatenate(ys)
    order = np.argsort(t)
    return t[order], y[order]


# %% 1D (planar): as in scripts/fig4_dimensionless.py

ramp_dir = paths.results_dir("halfspace", "ramp")
long_dir = paths.results_dir("halfspace", "ramp", "soft_long")
runs = [io.read_halfspace(ramp_dir / f"m_q-{m:.0e}.hdf5") for m in (1e-14, 1e-12, 1e-10)]
runs += [io.read_halfspace(long_dir / f"m_q-{m:.0e}.hdf5") for m in (1e-8, 1e-6)]
ts, ys = [], []
for run in runs:
    res = analysis.analyze_front(run, stress_front=True)
    sc = physics.ramp_rate_fixed_aperture_cubic(run.params)
    ok = (res.t > 0) & (res.y > 2 * abs(run.x_sc[1] - run.x_sc[0]))
    ts.append(res.t[ok] / sc.t_c)
    ys.append(res.y[ok] / sc.x_c)
t_1d, y_1d = pooled(ts, ys)

# %% radial: as in explore/radial/dimensionless.py

radial_dir = paths.results_dir("halfspace", "radial", "ramp_sweep")
ts, ys = [], []
for m_q in np.geomspace(1e-14, 1e-9, 6):
    run = io.read_halfspace(radial_dir / f"m_q-{m_q:.0e}.hdf5")
    p = run.params
    k = physics.mobility(p)
    t_s = k * p.w_i**4 / (p.m_q / (2 * np.pi))
    x_s = np.sqrt(physics.diffusivity(p) * t_s)
    x, sn = io.sort_fields(run.x_sc, run.sn)
    ell, n_keep = detection.find_stress_front(x, sn, L=p.L)
    ok = ell > 2 * (x[1] - x[0])
    ts.append(run.t[:n_keep][ok] / t_s)
    ys.append(ell[ok] / x_s)
t_rad, y_rad = pooled(ts, ys)

np.savez(OUT, t_1d=t_1d, y_1d=y_1d, t_rad=t_rad, y_rad=y_rad)
print(f"1D: {len(t_1d)} points, t_hat {t_1d.min():.2g}-{t_1d.max():.2g}")
print(f"radial: {len(t_rad)} points, t_hat {t_rad.min():.2g}-{t_rad.max():.2g}")
print(f"wrote {OUT}")
