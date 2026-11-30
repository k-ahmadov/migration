"""How fast do the fronts approach the soft (w_i -> 0) late-time limit?

For each case (planar ramp, planar constant rate, radial ramp) the aperture
equation is solved in the solver's dimensionless units (a = 1, flux q = t^i)
with a background aperture w_i > 0 and with w_i = 0, the exact soft limit, on
the same meshes. The relative deviation

    delta(t) = ell(t; w_i) / ell(t; 0) - 1

is measured for the pressure front (where theta = w - w_i drops below 1e-3 of
its maximum) and for the stress front (most tensile point of the induced
normal stress, long-pulse limit sigma ~ |k| p, as in closed_form). The time
axis is t / t_*, with t_* = w_i^(5/3) (planar ramp), w_i^5 (planar constant),
w_i^4 (radial ramp) in these units, i.e. the t_c of
physics.prescribed_rate_fixed_aperture.

Writes ../figures/convergence.pdf and ../numbers.tex; caches the runs in
runs.npz. Run from the repository root:
    python tex/2026-11-26_late-time-convergence/code/convergence.py
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from fracinj.solvers import aperture, closed_form, elastic

HERE = Path(__file__).parent
FIG = HERE.parent / "figures"
FIG.mkdir(exist_ok=True)
CACHE = HERE / "runs.npz"

# name: (radial, constant rate, i, w_i values, t_* exponent, soft front exponent beta)
CASES = {
    "planar ramp": (False, False, 1, (1e-1, 1e-2, 1e-3), 5 / 3, 7 / 5),
    "planar constant": (False, True, 0, (3e-1, 1e-1, 3e-2), 5, 4 / 5),
    "radial ramp": (True, False, 1, (3e-1, 1e-1, 3e-2), 4, 7 / 8),
}
N_X, N_T, FIRST = 4096, 3000, 1e-9
PICARD_TOL = 1e-6  # at w_i = 0 Picard stalls at ~1e-7 at the degenerate front
FRONT_LEVEL = 1e-3
N_STRESS_ROWS = 150
COLORS = {"pressure": "#257de0", "stress": "#f47230"}  # dataviz slots 1, 2 (validated)


def alpha(radial: bool, i: int, n: int = 3) -> float:
    """Exponent of theta ~ t^alpha in the soft regime: (2i + 1 - m) / (2 + (m + 1) n)."""
    m = int(radial)
    return (2 * i + 1 - m) / (2 + (m + 1) * n)


def pressure_front(x, theta):
    """Where theta first drops below FRONT_LEVEL * max(theta), linearly interpolated."""
    out = np.full(theta.shape[0], np.nan)
    for j, row in enumerate(theta):
        if np.isnan(row).any():
            continue
        level = FRONT_LEVEL * row.max()
        i = np.flatnonzero(row > level)[-1]
        if i + 1 < x.size:
            out[j] = x[i] + (row[i] - level) / (row[i] - row[i + 1]) * (x[i + 1] - x[i])
    return out


def stress_front(x, theta, radial):
    """Most tensile point of the long-pulse stress, refined by a parabola through the minimum."""
    u = np.linspace(0, 1, 1500 if radial else 8192)
    keep = ~np.isnan(theta).any(axis=1)
    out = np.full(theta.shape[0], np.nan)
    if not keep.any():
        return out
    p = np.array([np.interp(u, x, row) for row in theta[keep]])
    eps = 1e-6  # long-pulse limit; the front position does not depend on it
    if radial:
        with np.errstate(over="ignore", divide="ignore"):  # PCHIP on rows with flat zeros
            sn = elastic.solve_elastic_joint_axisym(u, p, eps)[0]
    else:
        X = np.concatenate((-u[:0:-1], u))
        sn = elastic.solve_elastic_joint(X, np.concatenate((p[:, :0:-1], p), axis=1), eps)[0]
        sn = sn[:, u.size - 1 :]
    k = np.clip(np.argmin(sn, axis=1), 1, u.size - 2)
    rows = np.arange(sn.shape[0])
    s0, s1, s2 = sn[rows, k - 1], sn[rows, k], sn[rows, k + 1]
    shift = 0.5 * (s0 - s2) / (s0 - 2 * s1 + s2)
    out[keep] = u[k] + shift * (u[1] - u[0])
    return out


def run_case(radial, constant, w_values):
    x = aperture.geometric_mesh(N_X, FIRST, 1.0)
    t = aperture.geometric_mesh(N_T, FIRST, 1.0)[1:]
    solve = lambda w_i: aperture.solve_diffusion(
        x, np.concatenate(([0.0], t)), w_i, lambda w: w**3, constant, radial=radial, tol=PICARD_TOL
    ) - w_i
    ref = solve(0.0)
    ref_p = pressure_front(x, ref)
    # stress fronts only where the uniform stress grid resolves them
    rows = np.flatnonzero((ref_p > 0.02) & (ref_p < 0.8))
    rows = rows[np.unique(np.geomspace(1, rows.size, N_STRESS_ROWS).astype(int) - 1)]
    ref_s = stress_front(x, ref[rows], radial)
    out = {"t": t, "rows": rows}
    for w_i in w_values:
        theta = solve(w_i)
        # drop rows once the w_i > 0 precursor reaches x = 1 (as run_simulation.truncate_at_tip)
        theta[theta[:, -1] > FRONT_LEVEL * theta.max(axis=1)] = np.nan
        out[f"dp_{w_i:g}"] = pressure_front(x, theta) / ref_p - 1
        out[f"ds_{w_i:g}"] = stress_front(x, theta[rows], radial) / ref_s - 1
    out["valid"] = (ref_p > 1e-6) & (ref_p < 0.8)
    return out


def load_runs():
    if CACHE.exists():
        data = np.load(CACHE)
        return {name: {k.split("|", 1)[1]: data[k] for k in data if k.startswith(name + "|")}
                for name in CASES}
    runs = {name: run_case(rad, const, ws) for name, (rad, const, _, ws, _, _) in CASES.items()}
    np.savez(CACHE, **{f"{name}|{k}": v for name, r in runs.items() for k, v in r.items()})
    return runs


def pooled(run, w_values, t_exp, kind):
    """(t / t_*, delta) of all w_i runs for 'pressure' or 'stress'."""
    ts, ds = [], []
    for w_i in w_values:
        if kind == "pressure":
            t, d = run["t"][run["valid"]], run[f"dp_{w_i:g}"][run["valid"]]
        else:
            t, d = run["t"][run["rows"]], run[f"ds_{w_i:g}"]
        ts.append(t / w_i**t_exp)
        ds.append(d)
    t, d = np.concatenate(ts), np.concatenate(ds)
    ok = np.isfinite(d) & (d > 0)
    order = np.argsort(t[ok])
    return t[ok][order], d[ok][order]


def fit(t, d, a):
    """Late window 0.01 < delta < 0.1 (below ~3e-3 the front position is
    mesh-limited): free power law, and the prefactor with gamma = alpha."""
    m = (d > 0.01) & (d < 0.1)
    gamma, logc = np.polyfit(np.log(t[m]), np.log(d[m]), 1)
    c_fixed = np.exp(np.median(np.log(d[m]) + a * np.log(t[m])))
    return -gamma, np.exp(logc), c_fixed


def sum_deviation(radial, i, beta, t):
    """Sum of asymptotes, ell = zeta_F t^(1/2) + zeta_N t^beta: delta = (zeta_F/zeta_N) t^(1/2 - beta)."""
    geometry = "radial" if radial else "planar"
    zf = closed_form.rigid_stress_front("neumann", i=i, geometry=geometry)
    zn = closed_form.front_approximation(3, "neumann", i=i, geometry=geometry).zeta_front
    return zf / zn * t ** (0.5 - beta)


runs = load_runs()
rows_tex = []
plt.rcParams.update({"font.size": 9, "axes.titlesize": 9})
fig, axes = plt.subplots(1, 3, figsize=(6.5, 2.6), layout="constrained", sharey=True)
for ax, (name, (radial, constant, i, ws, t_exp, beta)) in zip(axes, CASES.items()):
    a = alpha(radial, i)
    results = {}
    for kind in ("pressure", "stress"):
        t, d = pooled(runs[name], ws, t_exp, kind)
        results[kind] = (t, d, *fit(t, d, a))
        ax.loglog(t, d, ".", ms=1.5, color=COLORS[kind], rasterized=True,
                  label=f"{kind.capitalize()} front")
    t_line = np.geomspace(1, 1e5, 50)
    c = results["stress"][4]
    ax.loglog(t_line, c * t_line**-a, "--", color="0.2", lw=1, label=rf"$\propto (t/t_*)^{{-\alpha}}$")
    ax.loglog(t_line, sum_deviation(radial, i, beta, t_line), ":", color="0.45", lw=1.2,
              label="Sum of asymptotes")
    ax.set_title(f"{name}, $\\alpha = {a:.3g}$")
    ax.set_xlabel("$t/t_*$")
    ax.set_xlim(1, 1e5)
    ax.set_ylim(1e-3, 3)
    ax.grid(True, which="major", color="0.92", lw=0.5)

    for kind in ("pressure", "stress"):
        _, _, gamma, _, c_fixed = results[kind]
        t10, t1 = (c_fixed / 0.1) ** (1 / a), (c_fixed / 0.01) ** (1 / a)
        rows_tex.append(f"{name} & {kind} & {a:.3g} & {gamma:.2f} & {c_fixed:.2f} & "
                        f"$10^{{{np.log10(t10):.1f}}}$ & $10^{{{np.log10(t1):.1f}}}$ \\\\")
    print(name, {k: tuple(round(float(v), 3) for v in r[2:]) for k, r in results.items()})
axes[0].set_ylabel(r"$\delta = \ell/\ell_{w_i=0} - 1$")
axes[0].legend(loc="lower left", fontsize=7, frameon=False, markerscale=4)
fig.savefig(FIG / "convergence.pdf")

(HERE.parent / "numbers.tex").write_text(
    "% generated by code/convergence.py\n\\newcommand{\\tableRates}{%\n"
    + "\n".join(rows_tex[:2]) + "\n\\midrule\n" + "\n".join(rows_tex[2:4])
    + "\n\\midrule\n" + "\n".join(rows_tex[4:]) + "\n}\n"
)
