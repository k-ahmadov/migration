"""Recovery test on synthetic catalogues with a KNOWN front -> synthetic.npz.

Truth = the MLE fit to Basel: R(t) = a t^1/2 + b t^7/5, events at the real Basel
times, r = |R u + sigma z| with u ~ (k+1) u^k on [0, 1], plus a fraction eps of
outliers uniform on [0, r_max]. A noise-free self-similar cloud has every
quantile c_tau R(t), so every method *should* return the true t_star and an
apparent exponent independent of tau/p: any deviation is bias of the method.
Also run with sigma = eps = 0 to separate binning effects from noise effects.
"""

import os

os.environ["OMP_NUM_THREADS"] = os.environ["OPENBLAS_NUM_THREADS"] = "1"

from multiprocessing import Pool

import numpy as np
from pathlib import Path

HERE = Path(__file__).parent

import front_methods as fm
from data import R, T

N_SYN = 100
SETTINGS = (
    [("events", (50, p)) for p in (60, 75, 90)]
    + [("events", (n, 75)) for n in (20, 150)]
    + [("time", (3, p)) for p in (60, 75, 90)]
    + [("qr", (tau,)) for tau in (0.5, 0.6, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95)]
    + [("mle", ())]
)


def truth():
    m = np.load(HERE / "sweep.npz")["mle_point"][0]
    return dict(a=m[0], b=m[1], t_star=m[2], k=m[4], sigma=m[5], eps=m[6])


def synth(seed, noisy):
    tr = truth()
    rng = np.random.default_rng(seed)
    Rt = tr["a"] * T**fm.ALPHA + tr["b"] * T**fm.BETA
    r = Rt * rng.random(len(T)) ** (1 / (tr["k"] + 1))
    if noisy:
        r = np.abs(r + tr["sigma"] * rng.standard_normal(len(T)))
        out = rng.random(len(T)) < tr["eps"]
        r[out] = rng.uniform(0, 1.2 * R.max(), out.sum())
    return np.maximum(r, 1.0)


def job(args):
    seed, noisy, (kind, par) = args
    r = synth(seed, noisy)
    try:
        if kind == "events":
            return fm.fit_envelope(*fm.bins_events(T, r, n=par[0], p=par[1]))
        if kind == "time":
            return fm.fit_envelope(*fm.bins_time(T, r, dt=par[0] / 24, p=par[1]))
        if kind == "qr":
            return fm.qr_fit(T, r, par[0])
        o = fm.mle_edge(T, r, "sum")
        return o["a"], o["b"], o["t_star"], fm.mle_edge(T, r, "power")["alpha"]
    except Exception:
        return (np.nan,) * 4


if __name__ == "__main__":
    tasks = [(s, nz, st) for nz in (True, False) for st in SETTINGS for s in range(N_SYN)]
    with Pool(96) as pool:
        res = np.array(pool.map(job, tasks, chunksize=2), float)
    res = res.reshape(2, len(SETTINGS), N_SYN, 4)
    labels = np.array([f"{k} {p}" for k, p in SETTINGS])
    np.savez(HERE / "synthetic.npz", res=res, labels=labels, t_star_true=truth()["t_star"])
    tt = truth()["t_star"]
    for nz in (0, 1):
        print("noisy" if nz == 0 else "noise-free", f"(true t* = {tt:.2f} d)")
        for i, lab in enumerate(labels):
            x = res[nz, i, :, 2]
            x = x[np.isfinite(x)]
            q = np.percentile(x, [16, 50, 84])
            al = np.nanmedian(res[nz, i, :, 3])
            print(f"  {lab:22s} t* {q[1]:6.2f} [{q[0]:5.2f},{q[2]:6.2f}]  alpha_app {al:.2f}")
