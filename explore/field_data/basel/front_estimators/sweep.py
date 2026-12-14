"""Bootstrap sweep of every front estimator over its tuning parameters -> sweep.npz.

Each bootstrap replicate resamples the events with replacement (time order kept);
event bins also get a random start offset, time bins a random phase, since the
bin boundaries are arbitrary too. Statistics: a, b, t_star (sum model) and alpha
(free power law).
"""

import os

os.environ["OMP_NUM_THREADS"] = os.environ["OPENBLAS_NUM_THREADS"] = "1"

from multiprocessing import Pool

import numpy as np
from pathlib import Path

HERE = Path(__file__).parent

import front_methods as fm
from data import R, T

N_BOOT = 200
N_BOOT_MLE = 100
PCTS = [50, 60, 70, 75, 80, 85, 90, 95]
NS = [20, 30, 50, 75, 100, 150]
DTS = [1, 2, 3, 4, 6, 12]  # hours
TAUS = [0.5, 0.6, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95]


def resample(seed):
    rng = np.random.default_rng(seed)
    i = np.sort(rng.integers(0, len(T), len(T)))
    return T[i], R[i], rng


def job(args):
    kind, par, b = args
    t, r, rng = resample(b) if b >= 0 else (T, R, np.random.default_rng(0))
    try:
        if kind == "events":
            n, p = par
            off = int(rng.integers(n)) if b >= 0 else 0
            return fm.fit_envelope(*fm.bins_events(t, r, n=n, p=p, offset=off))
        if kind == "time":
            dt, p = par
            ph = rng.random() if b >= 0 else 0.0
            return fm.fit_envelope(*fm.bins_time(t, r, dt=dt / 24, p=p, phase=ph))
        if kind == "qr":
            return fm.qr_fit(t, r, par[0])
        if kind == "mle":
            o = fm.mle_edge(t, r, "sum")
            o2 = fm.mle_edge(t, r, "power")
            return o["a"], o["b"], o["t_star"], o2["alpha"], o["k"], o["sigma"], o["eps"]
    except Exception:
        pass
    return (np.nan,) * (7 if kind == "mle" else 4)


if __name__ == "__main__":
    grids = {
        "events": [(n, p) for n in NS for p in PCTS],
        "time": [(dt, p) for dt in DTS for p in PCTS],
        "qr": [(tau,) for tau in TAUS],
        "mle": [()],
    }
    out = {}
    with Pool(min(96, os.cpu_count())) as pool:
        for kind, pars in grids.items():
            nb = N_BOOT_MLE if kind == "mle" else N_BOOT
            tasks = [(kind, par, b) for par in pars for b in range(-1, nb)]
            res = np.array(pool.map(job, tasks, chunksize=4), float)
            res = res.reshape(len(pars), nb + 1, -1)
            out[f"{kind}_pars"] = np.array(pars, float)
            out[f"{kind}_point"] = res[:, 0]  # fit on the original catalogue
            out[f"{kind}_boot"] = res[:, 1:]
            print(kind, "done", res.shape, flush=True)
    np.savez(HERE / "sweep.npz", **out)
