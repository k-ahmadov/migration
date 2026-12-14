"""Seismicity-front estimators for an r-t cloud, and the fits done on them.

Methods (all take event times t [d] and distances r [m], sorted in time):

  bins_events   : percentile per bin of N consecutive events (current method)
  bins_time     : percentile per fixed time window dt (bins with < min_n events dropped)
  qr_*          : quantile regression on ALL events, no binning
  mle_edge      : maximum likelihood of a sharp front R(t) with events filling
                  [0, R] as (k+1) u^k, blurred by Gaussian location error sigma (folded at r = 0),
                  plus a small uniform outlier fraction eps

Models of the front:
  "sum"  : R = a t^(1/2) + b t^(7/5)    (1D ramp, sum of asymptotes; crossover.py)
  "power": R = A t^alpha                (free exponent: a diagnostic)
"""

import numpy as np
from scipy import sparse
from scipy.optimize import linprog, minimize

from fracinj import detection, math_utils
from fracinj.solvers import closed_form

ALPHA, BETA = 0.5, 1.4
ETA_F = closed_form.rigid_stress_front("neumann", i=1)
ZETA_F = closed_form.front_approximation(3, "neumann", i=1).zeta_front
T_X_OVER_T_STAR = (ETA_F / ZETA_F) ** (1 / (BETA - ALPHA))


def t_star(a, b):
    """Physical crossover time [d] from the sum-of-asymptotes prefactors."""
    if not (a > 0 and b > 0):
        return np.nan
    return (a / b) ** (1 / (BETA - ALPHA)) / T_X_OVER_T_STAR


# ---------------------------------------------------------------- envelopes


def bins_events(t, r, *, n, p, offset=0):
    """Current method (with the bin start shifted by ``offset`` events)."""
    n0 = n + offset
    t0, r0 = detection.percentile_envelope(t[:n0], r[:n0], bin_size=n0, percentile=p)
    t1, r1 = detection.percentile_envelope(t[n0:], r[n0:], bin_size=n, percentile=p)
    return np.r_[t0, t1], np.r_[r0, r1]


def bins_time(t, r, *, dt, p, min_n=5, phase=0.0):
    """Percentile per fixed time window; time stamp = window median event time."""
    edges = np.arange(t.min() - phase * dt, t.max() + dt, dt)
    idx = np.digitize(t, edges)
    te, re = [], []
    for i in np.unique(idx):
        m = idx == i
        if m.sum() >= min_n:
            te.append(np.median(t[m]))
            re.append(np.percentile(r[m], p))
    return np.asarray(te), np.asarray(re)


def fit_envelope(te, re):
    """(a, b, t_star, alpha) from an envelope, as crossover.py does it."""
    ok = (te > 0) & (re > 0)
    te, re = te[ok], re[ok]
    a, b = math_utils.fit_power_sum(te, re, (ALPHA, BETA), "weight")
    alpha = np.polyfit(np.log(te), np.log(re), 1)[0]
    return a, b, t_star(a, b), alpha


# ------------------------------------------------------ quantile regression


def _qr(X, y, tau, nonneg):
    """Linear quantile regression min sum rho_tau(y - X beta) as an LP (HiGHS)."""
    n, k = X.shape
    c = np.r_[np.zeros(k), tau * np.ones(n), (1 - tau) * np.ones(n)]
    A = sparse.hstack([sparse.csr_matrix(X), sparse.eye(n), -sparse.eye(n)]).tocsr()
    bounds = [(0, None) if nonneg else (None, None)] * k + [(0, None)] * (2 * n)
    res = linprog(c, A_eq=A, b_eq=y, bounds=bounds, method="highs")
    return res.x[:k]


def qr_fit(t, r, tau):
    """(a, b, t_star, alpha) from quantile regression on all events.

    sum model: linear in (a, b) -> exact LP on r itself (quantiles are
    equivariant, so this is the tau-quantile of r at each t).
    power model: linear in log space (log is monotone, so same quantile).
    """
    ok = t > 0
    t, r = t[ok], r[ok]
    a, b = _qr(np.column_stack([t**ALPHA, t**BETA]), r, tau, nonneg=True)
    _, alpha = _qr(np.column_stack([np.ones_like(t), np.log(t)]), np.log(r), tau, False)
    return a, b, t_star(a, b), alpha


# ------------------------------------------------------- MLE of the edge

_V, _W = np.polynomial.legendre.leggauss(400)
_V, _W = 0.5 * (_V + 1), 0.5 * _W  # nodes / weights on [0, 1]


def _front(theta, t, model):
    if model == "sum":
        return np.exp(theta[0]) * t**ALPHA + np.exp(theta[1]) * t**BETA
    return np.exp(theta[0]) * t ** theta[1]


def _nll(theta, t, r, model, r_max):
    """-log L; theta = (2 front params, log(k+1), log sigma, logit eps)."""
    R = _front(theta, t, model)
    k = np.exp(theta[2]) - 1
    sig = np.exp(theta[3])
    eps = 1 / (1 + np.exp(-theta[4]))
    s = R[:, None] * _V[None, :]  # true positions
    g = (k + 1) * _V**k  # density of u = s/R on [0, 1]
    # distance = |true + error|: fold the Gaussian at r = 0
    phi = (np.exp(-0.5 * ((r[:, None] - s) / sig) ** 2)
           + np.exp(-0.5 * ((r[:, None] + s) / sig) ** 2)) / (sig * np.sqrt(2 * np.pi))
    f = (phi * g) @ _W
    f = (1 - eps) * f + eps / r_max
    return -np.sum(np.log(f + 1e-300))


def mle_edge(t, r, model="sum", theta0=None):
    """Fit the blurred sharp-edge model; returns dict of parameters."""
    ok = t > 0
    t, r = t[ok], r[ok]
    r_max = 1.2 * r.max()
    if theta0 is None:
        if model == "sum":
            a, b = math_utils.fit_power_sum(t, r, (ALPHA, BETA), "weight")
            theta0 = [np.log(max(1.4 * a, 1)), np.log(max(1.4 * b, 1)), np.log(2), np.log(30), -4]
        else:
            al, lA = np.polyfit(np.log(t), np.log(r), 1)
            theta0 = [lA + np.log(1.4), al, np.log(2), np.log(30), -4]
    res = minimize(_nll, theta0, args=(t, r, model, r_max), method="Nelder-Mead",
                   options=dict(maxiter=4000, xatol=1e-5, fatol=1e-4))
    res = minimize(_nll, res.x, args=(t, r, model, r_max), method="L-BFGS-B")
    th = res.x
    out = dict(theta=th, k=np.exp(th[2]) - 1, sigma=np.exp(th[3]),
               eps=1 / (1 + np.exp(-th[4])), nll=res.fun)
    if model == "sum":
        out.update(a=np.exp(th[0]), b=np.exp(th[1]), t_star=t_star(np.exp(th[0]), np.exp(th[1])))
    else:
        out.update(A=np.exp(th[0]), alpha=th[1])
    return out


def mle_front(out, t, model="sum"):
    return _front(out["theta"], t, model)
