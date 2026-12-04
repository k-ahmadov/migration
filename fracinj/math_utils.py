"""Small numerical helpers: power-law fitting and crossover functions."""

from functools import partial
from typing import Literal

import numpy as np
from scipy.optimize import curve_fit, least_squares, nnls

from fracinj.types import Vector

type Misfit = Literal["absolute", "weight", "relative", "log"]


def power_law(t, A, alpha):
    return A * t**alpha


def fit_power_law(
    t: Vector, y: Vector, *, p0_alpha: float = 0.8
) -> tuple[float, float]:
    """Least-squares fit of ``y = A * t**alpha``; returns ``(A, alpha)``."""
    (A, alpha), _ = curve_fit(
        power_law,
        t,
        y,
        p0=(np.max(y), p0_alpha),
        maxfev=20_000,
    )
    return A, alpha


def fit_power_law_fixed_exponent(t: Vector, y: Vector, exponent: float) -> float:
    """Fit only the prefactor ``A`` of ``y = A * t**exponent``."""
    (A,), _ = curve_fit(partial(power_law, alpha=exponent), t, y, p0=(np.max(y),))
    return A


def fit_power_sum(
    t: Vector, y: Vector, exponents: tuple[float, ...], method: Misfit = "weight"
) -> np.ndarray:
    """Non-negative prefactors ``c`` of ``y = sum_i c_i t**exponents[i]``.

    The exponents are fixed, so the model is linear in ``c``. ``method`` sets
    how the residual ``r = y - model`` is weighted:

    - ``"absolute"``: ``sum r^2``. Every point has the same error in units of
      ``y``, so the largest values dominate.
    - ``"weight"``: ``sum r^2 / y`` (Poisson-like, error ~ sqrt(y)); between
      absolute and relative.
    - ``"relative"``: ``sum (r / y)^2``. Error ~ y, so every point counts
      the same in proportion.
    - ``"log"``: ``sum (log y - log model)^2``, the exact multiplicative-error
      fit; nonlinear, started from the relative fit.

    The first three are non-negative linear least squares (unique, no starting
    guess). ``y`` must be > 0 for all methods but ``"absolute"``.
    """
    t, y = np.asarray(t, float), np.asarray(y, float)
    design = np.column_stack([t**e for e in exponents])
    if method == "absolute":
        return nnls(design, y)[0]
    if method == "weight":
        w = 1 / np.sqrt(y)
        return nnls(design * w[:, None], y * w)[0]
    if method in ("relative", "log"):
        c = nnls(design / y[:, None], np.ones_like(y))[0]
        if method == "relative":
            return c
        res = least_squares(
            lambda c: np.log(design @ c) - np.log(y),
            np.maximum(c, 1e-6 * c.max()),
            bounds=(0, np.inf),
        )
        return res.x
    raise ValueError(f"unknown method {method!r}")


def crossover(
    x: Vector,
    a: float,
    alpha: float,
    b: float,
    beta: float,
    x0: float,
    delta: float,
) -> Vector:
    """Smoothly join two power laws ``a*x**alpha`` and ``b*x**beta`` at ``x0``.

    ``delta`` controls how sharp the transition is.
    """
    return (a * x**alpha) / (1 + (x / x0) ** delta) + (b * x**beta) / (
        1 + (x0 / x) ** delta
    )


def fit_crossover_to_data(
    t: Vector,
    d: Vector,
    alpha_early: float,
    alpha_late: float,
    delta: float,
    t_c: float,
    p0: list[float],
) -> tuple[list[float], np.ndarray]:
    """
    Fit a two-regime power-law crossover model to data by optimizing
    the prefactors (a, b), holding the exponents, crossover scale,
    and sharpness fixed.

    Inputs:
        t: Independent variable (e.g. time).
        d: Dependent variable / data to fit against.
        alpha_early, alpha_late: Fixed power-law exponents for the
            early- and late-time regimes.
        delta: Sharpness of the crossover transition.
        t_c: Crossover (transition) scale.
        p0: Initial guess for [a, b].

    Returns:
        popt: Best-fit [a, b].
        perr: 1-sigma uncertainties on [a, b].
    """

    def crossover_fit(t, a_early, a_late):
        return crossover(
            t,
            a=a_early,
            alpha=alpha_early,
            b=a_late,
            beta=alpha_late,
            x0=t_c,
            delta=delta,
        )

    popt, pcov = curve_fit(crossover_fit, t, d, p0=p0, maxfev=10000)
    perr = np.sqrt(np.diag(pcov))

    return popt, perr

def compute_r_squared(y_data, y_pred, method: Misfit = "absolute") -> float:
    """Coefficient of determination R^2 = 1 - SS_res / SS_tot.

    ``method`` weights the sums as ``fit_power_sum`` weights its misfit, so
    R^2 is measured in the sense the fit minimised:

    - ``"absolute"``: plain R^2, ``SS = sum (y - .)^2``.
    - ``"weight"``: weights ``1/y``.
    - ``"relative"``: weights ``1/y^2``.
    - ``"log"``: plain R^2 of ``log y`` against ``log y_pred``.

    Weighted sums use the weighted mean of ``y`` in ``SS_tot``.
    """
    y, y_hat = np.asarray(y_data, float), np.asarray(y_pred, float)
    if method == "log":
        y, y_hat, w = np.log(y), np.log(y_hat), np.ones_like(y)
    else:
        w = {"absolute": np.ones_like(y), "weight": 1 / y, "relative": 1 / y**2}[
            method
        ]
    ss_res = np.sum(w * (y - y_hat) ** 2)
    ss_tot = np.sum(w * (y - np.average(y, weights=w)) ** 2)
    return 1 - ss_res / ss_tot
