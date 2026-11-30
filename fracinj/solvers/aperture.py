"""Control-volume solvers for the aperture (nonlinear) diffusion equation."""

import warnings
from collections.abc import Callable

import numpy as np
from scipy.linalg import solve_banded
from scipy.optimize import root_scalar

KFunc = Callable[[np.ndarray], np.ndarray]


def _face_conductivity(w: np.ndarray, k_func: KFunc) -> np.ndarray:
    """Arithmetic mean of ``k(w)`` at adjacent nodes -> face values.

    Not the harmonic mean: that is exact only for a material jump at the face
    (``w`` piecewise constant), but here ``w`` is continuous because the pressure
    is. At a wet/dry face, ``hmean(k_wet, k(w0)) ~ 2 k(w0) ~ 0`` for ``k = w^3``,
    which stalls the front once ``w0`` is small.
    """
    kw = k_func(w)
    return 0.5 * (kw[:-1] + kw[1:])


def geometric_mesh(n: int, first: float, end: float) -> np.ndarray:
    """``n`` points on ``[0, end]`` whose spacing grows by a constant ratio from ``first``.

    Used for space (fine cells at the source) and time (fine early steps; for
    ``t >> first`` the points are log-spaced). ``first = 0`` gives a uniform mesh.
    """
    if first <= 0:
        return np.linspace(0.0, end, n)
    if first >= end / (n - 1):
        raise ValueError(f"first spacing {first:.3g} must be below the uniform one {end / (n - 1):.3g}")
    # ratio q > 1 with first * (1 + q + ... + q^(n-2)) = end; the last cell
    # alone cannot exceed end, which bounds q from above
    q_max = (end / first) ** (1 / (n - 2))
    f = lambda q: first * (q ** (n - 1) - 1) / (q - 1) - end
    q = root_scalar(f, bracket=(1 + 1e-12, q_max)).root
    x = first * (q ** np.arange(n) - 1) / (q - 1)
    x[-1] = end
    return x


def _control_volumes(x: np.ndarray, radial: bool) -> tuple[np.ndarray, np.ndarray]:
    """Face ``area / distance`` and node volumes of the vertex-centred mesh ``x``.

    Faces sit midway between nodes and the end nodes own half cells. Radial
    meshes are per radian: face area ``r``, volume ``int r dr``.
    """
    faces = 0.5 * (x[:-1] + x[1:])
    edges = np.concatenate(([x[0]], faces, [x[-1]]))
    if radial:
        return faces / np.diff(x), 0.5 * np.diff(edges**2)
    return 1.0 / np.diff(x), np.diff(edges)


def _banded_matrix(g: np.ndarray, V: np.ndarray) -> np.ndarray:
    """``I - (dt/V) div(T grad)`` in ``solve_banded`` form, ``g = dt * T`` per face."""
    ab = np.zeros((3, V.size))
    ab[0, 1:] = -g / V[:-1]  # superdiagonal: node i <- node i+1
    ab[2, :-1] = -g / V[1:]  # subdiagonal: node i <- node i-1
    ab[1, :] = 1.0
    ab[1, :-1] += g / V[:-1]
    ab[1, 1:] += g / V[1:]
    return ab


def _injected_volume(t0: float, t1: float, constant_rate: bool, t_stop: float | None) -> float:
    """``int_t0^t1 q dt`` with ``q = 1`` (constant) or ``q = t`` (ramp); ``q = 0`` after shut-in."""
    if t_stop is not None:
        t0, t1 = min(t0, t_stop), min(t1, t_stop)
    return t1 - t0 if constant_rate else 0.5 * (t1**2 - t0**2)


def solve_diffusion(
    x: np.ndarray,
    t: np.ndarray,
    w_initial: float,
    k_func: KFunc,
    left_bc_constant_rate: bool = True,
    t_stop: float | None = None,
    radial: bool = False,
    tol: float = 1e-8,
    max_iter: int = 50,
) -> np.ndarray:
    """Solve ``dw/dt = (1/x^m) d/dx (x^m k(w) dw/dx)`` in dimensionless form,
    ``m = 1`` if ``radial`` else ``0``.

    Vertex-centred finite volumes on the nodes ``x`` (``x[0] = 0``, increasing),
    implicit Euler over the times ``t`` (``t[0]``: initial condition); both may
    be non-uniform (see ``geometric_mesh``). Each step is Picard-iterated on
    ``k(w)`` until ``max|change| <= tol * max|w|``, so large steps stay fully
    implicit (with the conductivity lagged by one step the front could advance
    only about one cell per step).

    Injection at ``x = 0``: flux ``q = 1`` (constant rate) or ``q = t`` (ramp),
    ``q = 0`` after ``t_stop``; integrated exactly over each step. No flux at
    ``x[-1]``. Pass ``k_func = lambda w: w**3`` for the n=3 case.

    Radial scaling: ``r = L R``, ``w = w_c W``, ``t = L^2/(a w_c^3) T`` with
    ``w_c = (Q / 2 pi a)^(1/4)`` (constant) or ``(m_q L^2 / 2 pi a^2)^(1/7)``
    (ramp). Node 0 sits on the point source, so its value is a cell average of
    the log-singular aperture and depends on the grid.

    Returns
    -------
    w : ndarray, shape (len(t) - 1, len(x))
        Solution at ``t[1:]``.
    """
    x, t = np.asarray(x, float), np.asarray(t, float)
    if x[0] != 0 or np.any(np.diff(x) <= 0) or np.any(np.diff(t) <= 0):
        raise ValueError("x must start at 0 and x, t must be strictly increasing")
    area, V = _control_volumes(x, radial)

    w = np.empty((t.size, x.size))
    w[0] = w_initial
    unconverged = 0
    for n in range(t.size - 1):
        dt = t[n + 1] - t[n]
        rhs = w[n].copy()
        rhs[0] += _injected_volume(t[n], t[n + 1], left_bc_constant_rate, t_stop) / V[0]

        w_new = w[n]
        for _ in range(max_iter):
            w_old = w_new
            g = dt * area * _face_conductivity(w_old, k_func)
            w_new = solve_banded((1, 1), _banded_matrix(g, V), rhs)
            if np.max(np.abs(w_new - w_old)) <= tol * np.max(np.abs(w_new)):
                break
        else:
            unconverged += 1
        w[n + 1] = w_new

    if unconverged:
        warnings.warn(f"Picard iteration did not converge in {unconverged} of {t.size - 1} steps", stacklevel=2)
    return w[1:]


def _to_banded(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> np.ndarray:
    """Pack tridiagonal coefficients into ``scipy.linalg.solve_banded`` form.

    ``ab[u + i - j, j] == A[i, j]`` with one upper diagonal (``u = 1``).
    """
    ab = np.zeros((3, len(b)))
    ab[0, 1:] = c[:-1]  # superdiagonal
    ab[1, :] = b  # main diagonal
    ab[2, :-1] = a[1:]  # subdiagonal
    return ab


def solve_linear_radial_diffusion(
    num_nodes: int, num_steps: int, w_initial: float, r_b: float, t_final: float
) -> np.ndarray:
    """Axisymmetric linear diffusion ``dw/dt = (1/r) d/dr (r dw/dr)``.

    Dirichlet (``w = 1``) at the borehole ``r_b``, no flux at ``r = 1``.

    Returns
    -------
    w : ndarray, shape (num_steps, num_nodes)
    """
    dr = (1 - r_b) / (num_nodes - 1)
    r_nodes = r_b + np.arange(num_nodes) * dr
    r_faces = r_b + (np.arange(1, num_nodes) - 0.5) * dr

    V = np.zeros(num_nodes)
    V[0] = 0.5 * (r_faces[0] ** 2 - r_nodes[0] ** 2)
    V[1:-1] = 0.5 * (r_faces[1:] ** 2 - r_faces[:-1] ** 2)
    V[-1] = 0.5 * (r_nodes[-1] ** 2 - r_faces[-1] ** 2)

    dt = t_final / (num_steps - 1)
    alpha = dt / dr

    a = np.zeros(num_nodes)
    b = np.zeros(num_nodes)
    c = np.zeros(num_nodes)
    gamma = alpha / V[1:-1]
    a[1:-1] = -gamma * r_faces[:-1]
    c[1:-1] = -gamma * r_faces[1:]
    b[1:-1] = 1.0 - a[1:-1] - c[1:-1]

    b[0] = 1.0  # Dirichlet at the borehole
    a[-1] = (-alpha / V[-1]) * r_faces[-1]  # no flux at r = 1
    b[-1] = 1 - a[-1]

    ab = _to_banded(a, b, c)
    w = np.zeros((num_steps, num_nodes))
    w[0, :] = w_initial
    for n in range(num_steps - 1):
        rhs = w[n, :].copy()
        rhs[0] = 1.0
        w[n + 1, :] = solve_banded((1, 1), ab, rhs)
    return w
