"""Run the FVM aperture solve + elastic half-space solve and store the result.

python scripts/run_simulation.py            # settings in ``main``

Two geometries, chosen by ``params.radial``:

- plane strain (``radial = 0``): line source at x = 0, ``q_0`` / ``m_q`` per unit
  length (m^2/s, m^2/s^2); FFT stress solve on the mirrored domain [-L, L].
- axisymmetric (``radial = 1``): point source at r = 0, ``q_0`` / ``m_q`` total
  volume rate (m^3/s, m^3/s^2); Hankel-transform stress solve on [0, L].

Pass ``shut_in`` to ``run_simulation`` to stop injection at that fraction of t_c.

Meshes: ``params.dx_min`` (m) sets the smallest cell, at the source, and
``first_step`` the first time step (fraction of t_c); both then grow
geometrically. Zero / ``None`` gives uniform meshes.
"""

from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
from scipy.interpolate import make_interp_spline

from fracinj import paths, physics
from fracinj.io import save_run
from fracinj.solvers import aperture, elastic
from fracinj.types import Field, Parameters, Vector


@dataclass(frozen=True)
class FVMResult:
    x: Vector
    t: Vector
    p: Field
    w: Field


def run_fvm(params: Parameters) -> FVMResult:
    nx, nt = int(params.Nx_p), int(params.Nt)
    if nx <= 1 or nt <= 1 or params.T <= 0:
        raise ValueError("need Nx_p > 1, Nt > 1, T > 0")

    scales = physics.cubic_scales(params, pin="length")
    x = aperture.geometric_mesh(nx, params.dx_min, params.L)
    t = aperture.geometric_mesh(nt, params.dt_min, params.T)
    w_hat = aperture.solve_diffusion(
        x / params.L,
        t / scales.t_c,
        w_initial=params.w_i / scales.w_c,
        k_func=lambda w: w**3,
        left_bc_constant_rate=physics.is_constant_rate(params),
        t_stop=params.t_stop / scales.t_c if params.t_stop > 0 else None,
        radial=physics.is_radial(params),
    )
    w = w_hat * scales.w_c
    return FVMResult(
        x=x,
        t=t[1:],  # the solver drops the initial condition
        p=params.k_n * (w - params.w_i),
        w=w,
    )


def run_elastic(params: Parameters, x: Vector, p_tx: Field) -> Field:
    """Induced normal stress change on the FVM grid, shape ``(n_t, n_x)``, in Pa.

    The solves are linear, so the pressure goes in dimensional (Pa) and the
    stress comes out in Pa; only the lengths are scaled, by L. Both run on a
    uniform grid of ``Nx_sn`` points (the FFT needs one), so the pressure is
    interpolated onto it and the stress back onto ``x``. Plane strain mirrors
    the pressure onto [-L, L] (symmetric about the injection point) and keeps
    the x >= 0 half; the axisymmetric solve works on r in [0, L].
    """
    if x.ndim != 1 or p_tx.ndim != 2 or p_tx.shape[1] != x.size:
        raise ValueError("expected p_tx of shape (Nt, Nx) with Nx == x.size")

    # eps = L_k / L_p = E' / (4 k_n L), with the fracture (half-)length as L_p
    eps = physics.plane_strain_modulus(params) / (4.0 * params.k_n * params.L)

    u = np.linspace(0.0, 1.0, int(params.Nx_sn))  # uniform grid, units of L
    p_u = make_interp_spline(x / params.L, p_tx, k=1, axis=1)(u)

    if physics.is_radial(params):
        sn_u, _ = elastic.solve_elastic_joint_axisym(u, p_u, eps)
    else:
        X = np.concatenate((-u[:0:-1], u))  # avoid double-counting x=0
        Pi = np.concatenate((p_u[:, :0:-1], p_u), axis=1)
        sn_u, _ = elastic.solve_elastic_joint(X, Pi, eps)
        sn_u = sn_u[:, u.size - 1 :]  # x >= 0 half

    return make_interp_spline(u, sn_u, k=1, axis=1)(x / params.L)


TIP_TOL = elastic.DECAY_TOL  # the stress solvers' "not decayed" threshold


def truncate_at_tip(fvm: FVMResult, tol: float = TIP_TOL) -> FVMResult:
    """Drop every step from the first one where the pressure at x = L exceeds
    ``tol * max(p)``: beyond it the stress solve (unbounded fracture, zero
    pressure past L) is no longer valid."""
    reached = np.abs(fvm.p[:, -1]) > tol * np.abs(fvm.p).max(axis=1)
    if not reached.any():
        return fvm
    n_keep = int(np.argmax(reached))
    if n_keep == 0:
        raise ValueError("pressure is at x = L from the first step; increase L")
    print(f"Front reached x = L at t = {fvm.t[n_keep]:.3g} s; truncating")
    return FVMResult(x=fvm.x, t=fvm.t[:n_keep], p=fvm.p[:n_keep], w=fvm.w[:n_keep])


def run_simulation(
    params: Parameters,
    out_filepath: Path,
    shut_in: float | None = None,
    duration: float = 2.0,
    first_step: float | None = None,
) -> None:
    """Simulate ``duration * t_c`` and save to ``out_filepath``.

    ``shut_in``: stop injecting at ``shut_in * t_c`` (``None``: inject throughout).
    ``first_step``: first time step ``first_step * t_c``, later steps growing
    geometrically (``None``: uniform steps).
    ``params`` is not modified; the saved copy records what was actually run.
    """
    t_c = physics.cubic_scales(params, pin="length").t_c
    params = replace(
        params,
        T=duration * t_c,
        t_stop=shut_in * t_c if shut_in is not None else 0.0,
        dt_min=first_step * t_c if first_step is not None else 0.0,
    )
    geometry = "axisymmetric" if physics.is_radial(params) else "plane strain"
    print(f"{geometry}: simulation duration {params.T:.3g} s (t_c = {t_c:.3g} s)")
    if params.t_stop > 0:
        print(f"Shut-in at t = {params.t_stop:.3g} s")

    fvm = run_fvm(params)
    print("FVM simulation finished")

    fvm = truncate_at_tip(fvm)
    # record what is actually stored (t has Nt - 1 entries: no initial condition)
    saved = replace(params, T=float(fvm.t[-1]), Nt=float(fvm.t.size + 1))
    if params.t_stop > saved.T:
        print(f"warning: run ends at t = {saved.T:.3g} s, before shut-in")

    sn = run_elastic(saved, fvm.x, fvm.p)
    print("Elastic half-space solution finished")

    save_run(
        out_filepath,
        t=fvm.t,
        x_vert=fvm.x,
        w=fvm.w,
        p=fvm.p,
        x_sc=fvm.x,
        sn=sn,
        params=saved,
    )
    print(f"Results stored in {out_filepath}")


def sweep(
    params: Parameters,
    field: str,
    values: np.ndarray,
    out_dir: Path,
    **kwargs,
) -> None:
    """Run one simulation per value of ``params.<field>`` (``params`` is not modified)."""
    for value in values:
        run_params = replace(params, **{field: float(value)})
        print(f"running {field}={value:.1e}")
        run_simulation(run_params, out_dir / f"{field}-{value:.0e}.hdf5", **kwargs)


def default_parameters(bc_param: str, value: float, radial: bool = False) -> Parameters:
    params = Parameters(
        k_n=200e9,
        L=5000.0,
        mu=1e-3,
        w_i=1e-5,
        E=60e9,
        nu=0.25,
        Nx_p=2**13,
        Nx_sn=2**13,
        Nt=2000,
        dx_min=0.1,
        radial=1.0 if radial else 0.0,
    )
    setattr(params, bc_param, value)
    return params


def main() -> None:
    bc = "m_q"
    radial = False
    params = default_parameters(bc, 1e-12, radial=radial)
    out_dir = paths.results_dir("halfspace", "ramp", "long")

    run_simulation(params, out_dir / f"{bc}-{getattr(params, bc):.0e}.hdf5", duration=1.3, first_step=1e-6)

    # sweep(params, "q_0", np.geomspace(1e-10, 1e-6, 5), out_dir)
    # sweep(params, "m_q", np.geomspace(1e-14, 1e-7, 8), out_dir)
    # run_simulation(params, out_dir / "shut-in.hdf5", shut_in=0.5)


if __name__ == "__main__":
    main()
