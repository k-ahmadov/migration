"""Radial simulations with the Soultz model parameters, for the GEOT exploration figures.

Shared by ``shut_in.py`` and ``strategies.py``: ``soultz_params`` gives the
parameters of the Soultz model (``explore/field_data/soultz/joint_fit.py``, the
p0 = 55 bar scan set, as ``scripts/geot/fig4_soultz.py``) and ``ensure_run``
simulates a variant once, skipping files that exist.

Runs (``results/halfspace/radial/geot``):

* ``shut-in.hdf5``: the Soultz ramp, injection stopped at shut-in (15.14 d), to 25 d.
* ``ramp.hdf5``: the Soultz ramp, never stopped, to 30 d.
* ``constant.hdf5``: constant rate q_0 = m T_SI / 2, the same volume at shut-in
  T_SI as the ramp, to 30 d.
"""

import sys
from dataclasses import replace

import numpy as np

from fracinj import io, paths, physics

sys.path.insert(0, str(paths.ROOT / "scripts"))
from run_simulation import default_parameters, run_simulation  # pyright: ignore  # noqa: E402

DAY = 86_400
R_W = 0.08  # m, GPK1 open-hole radius (assumed), as joint_fit.py
T_SI = 15.14  # d since the first event: shut-in
SOULTZ_RUN = (
    paths.results_dir("halfspace", "radial", "soultz_joint_fit_shut_in") / "scan-p0-55bar.hdf5"
)
SIM_DIR = paths.results_dir("halfspace", "radial", "geot")


def soultz_params(driver: str = "m_q", value: float | None = None):
    """Parameters of the Soultz model run, with the injection driver replaced."""
    ref = io.read_halfspace(SOULTZ_RUN).params
    value = float(ref.m_q) if value is None else value
    params = default_parameters(driver, value, radial=True)
    return replace(
        params,
        k_n=float(ref.k_n),
        w_i=float(ref.w_i),
        L=float(ref.L),
        dx_min=R_W * np.exp(2),  # the source cell acts as a well of radius R_W
        Nx_p=2**11,
        Nx_sn=2**11,
        Nt=2000,
    )


def ensure_run(name: str, params, t_end_days: float, shut_in_days: float | None = None):
    """Simulate to ``t_end_days`` (once) and return the run."""
    path = SIM_DIR / f"{name}.hdf5"
    if not path.exists():
        SIM_DIR.mkdir(parents=True, exist_ok=True)
        t_c = physics.cubic_scales(params, pin="length").t_c
        run_simulation(
            params,
            path,
            duration=t_end_days * DAY / t_c,
            shut_in=None if shut_in_days is None else shut_in_days * DAY / t_c,
            first_step=1e-4 * DAY / t_c,
        )
    return io.read_halfspace(path)


def all_runs():
    m = soultz_params().m_q
    return {
        "shut-in": ensure_run("shut-in", soultz_params(), 25.0, shut_in_days=T_SI),
        "ramp": ensure_run("ramp", soultz_params(), 30.0),
        "constant": ensure_run("constant", soultz_params("q_0", m * T_SI * DAY / 2), 30.0),
    }


if __name__ == "__main__":
    for name, run in all_runs().items():
        print(name, f"{run.t[-1] / DAY:.1f} d")
