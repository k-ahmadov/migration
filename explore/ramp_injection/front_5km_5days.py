"""Which (k_n, w_i, m_q) make a planar (line-source) ramp front reach L = 5 km in T = 5 days?

Planar counterpart of ``explore/radial/front_5km_5days.py``. The aperture obeys
w_t = (k w^3 w_x)_x on x > 0 with the flux -k w^3 w_x = m_q t at x = 0, so m_q
(m^2/s^2) is the ramp slope per unit length of the line source and per wing. A
line source of length H feeding both wings takes a total slope M = 2 H m_q.
The front is the sum of the asymptotes

    rigid (n = 0):  ell = ETA_F sqrt(D t),                ETA_F  = 1.343
    soft  (n = 3):  ell = ZETA_F (k m_q^3)^(1/5) t^(7/5), ZETA_F = 0.588

with k = k_n / (12 mu) and D = k w_i^3. The soft prefactor is exact: the unit
problem (k = m_q = 1) has front ZETA_F t^(7/5) (mass balance of the front-form
profile, ``closed_form.front_approximation``), and rescaling gives
(k m_q^3)^(1/5). The crossover time scale is t_* = (k w_i^5 / m_q^2)^(1/3), and
the asymptotes cross at t_x = (ETA_F / ZETA_F)^(10/9) t_* = 2.50 t_*.

For given k_n and w_i the rigid term is fixed, and m_q is solved from
ell(T) = L. If the rigid term alone already exceeds L, no ramp is needed.

Wellhead overpressure (rough, soft regime): the volume per wing and unit length
V = m_q T^2 / 2 fills 0 < x < L with the front-form opening
dw(x) = dw_well (1 - x/L)^(1/3), so V = SHAPE L dw_well with
SHAPE = int_0^1 (1-s)^(1/3) ds = 3/4, and dp_well ~ k_n dw_well.

Plane strain needs the source length H to be much longer than the front
distance, H >> L = 5 km. The total rates below are for H = H_REF and only
illustrate the scale.
"""

import numpy as np

from fracinj.solvers import closed_form

ETA_F = closed_form.rigid_stress_front("neumann", i=1, geometry="planar")  # 1.343
ZETA_F = closed_form.front_approximation(
    3, "neumann", i=1, geometry="planar"
).zeta_front  # 0.588
ALPHA, BETA = 1 / 2, 7 / 5  # planar ramp front exponents (rigid, soft)
MU, DAY = 1e-3, 86_400  # Pa s, s
L, T = 5000.0, 5 * DAY  # target: front at 5 km after 5 days
SHAPE = 3 / 4  # line mean of (1 - x/L)^(1/3)
H_REF = 1000.0  # m, illustrative source length for the total rate

K_N = [10e9, 30e9, 100e9, 300e9, 1000e9]  # Pa/m
W_I = [1e-6, 10e-6, 30e-6, 60e-6, 100e-6]  # m

to_lsd = 1e3 * DAY  # m^2/s^2 -> (l/s)/day per metre

print(f"rigid only: D = {(L / (ETA_F * np.sqrt(T))) ** 2:.1f} m^2/s")
print(f"t_x / t_* = {(ETA_F / ZETA_F) ** (1 / (BETA - ALPHA)):.2f}")
for k_n in K_N:
    k = k_n / (12 * MU)
    print(f"\nk_n = {k_n / 1e9:g} GPa/m")
    for w_i in W_I:
        D = k * w_i**3
        rest = L - ETA_F * np.sqrt(D * T)  # what the soft term must supply
        if rest <= 0:
            print(f"  w_i = {w_i * 1e6:4.0f} um  D = {D:8.3g} m^2/s  rigid alone reaches L")
            continue
        b = rest / T**BETA
        m_q = ((b / ZETA_F) ** 5 / k) ** (1 / 3)  # m^2/s^2, per metre, per wing
        t_star = (k * w_i**5 / m_q**2) ** (1 / 3)
        dw_well = m_q * T**2 / 2 / (SHAPE * L)
        M = 2 * H_REF * m_q  # total slope for a source of length H_REF
        print(
            f"  w_i = {w_i * 1e6:4.0f} um  D = {D:8.3g} m^2/s  "
            f"m_q = {m_q * to_lsd:8.2e} (l/s)/day/m  "
            f"[H = {H_REF / 1e3:g} km: M = {M * to_lsd:7.1f} l/s/day, "
            f"Q(T) = {M * T * 1e3:7.0f} l/s]  "
            f"t_* = {t_star / DAY:8.3g} d  dp_well ~ {k_n * dw_well / 1e6:6.1f} MPa"
        )
