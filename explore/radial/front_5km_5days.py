"""Which (k_n, w_i, m_q) make a radial ramp front reach L = 5 km in T = 5 days?

Front model as in ``explore/field_data/soultz/crossover.py`` (sum of the rigid and soft asymptotes):

    ell(t) = ETA_F sqrt(D t) + ZETA_F k^(1/8) m_pq^(3/8) t^(7/8),

with k = k_n / (12 mu), D = k w_i^3, m_pq = m_q / (2 pi). For given k_n and w_i,
D (and so the rigid term) is fixed; the ramp slope m_q is then solved from
ell(T) = L. If the rigid term alone already exceeds L, no ramp is needed.

Wellhead overpressure (rough, soft regime): the injected volume V = m_q T^2 / 2
fills a disc of radius L with the front-form opening
dw(r) = dw_well (1 - r/L)^(1/3), so V = pi L^2 * SHAPE * dw_well, and
dp_well ~ k_n dw_well. Least reliable when the rigid term dominates.
"""

import numpy as np
from scipy.special import gamma

from fracinj.solvers import closed_form

ETA_F = closed_form.rigid_stress_front("neumann", i=1, geometry="radial")  # 1.610
ZETA_F = closed_form.front_approximation(
    3, "neumann", i=1, geometry="radial"
).zeta_front  # 1.046
MU, DAY = 1e-3, 86_400  # Pa s, s
L, T = 5000.0, 5 * DAY  # target: front at 5 km after 5 days

# disc mean of (1 - r/L)^(1/3): 2 int_0^1 s (1-s)^(1/3) ds = 2 B(2, 4/3) ~ 0.643
SHAPE = 2 * gamma(2) * gamma(4 / 3) / gamma(10 / 3)

K_N = [10e9, 30e9, 100e9, 300e9, 1000e9]  # Pa/m
W_I = [1e-6, 10e-6, 30e-6, 60e-6, 100e-6]  # m

print(f"rigid only: D = {(L / (ETA_F * np.sqrt(T))) ** 2:.1f} m^2/s")
for k_n in K_N:
    k = k_n / (12 * MU)
    print(f"\nk_n = {k_n / 1e9:g} GPa/m")
    for w_i in W_I:
        D = k * w_i**3
        rest = L - ETA_F * np.sqrt(D * T)  # what the soft term must supply
        if rest <= 0:
            print(f"  w_i = {w_i * 1e6:4.0f} um  D = {D:8.3g} m^2/s  rigid alone reaches L")
            continue
        b = rest / T ** (7 / 8)
        m_pq = ((b / ZETA_F) ** 8 / k) ** (1 / 3)
        m_q = 2 * np.pi * m_pq  # m^3/s^2
        t_star = k * w_i**4 / m_pq
        V = m_q * T**2 / 2
        dw_well = V / (np.pi * L**2 * SHAPE)
        print(
            f"  w_i = {w_i * 1e6:4.0f} um  D = {D:8.3g} m^2/s  "
            f"m_q = {m_q * 1e3 * DAY:6.2f} l/s/day (Q(T) = {m_q * T * 1e3:6.1f} l/s)  "
            f"t_* = {t_star / DAY:8.3g} d  dp_well ~ {k_n * dw_well / 1e6:6.1f} MPa"
        )
