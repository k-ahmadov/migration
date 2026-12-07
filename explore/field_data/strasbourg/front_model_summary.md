# Vendenheim: 1D ramp front models, parameter summary

From `front_model.py`.

$$
\text{linear: } \ell = \eta\sqrt{D t}, \qquad
\text{sum: } \ell = \eta\sqrt{D t} + \zeta\,(A m_q^3)^{1/5}\, t^{7/5}, \qquad A = \frac{k_n}{12\mu},\; D = A w_0^3
$$

$\eta = 1.343$, $\zeta = 0.588$. The front is fitted through one point: its arrival at the
far cluster, $\ell(t_\mathrm{on}) = R_\mathrm{far}$. The front fixes only $D$ and $A m_q^3$.
In Aug–Sep 2020, $k_n$ is set by requiring the model pressure $p(t_\mathrm{on}) \le 100$ bar,
and the table gives the values at that bound. Nov 2019 has no pressure record, so $k_n$, $w_0$
and $m_q$ are not constrained there.

| | Nov 2019 | Aug–Sep 2020 |
|---|---|---|
| $t_\mathrm{on}$, $R_\mathrm{far}$ | 5.23 d, 4694 m | 15.47 d, 4570 m |
| **Linear** $D$ | 27 m²/s | 8.7 m²/s |
| $k_n$ | — | $\le 0.45$ GPa/m |
| $w_0$ | — | $\ge 0.61$ mm |
| $m_q$ | — | $5.6\times10^{-11}$ m²/s² (injected, assumed) |
| **Sum** $D$ (chosen) | 0.05 m²/s | 0.05 m²/s |
| $t_*$ | 0.07 d | 0.39 d |
| $k_n$ | — | $\le 41$ GPa/m |
| $w_0$ | — | 24 µm |
| $m_q$ | — | $9.0\times10^{-13}$ m²/s² ($1.6\%$ of injected) |

The injected ramp is $m_{q,\mathrm{inj}} = 5.6\times10^{-11}$ m²/s², assuming a source length $H = 1000$ m.

Caveats:
- The 2020 injection was cyclic and stopped 9 days before the arrival.
- For Nov 2019, $t = 0$ is the first event, because there is no injection record.
- At the $k_n$ bound, the model pressure at the end of injection is 55 bar (sum) and 26 bar
  (linear), against a measured peak of about 76 bar.
