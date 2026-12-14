# Choosing the seismicity front for Basel 2006

Question: the front used so far (percentile `p` of distance per bin of `N` consecutive
events, `detection.percentile_envelope`) is sensitive to `p` and `N` under bootstrap.
Which estimator is objectively better, and should time windows be used instead?

Data: Basel 2006 events from the injection start to the rate cut (5.41 d, 2050 events),
distance from the median of the first 10 events (`io.load("basel")`), as in
`../crossover.py` and `../joint_fit.py`. Front model: the 1D ramp sum of asymptotes
`R = a t^(1/2) + b t^(7/5)`, compared through the crossover time `t*`
(`(a/b)^(10/9) / 2.50`, independent of an overall scale factor on the front) and the
exponent `alpha` of a free power law `R = A t^alpha`.

## Estimators compared (`front_methods.py`)

| name | what it does | tuning |
|---|---|---|
| event bins (current) | percentile `p` of r per bin of `N` events, then fit | `p`, `N` |
| time windows | percentile `p` of r per window `dt` (>= 5 events), then fit | `p`, `dt` |
| quantile regression (QR) | fits the `tau`-quantile curve to *all* events (check-loss LP, HiGHS); the sum model is linear in (a, b), the power law is linear in log space | `tau` |
| MLE edge | maximum likelihood of a sharp front `R(t)`: events fill `[0, R]` with density `(k+1) u^k`, `u = r/R`, blurred by Gaussian location error `sigma` (folded at r = 0), plus a uniform outlier fraction `eps` | none (k, sigma, eps are fitted) |

## Results

**Bootstrap sweep** (`sweep.py`, 200 replicates per setting; resampled events plus a
random bin offset or window phase), `fig2_sensitivity.png`:

- Event bins: `N` matters little (p = 75: t* = 1.5-1.8 d for N = 20-150); `p` dominates
  (t* from ~0.6 d at p = 50 to > 10 d at p = 95; alpha from ~0.9 to ~0.4). The bootstrap
  spread blows up for p >= 90.
- Time windows: worse. t* depends strongly on `dt` as well as on `p` (p = 75: 1.5 to 4.6 d
  for dt = 1-12 h). The event rate grows ~10x during the ramp, so fixed windows are
  either nearly empty early or too wide late.
- QR: 2-3x narrower bootstrap bands than the bins, but t* still increases smoothly with
  `tau` (0.9 d at 0.5 to 4.5 d at 0.9). The drift is a property of the cloud, not of the
  binning.

**Synthetic recovery** (`synthetic.py`, 100 catalogues with the real event times and a
known front, k, sigma and eps from the MLE fit), `fig3_synthetic_recovery.png`:

- Without noise every quantile of a self-similar cloud is `c_p R(t)`, so all methods
  should return the true t*. QR does so for every tau; event bins nearly; time windows are
  biased ~10-15 % low.
- With Basel-like noise (sigma ~ 78 m, eps ~ 1 %) every percentile/quantile method
  drifts upward with p, reproducing the drift seen in the real data (fig2, right column).
- **Interpretation:** location error is roughly constant in metres, so it inflates the upper
  percentiles while the front is small (R < ~150 m before ~1-2 d) and hardly later.
  This flattens the curve and raises t*, more for higher p. No choice of p is unbiased.
- The MLE edge recovers the truth: t* = 0.62 d (median of the synthetic fits) against
  0.66 d true (0.65 d without noise).

**MLE edge on Basel:** t* = 0.66 d (68 % bootstrap 0.43-0.87), a = 44 m/d^0.5,
b = 28 m/d^1.4, apparent alpha = 1.16, k = 1.8, sigma = 78 m, eps = 1 %.
`fig4_selfsimilarity_check.png`: the predicted distribution of r/R(t) matches the data in
the middle and last thirds of the record; it is slightly off at small r/R in the first
third.

## Conclusions

1. Switching to time windows does not help: it swaps N for dt, which matters more, and
   adds a bias.
2. The sensitivity comes mainly from p, through location error, not from N.
3. Recommended: the MLE edge fit. It uses every event, has no binning parameter, models
   the location error, and estimates the front itself (the 100 % edge), not `c_p` times
   it. That matters for `joint_fit.py`: the p75/N50 envelope gives a ~ 72, the edge
   fit gives a ~ 44, so D = (a/ETA)^2 is ~2.6x smaller.
4. A simpler fallback: QR at tau = 0.5-0.6 (smallest noise bias), with the amplitude
   reported as a fraction of the front.

## Caveats

- The result depends on the error model. Without folding the Gaussian at r = 0 the MLE
  gave t* ~ 1.4 d, and the synthetic test showed that version was biased.
- The early prefactor `a` is weakly constrained: sigma > R before ~1 d (wide band in fig1).
- sigma = 78 m is fitted. It should be checked against the catalogue's location
  uncertainties; fixing sigma to a known value would make the fit more robust.
- The in-cloud density `u^k` is assumed constant in time (self-similar cloud);
  fig4 shows this is roughly but not perfectly true early on.

## Running

```
python explore/field_data/basel/front_estimators/sweep.py      # ~1.5 min on many cores -> sweep.npz
python explore/field_data/basel/front_estimators/synthetic.py  # ~5 min, needs sweep.npz -> synthetic.npz
python explore/field_data/basel/front_estimators/figures.py    # fig1-fig4
```

`sweep.py` and `synthetic.py` use a multiprocessing pool (up to 96 workers).
