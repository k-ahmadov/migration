"""Digitize the Vendenheim (Strasbourg) Aug-Sep 2020 hydraulic test from a screenshot.

The only record of this test is a figure (``data/Screenshot From 2026-12-07
15-37-00.png``): injection rate (blue), production rate (red), digitized
reservoir overpressure (green dots), on a date axis 25/08-07/09/2020. This script
extracts the curves by colour masking and writes them to ``HYDRAULIC_CSV``:

    time (local, naive), q_inj [m3/h], q_prod [m3/h], p [bar] (NaN where no dot)

Method: the axes are calibrated from the frame pixels (x: 25/08 00:00 -> 07/09
00:00; y: 0 -> 500 bar or m3/h), the legend box is masked out, and per pixel
column the topmost pixel of the curve colour is taken as the value (rate is a
staircase, so a column with no coloured pixel is 0); pressure is the mean height
of the green pixels in the column. Resolution is one pixel column, ~11.5 min,
and ~0.5 bar / m3/h vertically; stair edges may be off by a column.

Caveat: the figure's time zone is not stated; it is assumed to be local time
(CEST, UTC+2), as for the Soultz hydraulic record.
"""

# %%
import numpy as np
import pandas as pd
from PIL import Image

from fracinj import paths

SCREENSHOT = paths.DATA / "Screenshot From 2026-12-07 15-37-00.png"
HYDRAULIC_CSV = paths.DATA / "vdhd2020_digitized_rate_pressure.csv"

# axis calibration (pixel -> data), read off the frame and tick labels
X0_PX, X1_PX = 181, 1813  # left / right frame = 25/08 00:00, 07/09 00:00
X0_DATE, X1_DATE = pd.Timestamp(2020, 8, 25), pd.Timestamp(2020, 9, 7)
Y0_PX, Y1_PX = 1000, 39  # bottom / top frame = 0, 500
Y0_VAL, Y1_VAL = 0.0, 500.0
LEGEND = (1150, 1800, 50, 400)  # x_min, x_max, y_min, y_max (pixels) to ignore


def _masks(img: np.ndarray) -> dict[str, np.ndarray]:
    r, g, b = (img[..., i].astype(int) for i in range(3))
    masks = {
        "q_inj": (b > 180) & (r < 120) & (g > 80) & (g < 160),
        "q_prod": (r > 150) & (g < 80) & (b < 80),
        "p": (g > 150) & (r < 160) & (b < 100),
    }
    x_min, x_max, y_min, y_max = LEGEND
    for m in masks.values():
        m[y_min:y_max, x_min:x_max] = False
    return masks


def _px_to_value(y_px):
    return Y0_VAL + (y_px - Y0_PX) * (Y1_VAL - Y0_VAL) / (Y1_PX - Y0_PX)


def digitize(path=SCREENSHOT) -> pd.DataFrame:
    img = np.asarray(Image.open(path).convert("RGB"))
    masks = _masks(img)
    cols = np.arange(X0_PX + 1, X1_PX)
    out = {}
    for name, m in masks.items():
        m = m[:, cols]
        has = m.any(axis=0)
        if name == "p":
            rows = np.arange(m.shape[0])[:, None]
            y = np.where(has, (rows * m).sum(0) / np.maximum(m.sum(0), 1), np.nan)
            out[name] = _px_to_value(y)
        else:
            top = np.where(has, m.argmax(axis=0), Y0_PX)
            out[name] = np.clip(_px_to_value(top), 0, None)
    frac = (cols - X0_PX) / (X1_PX - X0_PX)
    span_s = (X1_DATE - X0_DATE).total_seconds()
    out["time"] = X0_DATE + pd.to_timedelta(frac * span_s, unit="s")
    return pd.DataFrame(out, columns=["time", "q_inj", "q_prod", "p"])


# %%
if __name__ == "__main__":
    df = digitize()
    df.to_csv(HYDRAULIC_CSV, index=False, float_format="%.2f")
    print(f"wrote {len(df)} rows to {HYDRAULIC_CSV}")
    on = df.loc[df.q_inj > 0, "time"]
    print("injection from", on.iloc[0], "to", on.iloc[-1])
    print("max q_inj [m3/h]", df.q_inj.max(), " max p [bar]", np.nanmax(df.p))
    vol = (df.q_inj * df.time.diff().dt.total_seconds() / 3600).sum()
    print(f"injected volume ~{vol:.0f} m3")
