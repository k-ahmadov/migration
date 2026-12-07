"""Vendenheim (Strasbourg) relocated catalogue: loading, episodes, distances.

Shared by ``distance_time.py`` and ``front_model.py``.

Catalogue: Schmittbuhl et al. (2021, https://doi.org/10.5802/crgeos.71), relocated
by cross-correlation. ``VDHD-Catalogue_Schmittbuhl.xlsx`` (1115 events,
2018-03 to 2021-03) gives the locations; ``VDHD_Catalogue_Schmittbuhl_Mag.xlsx``
is a subset of it (467 events, same IDs and locations) with magnitudes, joined
on event ID.

Origin: event-based, one per episode. The wellheads of GT1 (producer,
48.66169796 N 7.77349337 E) and GT2 (injector, 48.66166457 N 7.77362583 E) are
~10 m apart on one pad, but both wells are strongly deviated (GT1: 5447 m MD /
4644 m TVD; GT2: 6312 m MD / 5011 m TVD), so their open holes lie ~2 km from the
pad and no bottom-hole coordinates are available. The origin is therefore the
median 3D location of the episode's near-well events, i.e. those within
``NEAR_WELL_RADIUS`` (horizontal) of the wellhead; the wellhead is only used
for that classification. Distance is the 3D distance from that origin. A single
origin for all episodes is not used: the 2018 near-well events (GT1 tests) and
the 2019 ones are ~0.6 km apart. The "median of the first 10 events" rule of
Soultz/Basel fails for 2020, where 8 of the first 10 events are in the southern
cluster.
Lat/lon are projected on a local tangent plane. Times are UTC converted to
local time (Europe/Paris), like Soultz.

Two episodes, each: near-well cluster first, a ~5 km cluster (SSE, azimuth
~165-172 deg) later.

* Nov 2019: near-well events from 04/11, a burst on 07-08/11 (~4.3 km deep);
  the southern cluster from 09/11 22:40 and a burst on 12/11 (53 events), then
  activity there into December. One isolated southern event already on 07/11
  01:38. No hydraulic record here (GT2 was being deepened from Nov 2019), so
  t = 0 is the first event of the window (Soultz convention), not an injection
  start.
* Aug-Sep 2020: t = 0 is the first injection, 25/08 16:15 local (digitized,
  ``digitize_injection.py``). Only 2 near-well events (31/08), so the origin
  rests on those two; the southern cluster from 10/09 (~15 d). That cluster already had 8 events on
  07-12/08, before the test (outside the window, t < 0).
"""


from dataclasses import dataclass

import numpy as np
import pandas as pd

from fracinj import paths

CATALOGUE = paths.DATA / "VDHD-Catalogue_Schmittbuhl.xlsx"
CATALOGUE_MAG = paths.DATA / "VDHD_Catalogue_Schmittbuhl_Mag.xlsx"
GT1_WELLHEAD = (48.66169796, 7.77349337)  # lat, lon (WGS84)
R_EARTH = 6371e3
NEAR_WELL_RADIUS = 2.7e3  # m, horizontal from the wellhead: keeps the near-well
# events (1.3-2.6 km) and drops the cluster starting 30/09/2020 (2.86 km)


@dataclass(frozen=True)
class Episode:
    name: str
    start: pd.Timestamp  # window start (local)
    end: pd.Timestamp  # window end (local)
    t0: pd.Timestamp | None  # time origin; None = first event in the window


EPISODES = [
    Episode("Nov 2019", pd.Timestamp(2019, 11, 1), pd.Timestamp(2019, 12, 1), t0=None),
    Episode(
        "Aug-Sep 2020",
        pd.Timestamp(2020, 8, 25),
        pd.Timestamp(2020, 10, 1),
        t0=pd.Timestamp(2020, 8, 25, 16, 15),
    ),
]


def load_catalogue() -> pd.DataFrame:
    """All relocated events: local time, east/north of GT1 wellhead [m], depth, mag."""
    cols = ["ID", "date", "time", "lat", "lon", "depth"]
    df = pd.read_excel(
        CATALOGUE, skiprows=13, header=None, usecols=range(6), names=cols
    )
    mag = pd.read_excel(
        CATALOGUE_MAG, skiprows=13, header=None, usecols=[0, 6], names=["ID", "mag"]
    )
    df = df.merge(mag, on="ID", how="left")
    df["t"] = (
        pd.to_datetime(
            df["date"].dt.strftime("%Y-%m-%d") + " " + df["time"].astype(str)
        )
        .dt.tz_localize("UTC")
        .dt.tz_convert("Europe/Paris")
        .dt.tz_localize(None)
    )
    lat0, lon0 = GT1_WELLHEAD
    df["east"] = R_EARTH * np.cos(np.deg2rad(lat0)) * np.deg2rad(df["lon"] - lon0)
    df["north"] = R_EARTH * np.deg2rad(df["lat"] - lat0)
    return df.sort_values("t").reset_index(drop=True)


def select(cat: pd.DataFrame, ep: Episode) -> tuple[pd.DataFrame, pd.Timestamp]:
    """Events of an episode with ``days`` since its time origin and ``distance``
    [m] (3D) from the median location of its near-well events."""
    ev = cat[(cat["t"] >= ep.start) & (cat["t"] < ep.end)].copy()
    t0 = ev["t"].iloc[0] if ep.t0 is None else ep.t0
    ev = ev[ev["t"] >= t0]
    ev["days"] = (ev["t"] - t0).dt.total_seconds() / 86400
    xyz = ["east", "north", "depth"]
    near = np.hypot(ev["east"], ev["north"]) < NEAR_WELL_RADIUS
    origin = ev.loc[near, xyz].median()
    ev["distance"] = np.sqrt(((ev[xyz] - origin) ** 2).sum(axis=1))
    print(
        f"{ep.name}: {len(ev)} events, t0 = {t0}, origin from {near.sum()} near-well"
        f" events: E {origin.east:.0f} m, N {origin.north:.0f} m, z {origin.depth:.0f} m"
    )
    return ev, t0


