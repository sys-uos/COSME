"""Real historical weather for validation drives, from DWD (via Bright Sky).

Per user request: gather weather for the validation drives from the German
Weather Service (DWD) rather than an unaligned/synthetic rain overlay. We use
`Bright Sky <https://brightsky.dev>`_, an open, key-free JSON API that wraps
DWD's historical station observations and resolves a given lat/lon/date to
the nearest DWD station -- confirmed reachable from this environment
(``api.brightsky.dev``, HTTP 200, returns hourly ``precipitation`` in mm).

Each ``clipped_measurements/measurement-*`` directory is a real drive with a
GPS trace (``gps_location_results_root.csv``) carrying absolute timestamps.
:func:`weather_for_drive` reads that trace, takes its midpoint lat/lon/time,
and fetches the real hourly precipitation covering the drive's duration --
letting validation.py compose obstruction + reconfiguration + weather for
the *same real drive*, instead of validating weather separately.

Responses are cached to disk (``traces/weather_cache/``) since fetching is a
network call and we want repeated validation runs to be reproducible/offline
after the first fetch.
"""
from __future__ import annotations

import json
import os
from datetime import datetime, timedelta, timezone

import pandas as pd
import requests

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
CACHE_DIR = os.path.join(REPO_ROOT, "traces", "weather_cache")
BRIGHTSKY_URL = "https://api.brightsky.dev/weather"


class WeatherUnavailable(Exception):
    """Raised when DWD/Bright Sky can't be reached and no cache exists."""


def _cache_path(lat: float, lon: float, date: str) -> str:
    key = f"{round(lat, 3)}_{round(lon, 3)}_{date}"
    return os.path.join(CACHE_DIR, f"{key}.json")


def fetch_hourly_precipitation(lat: float, lon: float, date: str, timeout_s: float = 8.0) -> pd.DataFrame:
    """Hourly precipitation (mm) for the DWD station nearest (lat, lon) on `date` (YYYY-MM-DD).

    Cached to disk; falls back to cache if the network call fails.
    """
    os.makedirs(CACHE_DIR, exist_ok=True)
    cache_file = _cache_path(lat, lon, date)
    if os.path.exists(cache_file):
        with open(cache_file) as f:
            payload = json.load(f)
    else:
        try:
            resp = requests.get(
                BRIGHTSKY_URL, params={"lat": lat, "lon": lon, "date": date}, timeout=timeout_s
            )
            if resp.status_code == 404:
                # No station data for this date/location (e.g. a GPS outlier
                # far from the route, or a gap in DWD's archive) -- treat as
                # "no observation," not a hard failure.
                payload = {"weather": []}
            else:
                resp.raise_for_status()
                payload = resp.json()
        except requests.RequestException as e:
            raise WeatherUnavailable(f"Bright Sky/DWD request failed and no cache at {cache_file}: {e}") from e
        with open(cache_file, "w") as f:
            json.dump(payload, f)

    records = payload.get("weather", [])
    if not records:
        return pd.DataFrame(columns=["timestamp", "precipitation_mm"])
    df = pd.DataFrame(records)[["timestamp", "precipitation"]]
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
    df = df.rename(columns={"precipitation": "precipitation_mm"})
    return df


def weather_for_drive(gps_csv_path: str) -> pd.DataFrame:
    """Real hourly precipitation for a clipped_measurements drive's GPS trace.

    Uses the trace's midpoint lat/lon (route location doesn't move enough
    within one ~75km drive to need per-sample station lookups) and spans the
    date(s) the drive covers.
    """
    gps = pd.read_csv(gps_csv_path)
    if gps.empty:
        raise WeatherUnavailable(f"empty GPS trace: {gps_csv_path}")
    gps["Timestamp"] = pd.to_datetime(gps["Timestamp"], utc=True, format="ISO8601")
    mid = gps.iloc[len(gps) // 2]
    lat, lon = float(mid["Latitude"]), float(mid["Longitude"])

    start_date = gps["Timestamp"].min().date()
    end_date = gps["Timestamp"].max().date()

    frames = []
    d = start_date
    while d <= end_date:
        frames.append(fetch_hourly_precipitation(lat, lon, d.isoformat()))
        d += timedelta(days=1)
    combined = pd.concat(frames, ignore_index=True).drop_duplicates("timestamp").sort_values("timestamp")
    combined.attrs["station_lat"] = lat
    combined.attrs["station_lon"] = lon
    return combined


def precipitation_at(weather_df: pd.DataFrame, ts: pd.Timestamp) -> float:
    """Nearest-hour precipitation (mm) at an absolute timestamp."""
    if weather_df.empty:
        return 0.0
    idx = (weather_df["timestamp"] - ts).abs().idxmin()
    return float(weather_df.loc[idx, "precipitation_mm"])


if __name__ == "__main__":
    import sys

    drive = sys.argv[1] if len(sys.argv) > 1 else (
        "models/Zimmermann/clipped_measurements/measurement-2025-07-03_18-34-multicar-onlyping/"
        "gps_location_results_root.csv"
    )
    df = weather_for_drive(os.path.join(REPO_ROOT, drive))
    print(f"station=({df.attrs.get('station_lat')}, {df.attrs.get('station_lon')})")
    print(df.describe())
    print(f"total precipitation over window: {df['precipitation_mm'].sum():.2f} mm, "
          f"max hourly: {df['precipitation_mm'].max():.2f} mm")
