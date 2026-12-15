"""ObLoS obstruction-loss model.

ObLoS itself (lanfer2026oblos) is a website-based trace generator
(``models/ObLoS/website``) with no CLI: it fetches a route from a
self-hosted OSRM instance, queries the public Overpass API for bridges/
tunnels along it, resolves each obstruction's width via a 4-tier fallback
(BASt registry -> explicit OSM tag -> rule-based OSM-tag estimate -> a
trained neural-network estimate, see ``models/ObLoS/website/meta/``), and
exports a ``timestamp,lossTime`` CSV -- exactly the format used here.

Two ways to obtain that trace for COSME:

  1. **Primary (used by this demo)**: the TZ_CarDataset/Zimmermann drives
     already ship real, measured obstacle-only loss traces --
     ``ping_results_FHP_loss_trace_filtered_reconfig.csv`` in each
     ``models/Zimmermann/clipped_measurements/measurement-*`` directory is
     the real obstruction-loss signal (Starlink-handover losses already
     removed) for that real drive on the real Osnabrück<->Hannover route.
     Using real data sidesteps needing a live OSRM/Overpass round trip for
     the primary demo route, and is what makes trace-level validation
     against ground truth possible at all (see validation.py).

  2. **Secondary / best-effort ("bring your own route")**: `generate_live()`
     below documents the glue needed to reproduce the website's pipeline
     headlessly for an arbitrary route. This requires a self-hosted OSRM
     instance and internet access to the public Overpass API, neither of
     which is available in this development sandbox, so this path is
     documented but not exercised here -- it must be validated on-site
     before being relied on for a live conference demo.
"""
from __future__ import annotations

import glob
import os

import pandas as pd

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
CLIPPED_DIR = os.path.join(REPO_ROOT, "models", "Zimmermann", "clipped_measurements")


def list_available_drives(clipped_dir: str = CLIPPED_DIR) -> list[str]:
    return sorted(os.path.basename(d) for d in glob.glob(os.path.join(clipped_dir, "measurement-*-multicar-onlyping")))


def load_obstruction_trace(drive_name: str, clipped_dir: str = CLIPPED_DIR) -> pd.DataFrame:
    """Real obstacle-only ``timestamp,lossTime`` trace for a named drive.

    Falls back to the root-clipped variant for the handful of drives that
    only shipped that file (see zimmermann.py's ``_trace_pair_for_dir``).
    """
    meas_dir = os.path.join(clipped_dir, drive_name)
    for name in ("ping_results_FHP_loss_trace_filtered_reconfig.csv",
                 "ping_results_FHP_root_clip_loss_trace_filtered_reconfig.csv"):
        path = os.path.join(meas_dir, name)
        if os.path.exists(path):
            return pd.read_csv(path)
    raise FileNotFoundError(f"no obstacle-loss trace found for drive {drive_name!r} in {meas_dir}")


def as_boolean_series(trace: pd.DataFrame, timestamps) -> "pd.Series[bool]":
    """Expand a (timestamp, lossTime) event trace into a boolean in-loss series."""
    import numpy as np

    ts = np.asarray(timestamps)
    out = np.zeros(len(ts), dtype=bool)
    for _, row in trace.iterrows():
        start, dur = row["timestamp"], row["lossTime"]
        out |= (ts >= start) & (ts < start + dur)
    return out


def generate_live(start_lat: float, start_lon: float, end_lat: float, end_lon: float,
                   osrm_url: str = "http://localhost:5000", obstacle_data_path: str | None = None):
    """Best-effort headless port of the ObLoS website pipeline. NOT exercised in this sandbox.

    Requires (documented, not implemented as running code here since none of
    these services are reachable from this development environment):
      1. A self-hosted OSRM server at `osrm_url` (the website hardcodes
         localhost:5000, see models/ObLoS/website/src/osrm-api/index.ts) to
         resolve a car route between the two points via `/route`.
      2. `obstacle_data.json` (models/ObLoS/website/public/, ~52MB, OSM-way-id
         -> 4-tier width fallback) available locally instead of served over
         HTTP by the dev server.
      3. Internet access to the public Overpass API
         (https://overpass-api.de/api/interpreter) to find bridges/tunnels
         along the resolved route, rate-limited (default 60s between
         requests in the website code).
      4. Re-implementing the per-crossing loss-time computation from
         `obstacle-data-processing.tsx` (width-based obstructed distance /
         speed-at-obstacle) in Python, or shelling out to a small Node
         script that imports the existing TS modules directly.

    Raises NotImplementedError since none of (1)-(3) are available here;
    kept as a documented extension point rather than a silent stub.
    """
    raise NotImplementedError(
        "Live ObLoS generation requires a self-hosted OSRM instance and Overpass API access, "
        "neither available in this environment. Use load_obstruction_trace() with a real "
        "clipped_measurements drive for the primary (TZ_CarDataset) demo route instead."
    )


if __name__ == "__main__":
    drives = list_available_drives()
    print(f"{len(drives)} real obstruction-loss drives available")
    sample = load_obstruction_trace(drives[0])
    print(f"drive={drives[0]} n_events={len(sample)} total_loss_s={sample['lossTime'].sum():.2f}")
