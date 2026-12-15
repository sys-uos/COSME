"""WetLinks weather-attenuation model.

No model existed for this impairment before COSME. The COSME paper cites
placeholder figures (heavy rain -28% download, light rain -19% download,
upload unaffected) which this implementation replaces with factors *derived
from the real WetLinks measurement CSVs* in
``models/WetLinks-main/Preprocessed_Data/analysis_data_{Osnabrück,Enschede}.csv``
(Laniewski, Lanfer, Meijerink, van Rijswijk-Deij, Aschenbruck, TMA'24).

Method: bucket every 15s iperf measurement by its co-located froggit-station
rain-rate reading (mm/h) into {none, light (0-2mm/h], moderate (2-5mm/h],
heavy (>5mm/h)}, and take each bucket's mean download/upload relative to the
no-rain baseline at the same site. Measured (this repo, computed from the
real CSVs):

    site        bucket     download factor   upload factor
    Osnabrück   light      0.804             0.997
    Osnabrück   moderate   0.714             1.005
    Osnabrück   heavy      0.653             0.967
    Enschede    light      0.878             0.957
    Enschede    moderate   0.700             0.938
    Enschede    heavy      0.569             0.832

These do not match the paper's cited 19%/28% figures, are site-dependent,
and upload is *mostly* but not perfectly unaffected -- documented honestly
rather than silently overwritten with the nicer-looking placeholder numbers.
The model operates on *relative* degradation factors (per the paper's own
stated design choice, since absolute Starlink throughput has since changed)
applied to a user-configured nominal download/upload throughput.
"""
from __future__ import annotations

import os
from dataclasses import dataclass

import numpy as np
import pandas as pd

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
DATA_DIR = os.path.join(REPO_ROOT, "models", "WetLinks-main", "Preprocessed_Data")

BUCKET_EDGES_MM_H = (0.0, 2.0, 5.0)  # (none|light], (light|moderate], (moderate|heavy]
BUCKET_NAMES = ("none", "light", "moderate", "heavy")

# Representative constant rain rates for the frontend's weather-preset buttons
# (used instead of real DWD history when the user wants a specific, repeatable
# condition rather than whatever weather actually occurred on a drive's date).
# Each value falls inside its bucket's edges above, away from the boundary.
WEATHER_PRESETS_MM_H = {
    "dry": 0.0,
    "light": 1.5,
    "moderate": 3.5,
    "heavy": 7.0,
}


def constant_rain_series(duration_s: float, preset: str, dt_s: float = 60.0) -> tuple[np.ndarray, np.ndarray]:
    """(time_s, rain_mm_h) arrays holding one of WEATHER_PRESETS_MM_H constant for the full duration.

    dt_s=60 (one point/minute) is enough since the rate is constant; compose()
    linearly interpolates this onto its own finer grid.
    """
    if preset not in WEATHER_PRESETS_MM_H:
        raise ValueError(f"unknown weather preset {preset!r}, expected one of {list(WEATHER_PRESETS_MM_H)}")
    time_s = np.arange(0, duration_s + dt_s, dt_s)
    rain_mm_h = np.full_like(time_s, WEATHER_PRESETS_MM_H[preset], dtype=float)
    return time_s, rain_mm_h


def _bucket(rain_mm_h: float) -> str:
    if rain_mm_h <= 0:
        return "none"
    if rain_mm_h <= BUCKET_EDGES_MM_H[1]:
        return "light"
    if rain_mm_h <= BUCKET_EDGES_MM_H[2]:
        return "moderate"
    return "heavy"


@dataclass
class WetLinksFit:
    site: str
    download_factor: dict  # bucket -> factor
    upload_factor: dict
    n_samples: dict


def fit(site: str = "Osnabrück", data_dir: str = DATA_DIR) -> WetLinksFit:
    path = os.path.join(data_dir, f"analysis_data_{site}.csv")
    df = pd.read_csv(path)
    df = df.dropna(subset=["rain", "download", "upload"])
    df["bucket"] = df["rain"].apply(_bucket)

    baseline_dl = df.loc[df["bucket"] == "none", "download"].mean()
    baseline_ul = df.loc[df["bucket"] == "none", "upload"].mean()

    dl_factor, ul_factor, n_samples = {}, {}, {}
    for b in BUCKET_NAMES:
        sub = df[df["bucket"] == b]
        dl_factor[b] = float(sub["download"].mean() / baseline_dl) if len(sub) else 1.0
        ul_factor[b] = float(sub["upload"].mean() / baseline_ul) if len(sub) else 1.0
        n_samples[b] = int(len(sub))

    return WetLinksFit(site=site, download_factor=dl_factor, upload_factor=ul_factor, n_samples=n_samples)


class WetLinksModel:
    """Applies rain-rate-dependent multiplicative throughput factors."""

    def __init__(self, nominal_download_mbps: float, nominal_upload_mbps: float,
                 site: str = "Osnabrück", fitted: WetLinksFit | None = None):
        self.nominal_download_mbps = nominal_download_mbps
        self.nominal_upload_mbps = nominal_upload_mbps
        self.fit = fitted or fit(site)

    def throughput_at(self, rain_mm_h: float) -> tuple[float, float]:
        """Returns (download_mbps, upload_mbps) at the given rain rate."""
        b = _bucket(rain_mm_h)
        dl = self.nominal_download_mbps * self.fit.download_factor[b]
        ul = self.nominal_upload_mbps * self.fit.upload_factor[b]
        return dl, ul

    def generate(self, time_s: np.ndarray, rain_mm_h: np.ndarray) -> pd.DataFrame:
        buckets = np.array([_bucket(r) for r in rain_mm_h])
        dl_factors = np.array([self.fit.download_factor[b] for b in buckets])
        ul_factors = np.array([self.fit.upload_factor[b] for b in buckets])
        return pd.DataFrame({
            "time_s": time_s,
            "rain_mm_h": rain_mm_h,
            "download_mbps": self.nominal_download_mbps * dl_factors,
            "upload_mbps": self.nominal_upload_mbps * ul_factors,
        })


if __name__ == "__main__":
    for site in ("Osnabrück", "Enschede"):
        f = fit(site)
        print(site)
        for b in BUCKET_NAMES:
            print(f"  {b:9s} n={f.n_samples[b]:6d} dl_factor={f.download_factor[b]:.3f} ul_factor={f.upload_factor[b]:.3f}")
