"""Zimmermann reconfiguration-loss model.

No model existed for this impairment before COSME. It is derived here from
the real FHP (fixed high-precision) ping-loss measurements in
``models/Zimmermann/clipped_measurements/measurement-*-multicar-onlyping/``.

Method (mirrors ``models/Zimmermann/analysis_from_oblos.ipynb``):
Each measurement directory ships two loss traces of the same
``timestamp,lossTime`` format used by ObLoS:

  * ``*_loss_trace.csv``                    -- all packet-loss bursts
  * ``*_loss_trace_filtered_reconfig.csv``  -- the same, with bursts that
    coincide with a Starlink handover removed (i.e. obstruction-only loss)

The set difference between the two, by timestamp, is exactly the set of
reconfiguration-induced loss bursts. We extract those bursts across all
measurement directories, hold out a fraction for validation (see
``validation.py``), and fit a purely empirical distribution (no assumed
parametric family -- the burst-length distribution has no established
closed form) of burst durations on the rest. Samples are drawn directly
from that empirical set (`sample_burst_duration`).
"""
from __future__ import annotations

import glob
import json
import os
import random
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
CLIPPED_DIR = os.path.join(REPO_ROOT, "models", "Zimmermann", "clipped_measurements")
FIT_CACHE = os.path.join(REPO_ROOT, "traces", "zimmermann_fit.json")

# Handover cadence established by Garcia et al. and confirmed empirically here.
RECONFIG_PERIOD_S = 15.0


def _trace_pair_for_dir(meas_dir: str) -> tuple[str, str] | None:
    """Return (full_trace, filtered_trace) csv paths for a measurement dir.

    Prefers the plain FHP trace; some directories only shipped the
    root-clipped variant (the multi-car experiment's reference/root car).
    """
    candidates = [
        ("ping_results_FHP_loss_trace.csv", "ping_results_FHP_loss_trace_filtered_reconfig.csv"),
        ("ping_results_FHP_root_clip_loss_trace.csv", "ping_results_FHP_root_clip_loss_trace_filtered_reconfig.csv"),
    ]
    for full_name, filt_name in candidates:
        full_path = os.path.join(meas_dir, full_name)
        filt_path = os.path.join(meas_dir, filt_name)
        if os.path.exists(full_path) and os.path.exists(filt_path):
            return full_path, filt_path
    return None


def list_measurement_dirs(clipped_dir: str = CLIPPED_DIR) -> list[str]:
    return sorted(glob.glob(os.path.join(clipped_dir, "measurement-*-multicar-onlyping")))


def extract_reconfig_bursts(meas_dir: str) -> pd.DataFrame:
    """Diff the full vs. filtered loss trace for one measurement dir.

    Returns a DataFrame of rows present in the full trace but absent from
    the filtered (obstacle-only) trace -- i.e. reconfiguration-induced
    bursts -- with an added ``phase`` column (timestamp mod 15s).
    """
    pair = _trace_pair_for_dir(meas_dir)
    if pair is None:
        return pd.DataFrame(columns=["timestamp", "lossTime", "phase"])
    full_path, filt_path = pair
    full = pd.read_csv(full_path)
    filt = pd.read_csv(filt_path)
    if full.empty:
        return pd.DataFrame(columns=["timestamp", "lossTime", "phase"])

    # Timestamps are floats (seconds since measurement start); round to
    # guard against float-repr drift between the two exported files.
    full_keys = set(np.round(full["timestamp"].to_numpy(), 6))
    filt_keys = set(np.round(filt["timestamp"].to_numpy(), 6)) if not filt.empty else set()
    reconfig_mask = ~full["timestamp"].round(6).isin(filt_keys)
    reconfig = full[reconfig_mask].copy()
    reconfig["phase"] = reconfig["timestamp"] % RECONFIG_PERIOD_S
    reconfig["source_dir"] = os.path.basename(meas_dir)
    return reconfig


@dataclass
class ZimmermannFit:
    train_dirs: list[str]
    holdout_dirs: list[str]
    burst_durations_s: list[float] = field(repr=False)
    phase_offset_s: float  # circular-mean phase at which reconfig bursts occur
    n_bursts_total: int

    def to_json(self) -> dict:
        return {
            "train_dirs": self.train_dirs,
            "holdout_dirs": self.holdout_dirs,
            "burst_durations_s": self.burst_durations_s,
            "phase_offset_s": self.phase_offset_s,
            "n_bursts_total": self.n_bursts_total,
        }

    @staticmethod
    def from_json(d: dict) -> "ZimmermannFit":
        return ZimmermannFit(
            train_dirs=d["train_dirs"],
            holdout_dirs=d["holdout_dirs"],
            burst_durations_s=d["burst_durations_s"],
            phase_offset_s=d["phase_offset_s"],
            n_bursts_total=d["n_bursts_total"],
        )


def _circular_mean_phase(phases: np.ndarray, period: float) -> float:
    angles = phases / period * 2 * np.pi
    mean_angle = np.arctan2(np.mean(np.sin(angles)), np.mean(np.cos(angles)))
    if mean_angle < 0:
        mean_angle += 2 * np.pi
    return mean_angle / (2 * np.pi) * period


def fit(holdout_frac: float = 0.2, seed: int = 1337, clipped_dir: str = CLIPPED_DIR) -> ZimmermannFit:
    """Extract reconfig bursts from all measurement dirs and split train/holdout.

    The holdout split is by *measurement directory* (not by individual
    burst) so validation.py never trains and tests on the same drive.
    """
    dirs = list_measurement_dirs(clipped_dir)
    usable = [d for d in dirs if _trace_pair_for_dir(d) is not None]
    skipped = [d for d in dirs if d not in usable]

    rng = random.Random(seed)
    shuffled = usable[:]
    rng.shuffle(shuffled)
    n_holdout = max(1, round(len(shuffled) * holdout_frac))
    holdout_dirs_full = shuffled[:n_holdout]
    train_dirs_full = shuffled[n_holdout:]

    all_bursts = []
    for d in train_dirs_full:
        df = extract_reconfig_bursts(d)
        if not df.empty:
            all_bursts.append(df)
    combined = pd.concat(all_bursts, ignore_index=True) if all_bursts else pd.DataFrame(columns=["lossTime", "phase"])

    phase_offset = float(_circular_mean_phase(combined["phase"].to_numpy(), RECONFIG_PERIOD_S)) if not combined.empty else 0.0

    fitted = ZimmermannFit(
        # Basenames, not the full paths list_measurement_dirs() returns --
        # this cache file gets checked in and re-loaded on whatever machine
        # the repo is cloned to (see validation.py's `os.path.join(CLIPPED_DIR,
        # drive)`, which already assumed this contract even before it was
        # true here).
        train_dirs=sorted(os.path.basename(d) for d in train_dirs_full),
        holdout_dirs=sorted(os.path.basename(d) for d in holdout_dirs_full),
        burst_durations_s=sorted(combined["lossTime"].tolist()) if not combined.empty else [],
        phase_offset_s=phase_offset,
        n_bursts_total=int(len(combined)),
    )
    if skipped:
        print(f"[zimmermann] skipped {len(skipped)} dirs with no usable loss-trace pair: "
              f"{[os.path.basename(s) for s in skipped]}")
    return fitted


def save_fit(fitted: ZimmermannFit, path: str = FIT_CACHE) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(fitted.to_json(), f, indent=2)


def load_fit(path: str = FIT_CACHE) -> ZimmermannFit:
    if not os.path.exists(path):
        fitted = fit()
        save_fit(fitted, path)
        return fitted
    with open(path) as f:
        return ZimmermannFit.from_json(json.load(f))


class ZimmermannModel:
    """Samples reconfiguration-loss burst durations from the empirical fit."""

    def __init__(self, fitted: ZimmermannFit | None = None, seed: int | None = None):
        self.fit = fitted or load_fit()
        self._rng = np.random.default_rng(seed)
        self._durations = np.array(self.fit.burst_durations_s) if self.fit.burst_durations_s else np.array([0.15])

    def sample_burst_duration(self) -> float:
        """Draw one burst duration (seconds) from the empirical distribution."""
        return float(self._rng.choice(self._durations))

    def summary(self) -> dict:
        d = self._durations
        return {
            "n_samples": int(len(d)),
            "n_train_dirs": len(self.fit.train_dirs),
            "n_holdout_dirs": len(self.fit.holdout_dirs),
            "mean_s": float(np.mean(d)),
            "median_s": float(np.median(d)),
            "p90_s": float(np.percentile(d, 90)),
            "p99_s": float(np.percentile(d, 99)),
            "phase_offset_s": self.fit.phase_offset_s,
        }


if __name__ == "__main__":
    fitted = fit()
    save_fit(fitted)
    model = ZimmermannModel(fitted)
    print(json.dumps(model.summary(), indent=2))
