"""Fits Garcia's delay/jitter model parameters from Zimmermann's real
Starlink RTT measurements (``ping_results_FHP.csv``), replacing the invented
placeholder constants documented in ``garcia.py``'s module docstring.

RTT -> one-way delay: divided by 2 (documented approximation -- ICMP ping
gives no way to separate up/down path delay, and the symmetric-path
assumption is standard absent better data; Garcia's paper itself reports
OWD, not RTT).

Reconfiguration timing: garcia.py's docstring states handovers occur at
":12/:27/:42/:57 of the minute" -- an ABSOLUTE wall-clock claim. Since
``ping_results_FHP.csv`` carries real wall-clock timestamps (unlike the
Zimmermann loss traces, whose timestamps are relative to each measurement's
own start), this can be checked directly: binning OWD by
``(second_of_minute - 12) mod 15`` shows a clear elevation in the ~1s
window straddling phase 0 (mean OWD jumps from a ~27ms baseline to
~30-31ms in the two half-second bins adjacent to the mark, confirmed on a
sample drive). RECONFIG_WINDOW_HALF_WIDTH_S below is set from that
empirical bump width, and gives a second, independent (RTT-based, not
loss-based) confirmation of the Garcia/Zimmermann 15s handover cadence.

Model structure: RTT-only measurements can't separate the paper's proposed
delta_SLsatVar and delta_sched sub-mechanisms (both are baked into the same
measured normal-window OWD residual) -- rather than force-fit two
components onto data that doesn't identify them separately, this fits ONE
combined multi-modal "normal-state variation" distribution (a Gaussian
mixture) from the real residuals, replacing both invented terms. Likewise,
the paper's delta_Base/delta_BaseVar/delta_SLfix split isn't identifiable
from RTT alone; they're folded into a single fitted `delta_floor_ms`.

Per-handover baseline shift: the normal-state GMM above used to be fit on
residuals relative to the single global `delta_floor_ms`, which silently
folded two physically distinct effects into one: (a) per-sample scatter
within one satellite's ~15s dwell (queueing/measurement noise), and (b) the
dwell's own baseline OWD differing from the next dwell's (a real handover
connects to a different satellite with a different path length/elevation --
previously unmodeled; `garcia.py` only added a brief spike *during* the
reconfig window itself and then reverted to an identical baseline every
time). `_fit_slot_decomposition()` below now separates these: the GMM is
fit on each sample's residual from its OWN ~15s dwell's mean (within-slot,
still real, still multi-modal), and `slot_baseline_sigma_ms` separately
captures how much a dwell's mean OWD moves from the drive's own overall
mean (between-slot). `garcia.py`'s `GarciaModel.generate()` draws one
non-negative offset per reconfiguration slot from this second distribution
-- non-negative because a satellite's extra path length can only add delay
relative to the best-case/highest-elevation satellite that sets
`delta_floor_ms`, never subtract below it.
"""
from __future__ import annotations

import json
import os
import random
from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd
from sklearn.mixture import GaussianMixture

from backend.models.zimmermann import CLIPPED_DIR, RECONFIG_PERIOD_S, list_measurement_dirs

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
FIT_CACHE = os.path.join(REPO_ROOT, "traces", "garcia_fit.json")

RECONFIG_MARK_OFFSET_S = 12.0  # ":12 past the minute", then every RECONFIG_PERIOD_S after
RECONFIG_WINDOW_HALF_WIDTH_S = 0.5  # empirically confirmed bump width, see module docstring


def _rtt_path(meas_dir: str) -> str | None:
    p = os.path.join(meas_dir, "ping_results_FHP.csv")
    return p if os.path.exists(p) else None


def load_rtt_samples(meas_dir: str) -> pd.DataFrame:
    """Real per-packet OWD samples with absolute-wall-clock reconfig phase.

    ``slot_index`` buckets each sample into its own ~15s inter-handover dwell
    (boundaries aligned to the real :12/:27/:42/:57 marks via
    RECONFIG_MARK_OFFSET_S, using absolute epoch seconds so the index
    increases monotonically across a whole drive) -- used by `fit()` to
    measure how much the *baseline* OWD shifts from one satellite dwell to
    the next (see GarciaFit.slot_baseline_sigma_ms), distinct from `phase_s`/
    `is_reconfig` which describe where a sample sits *within* one dwell.
    """
    path = _rtt_path(meas_dir)
    if path is None:
        return pd.DataFrame(columns=["owd_ms", "phase_s", "is_reconfig", "slot_index"])
    df = pd.read_csv(path)
    if df.empty:
        return pd.DataFrame(columns=["owd_ms", "phase_s", "is_reconfig", "slot_index"])
    ts = pd.to_datetime(df["timestamp"], utc=True, format="ISO8601")
    sec_of_minute = ts.dt.second + ts.dt.microsecond / 1e6
    phase = (sec_of_minute - RECONFIG_MARK_OFFSET_S) % RECONFIG_PERIOD_S
    dist_to_mark = np.minimum(phase, RECONFIG_PERIOD_S - phase)
    epoch_s = ts.astype("int64").to_numpy() / 1e9
    slot_index = np.floor((epoch_s - RECONFIG_MARK_OFFSET_S) / RECONFIG_PERIOD_S).astype(np.int64)
    return pd.DataFrame({
        "owd_ms": df["time_ms"].to_numpy() / 2.0,
        "phase_s": phase.to_numpy(),
        "is_reconfig": (dist_to_mark <= RECONFIG_WINDOW_HALF_WIDTH_S).to_numpy(),
        "slot_index": slot_index,
    })


@dataclass
class GarciaFit:
    train_dirs: list[str]
    holdout_dirs: list[str]
    delta_floor_ms: float
    normal_modes_ms: list[float]
    normal_weights: list[float]
    normal_sigmas_ms: list[float]
    reconfig_mean_ms: float
    reconfig_sigma_ms: float
    n_normal_samples: int
    n_reconfig_samples: int
    # Std-dev of each ~15s inter-handover dwell's own mean OWD, after
    # per-drive de-meaning (see `_fit_slot_baseline_sigma`) -- models that
    # consecutive handovers connect to satellites with somewhat different
    # baseline path lengths, not just a brief spike during the handover
    # itself. Defaults to 0.0 so old cached garcia_fit.json files (from
    # before this field existed) still load via GarciaFit.from_json without
    # a KeyError -- GarciaModel.generate() then just adds a zero offset,
    # i.e. the pre-existing behavior, until re-fit.
    slot_baseline_sigma_ms: float = 0.0

    def to_json(self) -> dict:
        return asdict(self)

    @staticmethod
    def from_json(d: dict) -> "GarciaFit":
        return GarciaFit(**d)


def _fit_normal_gmm(residuals_ms: np.ndarray, n_components: int, seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    gmm = GaussianMixture(n_components=n_components, random_state=seed, n_init=3)
    gmm.fit(residuals_ms.reshape(-1, 1))
    means = gmm.means_.flatten()
    sigmas = np.sqrt(gmm.covariances_.flatten())
    weights = gmm.weights_.flatten()
    order = np.argsort(means)
    return means[order], sigmas[order], weights[order]


GMM_FIT_SAMPLE_CAP = 300_000  # subsample for GMM fitting only -- ~15M raw rows makes
# sklearn's EM (x n_init) impractically slow, and 300k samples is already far more
# than needed to fit a 3-component 1D mixture; n_normal_samples/n_reconfig_samples
# still report the TRUE full-data counts (cheap vectorized mean/std, no subsampling
# needed there).

MIN_SLOT_SAMPLES = 5  # drop dwells with too few pings -- their mean OWD is noisy
# enough to inflate slot_baseline_sigma_ms with measurement noise rather than
# real satellite-to-satellite baseline variation.


def _fit_slot_decomposition(normal: pd.DataFrame) -> tuple[float, np.ndarray]:
    """Hierarchical split of normal-state OWD into between-slot and within-slot variation.

    `normal` must carry `drive`/`slot_index`/`owd_ms` columns. Returns
    `(slot_baseline_sigma_ms, within_slot_residuals_ms)`:

      * `slot_baseline_sigma_ms` -- std-dev of each ~15s dwell's own mean OWD,
        after per-drive de-meaning (isolates *slot-to-slot* variation --
        different satellites within one drive -- from *drive-to-drive*
        variation -- different dishes/sessions legitimately having different
        overall floors, already captured by delta_floor_ms; mixing the two
        would overstate how much a single drive's baseline actually moves
        between handovers).
      * `within_slot_residuals_ms` -- each sample's OWD minus its OWN dwell's
        mean, i.e. the per-sample scatter *within* one satellite's dwell
        (queueing/measurement noise), with the between-slot component
        subtracted out. This -- not the old floor-relative residual -- is
        what `normal_modes_ms`/`normal_sigmas_ms` are now fit on: fitting the
        GMM on floor-relative residuals while *also* adding a separate
        per-slot offset in `garcia.py`'s `generate()` would double-count the
        between-slot variance the GMM's spread already partly reflects (this
        was checked against real data before deciding to decompose rather
        than naively add: the real fitted `slot_baseline_sigma_ms` is ~5.5ms,
        the same order of magnitude as the existing per-sample sigmas
        [~1.9/3.8/8.2ms] -- not a rounding-error-sized effect to ignore).
        Unlike the old floor-relative residual, this one is legitimately
        two-sided (a sample can scatter above OR below its own dwell's mean)
        and is intentionally NOT truncated at 0 here.

    Both use only "well-sampled" dwells (>=MIN_SLOT_SAMPLES pings) -- a dwell
    mean estimated from very few samples is noisy enough that subtracting it
    from those same samples would mechanically shrink their apparent
    within-slot scatter (a "double-dipping" bias), and inflate/deflate the
    slot-mean std-dev with sampling noise rather than a real signal.
    """
    counts = normal.groupby(["drive", "slot_index"])["owd_ms"].transform("size")
    well_sampled = normal[counts >= MIN_SLOT_SAMPLES].copy()
    if well_sampled.empty:
        return 0.0, np.empty(0)
    well_sampled["slot_mean"] = well_sampled.groupby(["drive", "slot_index"])["owd_ms"].transform("mean")
    within_slot_residuals_ms = (well_sampled["owd_ms"] - well_sampled["slot_mean"]).to_numpy()

    slot_means = well_sampled.groupby(["drive", "slot_index"])["owd_ms"].mean().reset_index(name="slot_mean_owd")
    if len(slot_means) < 2:
        return 0.0, within_slot_residuals_ms
    drive_mean = slot_means.groupby("drive")["slot_mean_owd"].transform("mean")
    deviation = slot_means["slot_mean_owd"] - drive_mean
    return float(deviation.std(ddof=0)), within_slot_residuals_ms


def fit(holdout_frac: float = 0.2, seed: int = 1337, clipped_dir: str | None = None,
        n_normal_modes: int = 3) -> GarciaFit:
    """Fits delay/jitter params from real RTT measurements across all usable drives.

    Train/holdout split uses the same seed/holdout_frac as zimmermann.fit(),
    but recomputed against this fit's own usable-drive list (RTT-file
    availability, not loss-trace-pair availability) -- a handful of drives
    have one file but not the other, so the exact split can differ slightly
    from zimmermann.fit()'s.

    `clipped_dir` defaults to the module-level CLIPPED_DIR looked up at CALL
    time (not baked into the signature at def time) so tests can point this
    at a small synthetic fixture via monkeypatching the module attribute.
    """
    clipped_dir = clipped_dir if clipped_dir is not None else CLIPPED_DIR
    dirs = list_measurement_dirs(clipped_dir)
    usable = [d for d in dirs if _rtt_path(d) is not None]

    rng = random.Random(seed)
    shuffled = usable[:]
    rng.shuffle(shuffled)
    n_holdout = max(1, round(len(shuffled) * holdout_frac))
    holdout_dirs_full = shuffled[:n_holdout]
    train_dirs_full = shuffled[n_holdout:]

    frames = []
    for d in train_dirs_full:
        f = load_rtt_samples(d)
        if f.empty:
            continue
        f = f.assign(drive=os.path.basename(d))
        frames.append(f)
    combined = pd.concat(frames, ignore_index=True)

    normal = combined[~combined["is_reconfig"]]
    reconfig = combined[combined["is_reconfig"]]

    # "Floor" = Garcia's paper's own approximation for delta_Base+delta_SLfix
    # combined: the empirical minimum OWD. A low percentile (not the bare
    # min) avoids one freak-low outlier sample setting the floor for
    # everything else.
    delta_floor_ms = float(np.percentile(normal["owd_ms"], 1))

    # Hierarchical split (see _fit_slot_decomposition's docstring for why):
    # normal_modes_ms/normal_sigmas_ms are fit on WITHIN-slot residuals (each
    # sample vs. its own ~15s dwell's mean, two-sided, not truncated),
    # slot_baseline_sigma_ms separately captures the BETWEEN-slot component
    # (how much a dwell's own mean OWD differs from the drive's overall
    # mean) -- fitting the GMM on floor-relative residuals while adding a
    # separate per-slot term on top in garcia.py would double-count the
    # between-slot variance the old floor-relative GMM's spread partly
    # reflected.
    slot_baseline_sigma_ms, normal_residuals = _fit_slot_decomposition(normal)
    n_normal_samples = int(len(normal_residuals))
    fit_rng = np.random.default_rng(seed)
    gmm_input = (
        fit_rng.choice(normal_residuals, size=GMM_FIT_SAMPLE_CAP, replace=False)
        if n_normal_samples > GMM_FIT_SAMPLE_CAP else normal_residuals
    )
    means, sigmas, weights = _fit_normal_gmm(gmm_input, n_components=n_normal_modes, seed=seed)

    reconfig_residuals = (reconfig["owd_ms"] - delta_floor_ms).to_numpy()
    reconfig_residuals = reconfig_residuals[reconfig_residuals >= 0]

    return GarciaFit(
        train_dirs=sorted(os.path.basename(d) for d in train_dirs_full),
        holdout_dirs=sorted(os.path.basename(d) for d in holdout_dirs_full),
        delta_floor_ms=delta_floor_ms,
        normal_modes_ms=means.tolist(),
        normal_weights=weights.tolist(),
        normal_sigmas_ms=sigmas.tolist(),
        reconfig_mean_ms=float(np.mean(reconfig_residuals)) if len(reconfig_residuals) else 0.0,
        reconfig_sigma_ms=float(np.std(reconfig_residuals)) if len(reconfig_residuals) else 1.0,
        n_normal_samples=n_normal_samples,
        n_reconfig_samples=int(len(reconfig_residuals)),
        slot_baseline_sigma_ms=slot_baseline_sigma_ms,
    )


def save_fit(fitted: GarciaFit, path: str = FIT_CACHE) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(fitted.to_json(), f, indent=2)


def load_fit(path: str = FIT_CACHE) -> GarciaFit:
    if not os.path.exists(path):
        fitted = fit()
        save_fit(fitted, path)
        return fitted
    with open(path) as f:
        return GarciaFit.from_json(json.load(f))


if __name__ == "__main__":
    fitted = fit()
    save_fit(fitted)
    print(json.dumps(fitted.to_json(), indent=2))
