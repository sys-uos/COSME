"""Garcia et al. constellation-induced delay/jitter model.

The sample at ``models/Garcia/delay.py`` uses invented placeholder constants
(dBase=10.0, dSLfix=12.0, a single Gaussian per component, mu_reconfQ=5+-1ms,
and a fixed 2.5s reconfiguration window). We verified against the actual
paper -- Garcia, Sundberg, Brunstrom, "A Detailed Characterization of
Starlink One-way Delay," LEO-NET '25 (DOI 10.1145/3748749.3749090) -- that:

  * The model measures one-way delay (OWD), and is:
        delta_OWD = delta_Base + delta_BaseVar + delta_SLfix
                    + (1 - rho) * (delta_SLsatVar + delta_sched)
                    + rho * delta_reconfQ
    where rho in {0,1} flags a reconfiguration slot.
  * Reconfigurations occur every 15s, at :12/:27/:42/:57 of the minute.
  * delta_sched is tied to Starlink's 133ms link-layer frame and is
    multi-modal (peaks at integer multiples of 133ms), not Gaussian. NOTE: the
    same authors' follow-up paper ("Characterizing the Configuration of
    Starlink Queuing," IMC '26, arXiv:2605.27717, see docs/COMPOSITION.md
    section 6) states a "1.33 ms link layer frame" cadence instead, citing
    different references than this delay paper -- flagged as an unresolved
    discrepancy (not corrected here without re-checking the original LEO-NET
    '25 text) rather than silently overwritten; doesn't affect model behavior
    either way since delta_sched isn't separately fitted/modeled (see below).
  * delta_SLsatVar is also explicitly multi-modal/non-Gaussian in the paper
    (cause "currently undetermined").
  * The actual reconfiguration *disruption* is ~100-400ms, not the paper's
    +-1.5s window (that window is only the measurement-extraction margin
    the authors used around each known reconfiguration time).
  * The paper explicitly defers a fully parametrized closed-form model to
    future work -- it reports the additive structure and empirical shapes,
    not fitted numeric parameters we can lift directly.

**Update**: parameters are now fitted from real data instead of invented
(see ``garcia_fit.py``, which fits from Zimmermann's ``ping_results_FHP.csv``
RTT measurements -- RTT/2 as an OWD approximation, and reconfig windows
identified from the CSVs' real wall-clock timestamps against the
":12/:27/:42/:57" handover marks above, independently confirming the 15s
cadence via a totally different signal -- RTT elevation -- than the
Zimmermann loss-burst fit). One further simplification follows directly
from what RTT-only data can and can't identify:

  * RTT gives no way to separate delta_SLsatVar from delta_sched (both are
    baked into the same measured normal-window residual), nor delta_Base
    from delta_BaseVar from delta_SLfix (same issue, one combined "floor").
    Rather than force-fit invented multi-modal shapes onto data that
    doesn't support the split, this fits ONE combined multi-modal
    "normal-state variation" distribution (a Gaussian mixture, replacing
    the two separate invented `slsatvar`/`sched` terms) and one combined
    `delta_floor_ms` (replacing `delta_base_ms`+`delta_base_var_sigma_ms`+
    `delta_slfix_ms`). The additive rho-gated structure itself (normal vs.
    reconfig branch) is unchanged and still the paper's.
  * `GarciaParams.default()` uses the real fit when `traces/garcia_fit.json`
    exists (auto-generated on first use, like zimmermann.py's fit cache),
    falling back to the invented constants documented below only if the raw
    measurement CSVs aren't available (e.g. a stripped-down checkout).
  * Draws the reconfiguration disruption's *duration* from the same
    ReconfigSchedule/Zimmermann empirical distribution used for the
    Zimmermann loss-burst model (see reconfig_schedule.py), instead of an
    invented fixed window -- so the two effects (delay bump, loss burst)
    share the same real, empirically observed timing rather than being
    independently sampled.
  * **Per-handover baseline shift**: each ~15s dwell between handovers now
    gets its own non-negative baseline offset on top of `delta_floor_ms`
    (`slot_baseline_sigma_ms`, fit in garcia_fit.py's
    `_fit_slot_decomposition`), modeling that a handover connects to a
    *different satellite* with a different path length/elevation, not just
    a brief spike during the handover itself. See that function's docstring
    for why the normal-state GMM had to be re-fit on within-slot (not
    floor-relative) residuals to avoid double-counting this variance.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from backend.models.reconfig_schedule import ReconfigSchedule


@dataclass
class GarciaParams:
    # Combined delta_Base + delta_BaseVar + delta_SLfix -- RTT-only data
    # can't separate these three (see module docstring), so a real fit
    # folds them into one floor value (the empirical ~1st-percentile OWD).
    delta_floor_ms: float = 23.0
    # Combined delta_SLsatVar + delta_sched normal-state variation, as a
    # Gaussian mixture (per-mode sigma, unlike a plain shared-sigma mixture,
    # since a real GMM fit naturally gives each mode its own spread).
    normal_modes_ms: tuple = (0.3, 1.1, 2.4)
    normal_weights: tuple = (0.5, 0.35, 0.15)
    normal_sigmas_ms: tuple = (0.25, 0.25, 0.25)
    # Std-dev of a half-normal drawn once per ~15s reconfiguration slot,
    # added (non-negative) on top of delta_floor_ms -- models a handover
    # connecting to a satellite with a different baseline path length. No
    # real-world grounding for this placeholder (unlike the other invented
    # defaults' rough analogy to the paper's terms) since this mechanism has
    # no equivalent in the original paper at all; only exercised when no
    # garcia_fit.json fit is available.
    slot_baseline_sigma_ms: float = 1.0
    # delta_reconfQ replaces (not adds to) the normal-state term per the
    # paper's formula.
    reconfig_mean_ms: float = 8.0
    reconfig_sigma_ms: float = 9.0
    source: str = "invented defaults (see module docstring) -- no garcia_fit.json available"

    @classmethod
    def default(cls) -> "GarciaParams":
        """Real fit when available (auto-generated/cached), else the invented defaults above."""
        try:
            from backend.models.garcia_fit import load_fit
            fitted = load_fit()
        except (FileNotFoundError, ValueError):
            return cls()
        return cls(
            delta_floor_ms=fitted.delta_floor_ms,
            normal_modes_ms=tuple(fitted.normal_modes_ms),
            normal_weights=tuple(fitted.normal_weights),
            normal_sigmas_ms=tuple(fitted.normal_sigmas_ms),
            slot_baseline_sigma_ms=fitted.slot_baseline_sigma_ms,
            reconfig_mean_ms=fitted.reconfig_mean_ms,
            reconfig_sigma_ms=fitted.reconfig_sigma_ms,
            source=f"fitted from {fitted.n_normal_samples + fitted.n_reconfig_samples} real Zimmermann "
                   f"RTT samples across {len(fitted.train_dirs)} drives (see garcia_fit.py)",
        )


@dataclass
class GarciaTrace:
    time_s: np.ndarray
    delay_ms: np.ndarray
    jitter_raw_ms: np.ndarray
    jitter_smooth_ms: np.ndarray
    reconfig_flag: np.ndarray


def _gaussian_mixture(rng: np.random.Generator, n: int, modes_ms, weights, sigmas_ms) -> np.ndarray:
    """Per-mode sigma (not one shared sigma) -- matches what a real GMM fit gives."""
    modes = np.asarray(modes_ms)
    sigmas = np.asarray(sigmas_ms)
    weights = np.asarray(weights)
    weights = weights / weights.sum()
    choice = rng.choice(len(modes), size=n, p=weights)
    return rng.normal(modes[choice], sigmas[choice])


def _slot_offsets(rng: np.random.Generator, times: np.ndarray, schedule: ReconfigSchedule, sigma_ms: float) -> np.ndarray:
    """One non-negative (half-normal) baseline offset per ~15s dwell, broadcast per-sample.

    Slot boundaries are each reconfiguration event's start time (schedule.events)
    -- "after this handover begins, we may be on a different satellite until the
    next one begins." Half-normal (not two-sided): a satellite's extra path
    length can only add delay relative to the best-case/highest-elevation
    satellite that sets delta_floor_ms, never subtract below it (see
    garcia_fit.py's _fit_slot_decomposition docstring for the real-data check
    behind this decomposition).
    """
    boundaries = np.concatenate(([0.0], [ev.start_s for ev in schedule.events]))
    if sigma_ms <= 0:
        slot_values = np.zeros(len(boundaries))
    else:
        slot_values = np.abs(rng.normal(0.0, sigma_ms, len(boundaries)))
    slot_idx = np.clip(np.searchsorted(boundaries, times, side="right") - 1, 0, len(boundaries) - 1)
    return slot_values[slot_idx]


class GarciaModel:
    def __init__(self, params: GarciaParams | None = None, seed: int | None = None):
        self.params = params or GarciaParams.default()
        self._rng = np.random.default_rng(seed)

    def generate(self, duration_s: float, dt_s: float = 0.0005, schedule: ReconfigSchedule | None = None) -> GarciaTrace:
        p = self.params
        n = int(duration_s / dt_s)
        times = np.arange(n) * dt_s

        schedule = schedule or ReconfigSchedule(duration_s=duration_s, seed=self._rng.integers(0, 2**31))
        rho = schedule.as_boolean_series(times)

        # normal_modes_ms/normal_sigmas_ms are fit on each sample's residual from its OWN
        # ~15s dwell's mean (within-slot, two-sided -- see garcia_fit.py's
        # _fit_slot_decomposition), NOT from delta_floor_ms directly, so this draw is
        # intentionally not truncated at 0: a sample legitimately scatters above or below
        # its own slot's baseline. slot_offsets carries the (non-negative) between-slot
        # component instead (see _slot_offsets docstring). delta_reconfq keeps the old
        # floor-relative, non-negative-truncated treatment -- garcia_fit.py fits it on
        # residuals truncated at 0 (delta_reconfQ replaces, not adds to, the normal-state
        # term, so it isn't slot-relative).
        normal_variation = _gaussian_mixture(self._rng, n, p.normal_modes_ms, p.normal_weights, p.normal_sigmas_ms)
        slot_offset = _slot_offsets(self._rng, times, schedule, p.slot_baseline_sigma_ms)
        delta_reconfq = np.clip(self._rng.normal(p.reconfig_mean_ms, p.reconfig_sigma_ms, n), 0.0, None)

        normal_component = (1 - rho) * (slot_offset + normal_variation)
        reconfig_component = rho * delta_reconfq

        delay = p.delta_floor_ms + normal_component + reconfig_component
        # Hard physical floor at the total-delay level (not per-component, since
        # normal_variation can now be negative by construction) -- confirmed against real
        # data: no Zimmermann drive ever measured below 11.7ms RTT (5.85ms OWD), so
        # synthetic delay must never dip below delta_floor_ms either (RTT = 2x OWD in this
        # setup, so a delta_floor_ms of 7.8ms keeps synthetic RTT >= 15.6ms).
        delay = np.clip(delay, p.delta_floor_ms, None)

        jitter_raw = np.empty_like(delay)
        jitter_raw[0] = 0.0
        jitter_raw[1:] = np.abs(np.diff(delay))

        jitter_smooth = _smooth(jitter_raw, dt_s)

        return GarciaTrace(
            time_s=times,
            delay_ms=delay,
            jitter_raw_ms=jitter_raw,
            jitter_smooth_ms=jitter_smooth,
            reconfig_flag=rho,
        )


def _smooth(jitter_raw: np.ndarray, dt_s: float) -> np.ndarray:
    from scipy.signal import savgol_filter

    window_s = 0.5
    window = int(window_s / dt_s)
    if window % 2 == 0:
        window += 1
    window = max(window, 5)
    if window >= len(jitter_raw):
        return jitter_raw.copy()
    smoothed = savgol_filter(jitter_raw, window_length=window, polyorder=2, mode="interp")
    # Savitzky-Golay's local polynomial fit can ring slightly negative right next to a
    # sharp step in the underlying signal (confirmed: the per-slot baseline offset now
    # introduces genuine near-step discontinuities in delay_ms at each ~15s boundary,
    # unlike the smoother pre-existing continuous variation) -- jitter is a magnitude and
    # must never be negative, so clip the tiny overshoot rather than let it leak through.
    return np.clip(smoothed, 0.0, None)


if __name__ == "__main__":
    model = GarciaModel(seed=7)
    trace = model.generate(duration_s=60)
    print(f"n_samples={len(trace.time_s)} mean_delay={trace.delay_ms.mean():.2f}ms "
          f"reconfig_frac={trace.reconfig_flag.mean():.3%}")
