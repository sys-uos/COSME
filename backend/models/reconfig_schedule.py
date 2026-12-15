"""Shared reconfiguration-event schedule.

This module is where cross-impairment dependence is modeled. Garcia's delay/jitter bump and
Zimmermann's loss burst are two observable effects of the *same* underlying
physical event -- a Starlink satellite handover, occurring on a ~15s cadence
(Garcia et al.). Rather than have ``garcia.py`` and ``zimmermann.py``
independently decide "is this a reconfiguration slot?" (which would silently
assume an independence that is not supported by the data), both models
are handed a single :class:`ReconfigSchedule` generated once per emulation
run, so a reconfiguration at t=45.0s always produces *both* a Garcia delay
bump and a Zimmermann loss burst at the same instant, with a burst duration
drawn from the same real empirical distribution feeding both effects'
duration.

Limitation (documented, not hidden): Starlink's 15s slot boundaries are only
knowable relative to an absolute UTC reference in principle; our source
measurements are relative-timestamped per-drive with no recovered absolute
phase, so the schedule's phase offset is either arbitrary (default) or
user-supplied -- it is not locked to real wall-clock handover times. See
``docs/COMPOSITION.md``.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from backend.models.zimmermann import RECONFIG_PERIOD_S, ZimmermannModel


@dataclass
class ReconfigEvent:
    start_s: float
    duration_s: float

    @property
    def end_s(self) -> float:
        return self.start_s + self.duration_s


class ReconfigSchedule:
    """Generates and answers queries about reconfiguration windows over [0, duration_s)."""

    def __init__(
        self,
        duration_s: float,
        zimmermann_model: ZimmermannModel | None = None,
        period_s: float = RECONFIG_PERIOD_S,
        phase_offset_s: float | None = None,
        seed: int | None = None,
    ):
        self.duration_s = duration_s
        self.period_s = period_s
        self._zimmermann = zimmermann_model or ZimmermannModel(seed=seed)
        rng = np.random.default_rng(seed)
        self.phase_offset_s = (
            phase_offset_s if phase_offset_s is not None else float(rng.uniform(0, period_s))
        )
        self.events: list[ReconfigEvent] = self._generate()

    def _generate(self) -> list[ReconfigEvent]:
        events = []
        t = self.phase_offset_s
        while t < self.duration_s:
            burst = self._zimmermann.sample_burst_duration()
            events.append(ReconfigEvent(start_s=t, duration_s=burst))
            t += self.period_s
        return events

    def is_reconfiguring(self, t: float) -> bool:
        """Boolean rho(t) as used in the Garcia delay formula."""
        # events are sorted/evenly spaced; linear scan is fine at demo scale
        for ev in self.events:
            if ev.start_s <= t < ev.end_s:
                return True
            if ev.start_s > t:
                break
        return False

    def as_boolean_series(self, timestamps: np.ndarray) -> np.ndarray:
        out = np.zeros(len(timestamps), dtype=bool)
        for ev in self.events:
            out |= (timestamps >= ev.start_s) & (timestamps < ev.end_s)
        return out

    def as_loss_trace(self) -> list[tuple[float, float]]:
        """(timestamp, lossTime) pairs, same format as ObLoS/Zimmermann traces."""
        return [(ev.start_s, ev.duration_s) for ev in self.events]
