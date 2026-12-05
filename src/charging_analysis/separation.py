"""Checks that the charging recordings contain charging only and are cleanly cut from driving."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from itertools import pairwise

import pandas as pd

from charging_analysis.metrics import cumulative_charge_ampere_hours, reached_end_of_charge
from charging_analysis.model import (
    CHARGE_STATE,
    CURRENT,
    STATE_OF_CHARGE,
    ChargeState,
    ChargingSession,
    RecordingKind,
    RecordingSummary,
)

# Auxiliary loads (cabin climate, 12 V converter) draw a few amperes from the
# pack while the vehicle is plugged in; driving draws far more.
MAXIMUM_AUXILIARY_DISCHARGE_AMPERES = 15.0
MAXIMUM_STATE_OF_CHARGE_DROP_PERCENT = 0.5
# Below this rise a SoC jump between recordings can be BMS recalibration after rest.
MINIMUM_UNRECORDED_CHARGE_RISE_PERCENT = 2.0
# The BMS charge energy counter (signal 4805) rises with every charge, AC or DC;
# a SoC rise without a counter rise is a SoC correction of the BMS, not a charge.
MINIMUM_CHARGE_COUNTER_RISE_KILOWATT_HOURS = 0.5
BOUNDARY_TOLERANCE = pd.Timedelta(seconds=2)


@dataclass(frozen=True)
class SessionContentCheck:
    """Result of checking one charging recording for driving content."""

    session_id: str
    observed_charge_states: tuple[int, ...]
    contains_discharging_state: bool
    minimum_current_amperes: float
    discharged_ampere_hours: float
    largest_state_of_charge_drop_percent: float
    reached_end_of_charge: bool

    @property
    def is_charging_only(self) -> bool:
        return (
            not self.contains_discharging_state
            and self.minimum_current_amperes > -MAXIMUM_AUXILIARY_DISCHARGE_AMPERES
            and self.largest_state_of_charge_drop_percent < MAXIMUM_STATE_OF_CHARGE_DROP_PERCENT
        )


class TimelineGapKind(Enum):
    """Why the SoC rose between two recordings without a charging recording covering it."""

    UNRECORDED_CHARGING = "unrecorded_charging"
    TRUNCATED_CHARGING_RECORDING = "truncated_charging_recording"
    STATE_OF_CHARGE_CORRECTION = "state_of_charge_correction"


@dataclass(frozen=True)
class TimelineGap:
    """A SoC rise between the end of one recording and the start of the next.

    The counter rise is NaN when the earlier recording is a charging recording,
    which carries no BMS counters.
    """

    kind: TimelineGapKind
    previous_recording_id: str
    next_recording_id: str
    gap_start: pd.Timestamp
    gap_end: pd.Timestamp
    state_of_charge_before_percent: float
    state_of_charge_after_percent: float
    counter_rise_kilowatt_hours: float


@dataclass(frozen=True)
class TimelineCheck:
    """Consistency of charging recordings with the driving recordings around them."""

    charging_recordings: int
    charging_recordings_starting_at_driving_end: int
    overlaps: int
    gaps: tuple[TimelineGap, ...]


def check_session_content(session: ChargingSession) -> SessionContentCheck:
    signals = session.signals
    charge_states = signals[CHARGE_STATE].dropna().astype(int)
    current = signals[CURRENT].dropna()
    discharging_current = current.clip(upper=0)
    discharged = abs(
        float(cumulative_charge_ampere_hours(discharging_current.to_frame(CURRENT)).iloc[-1])
    )
    return SessionContentCheck(
        session_id=session.session_id,
        observed_charge_states=tuple(sorted(charge_states.unique().tolist())),
        contains_discharging_state=bool((charge_states == ChargeState.DISCHARGING).any()),
        minimum_current_amperes=float(current.min()),
        discharged_ampere_hours=discharged,
        largest_state_of_charge_drop_percent=largest_drop(signals[STATE_OF_CHARGE].dropna()),
        reached_end_of_charge=reached_end_of_charge(signals),
    )


def largest_drop(values: pd.Series) -> float:
    """Largest decrease from a running maximum; 0 for a non-decreasing series."""
    return float((values.cummax() - values).max())


def check_timeline(recordings: list[RecordingSummary]) -> TimelineCheck:
    """Compare charging recordings with the driving recordings before and after them."""
    ordered = sorted(recordings, key=lambda recording: recording.start_time)
    consecutive_pairs = list(pairwise(ordered))
    return TimelineCheck(
        charging_recordings=sum(1 for item in ordered if item.kind is RecordingKind.CHARGING),
        charging_recordings_starting_at_driving_end=sum(
            1
            for previous, following in consecutive_pairs
            if starts_at_driving_end(previous, following)
        ),
        overlaps=sum(
            1 for previous, following in consecutive_pairs if overlap(previous, following)
        ),
        gaps=tuple(
            gap
            for previous, following in consecutive_pairs
            if (gap := unexplained_state_of_charge_rise(previous, following)) is not None
        ),
    )


def starts_at_driving_end(previous: RecordingSummary, following: RecordingSummary) -> bool:
    return (
        previous.kind is RecordingKind.DRIVING
        and following.kind is RecordingKind.CHARGING
        and abs(following.start_time - previous.end_time) <= BOUNDARY_TOLERANCE
    )


def overlap(previous: RecordingSummary, following: RecordingSummary) -> bool:
    return following.start_time < previous.end_time - BOUNDARY_TOLERANCE


def unexplained_state_of_charge_rise(
    previous: RecordingSummary, following: RecordingSummary
) -> TimelineGap | None:
    """The SoC rise before a driving recording that no charging recording explains, if any."""
    rise = following.start_state_of_charge_percent - previous.end_state_of_charge_percent
    if following.kind is not RecordingKind.DRIVING or rise < MINIMUM_UNRECORDED_CHARGE_RISE_PERCENT:
        return None
    counter_rise = (
        following.start_charge_total_kilowatt_hours - previous.end_charge_total_kilowatt_hours
    )
    return TimelineGap(
        kind=classify_gap(previous, counter_rise),
        previous_recording_id=previous.recording_id,
        next_recording_id=following.recording_id,
        gap_start=previous.end_time,
        gap_end=following.start_time,
        state_of_charge_before_percent=previous.end_state_of_charge_percent,
        state_of_charge_after_percent=following.start_state_of_charge_percent,
        counter_rise_kilowatt_hours=counter_rise,
    )


def classify_gap(previous: RecordingSummary, counter_rise_kilowatt_hours: float) -> TimelineGapKind:
    """Kind of a SoC rise before a drive; an unknown (NaN) counter rise counts as charging."""
    if previous.kind is RecordingKind.CHARGING:
        return TimelineGapKind.TRUNCATED_CHARGING_RECORDING
    if counter_rise_kilowatt_hours < MINIMUM_CHARGE_COUNTER_RISE_KILOWATT_HOURS:
        return TimelineGapKind.STATE_OF_CHARGE_CORRECTION
    return TimelineGapKind.UNRECORDED_CHARGING
