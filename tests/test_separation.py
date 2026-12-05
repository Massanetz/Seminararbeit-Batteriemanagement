import math

import pandas as pd
import pytest

from charging_analysis.model import (
    CHARGE_STATE,
    CURRENT,
    STATE_OF_CHARGE,
    ChargeState,
    RecordingKind,
    RecordingSummary,
)
from charging_analysis.separation import (
    TimelineGapKind,
    check_session_content,
    check_timeline,
    largest_drop,
)
from tests.synthetic import constant_current_session, with_signal


def test_charging_session_is_charging_only() -> None:
    check = check_session_content(constant_current_session())
    assert check.is_charging_only
    assert check.reached_end_of_charge


def test_discharging_state_marks_driving_content() -> None:
    session = constant_current_session()
    states = session.signals[CHARGE_STATE].to_numpy().copy()
    states[100] = int(ChargeState.DISCHARGING)
    check = check_session_content(with_signal(session, CHARGE_STATE, states))
    assert not check.is_charging_only


def test_driving_current_marks_driving_content() -> None:
    session = constant_current_session()
    current = session.signals[CURRENT].to_numpy().copy()
    current[100:200] = -80.0
    check = check_session_content(with_signal(session, CURRENT, current))
    assert not check.is_charging_only
    assert check.discharged_ampere_hours > 4.0


def test_state_of_charge_drop_marks_driving_content() -> None:
    session = constant_current_session()
    state_of_charge = session.signals[STATE_OF_CHARGE].to_numpy().copy()
    state_of_charge[1000:] -= 3.0
    check = check_session_content(with_signal(session, STATE_OF_CHARGE, state_of_charge))
    assert not check.is_charging_only


@pytest.mark.parametrize(
    ("values", "expected"),
    [
        pytest.param([1.0, 2.0, 3.0], 0.0, id="rising"),
        pytest.param([5.0, 3.0, 4.0, 1.0], 4.0, id="falling with recovery"),
    ],
)
def test_largest_drop(values: list[float], expected: float) -> None:
    assert largest_drop(pd.Series(values)) == expected


def recording(
    *,
    kind: RecordingKind,
    recording_id: str,
    start: str,
    end: str,
    start_percent: float,
    end_percent: float,
    counter_kilowatt_hours: float = math.nan,
) -> RecordingSummary:
    return RecordingSummary(
        kind=kind,
        recording_id=recording_id,
        start_time=pd.Timestamp(start),
        end_time=pd.Timestamp(end),
        start_state_of_charge_percent=start_percent,
        end_state_of_charge_percent=end_percent,
        start_charge_total_kilowatt_hours=counter_kilowatt_hours,
        end_charge_total_kilowatt_hours=counter_kilowatt_hours,
    )


def test_timeline_finds_boundaries_and_gaps() -> None:
    driving, charging = RecordingKind.DRIVING, RecordingKind.CHARGING
    recordings = [
        recording(
            kind=driving,
            recording_id="1",
            start="2026-06-01 08:00",
            end="2026-06-01 09:00",
            start_percent=90,
            end_percent=40,
        ),
        recording(
            kind=charging,
            recording_id="000",
            start="2026-06-01 09:00",
            end="2026-06-01 12:00",
            start_percent=40,
            end_percent=100,
        ),
        recording(
            kind=driving,
            recording_id="2",
            start="2026-06-01 18:00",
            end="2026-06-01 19:00",
            start_percent=99,
            end_percent=60,
        ),
        recording(
            kind=driving,
            recording_id="3",
            start="2026-06-02 08:00",
            end="2026-06-02 09:00",
            start_percent=98,
            end_percent=70,
        ),
        recording(
            kind=charging,
            recording_id="001",
            start="2026-06-02 09:00",
            end="2026-06-02 10:00",
            start_percent=70,
            end_percent=85,
        ),
        recording(
            kind=driving,
            recording_id="4",
            start="2026-06-02 18:00",
            end="2026-06-02 19:00",
            start_percent=99,
            end_percent=90,
        ),
    ]
    timeline = check_timeline(recordings)
    assert timeline.charging_recordings == 2
    assert timeline.charging_recordings_starting_at_driving_end == 2
    assert timeline.overlaps == 0
    assert [gap.kind for gap in timeline.gaps] == [
        TimelineGapKind.UNRECORDED_CHARGING,
        TimelineGapKind.TRUNCATED_CHARGING_RECORDING,
    ]


def test_timeline_counts_overlap() -> None:
    driving = RecordingKind.DRIVING
    recordings = [
        recording(
            kind=driving,
            recording_id="1",
            start="2026-06-01 08:00",
            end="2026-06-01 09:00",
            start_percent=90,
            end_percent=80,
        ),
        recording(
            kind=driving,
            recording_id="2",
            start="2026-06-01 08:30",
            end="2026-06-01 09:30",
            start_percent=80,
            end_percent=70,
        ),
    ]
    assert check_timeline(recordings).overlaps == 1


def test_small_state_of_charge_rise_is_not_a_gap() -> None:
    driving = RecordingKind.DRIVING
    recordings = [
        recording(
            kind=driving,
            recording_id="1",
            start="2026-06-01 08:00",
            end="2026-06-01 09:00",
            start_percent=52,
            end_percent=50,
        ),
        recording(
            kind=driving,
            recording_id="2",
            start="2026-06-01 12:00",
            end="2026-06-01 13:00",
            start_percent=51.5,
            end_percent=45,
        ),
    ]
    assert check_timeline(recordings).gaps == ()


@pytest.mark.parametrize(
    ("counter_after", "expected"),
    [
        pytest.param(16000.0, TimelineGapKind.STATE_OF_CHARGE_CORRECTION, id="counter unchanged"),
        pytest.param(16012.0, TimelineGapKind.UNRECORDED_CHARGING, id="counter rose"),
    ],
)
def test_state_of_charge_rise_needs_counter_rise_to_be_a_charge(
    counter_after: float, expected: TimelineGapKind
) -> None:
    driving = RecordingKind.DRIVING
    recordings = [
        recording(
            kind=driving,
            recording_id="1",
            start="2026-06-01 08:00",
            end="2026-06-01 09:00",
            start_percent=90,
            end_percent=50,
            counter_kilowatt_hours=16000.0,
        ),
        recording(
            kind=driving,
            recording_id="2",
            start="2026-06-01 12:00",
            end="2026-06-01 13:00",
            start_percent=53,
            end_percent=45,
            counter_kilowatt_hours=counter_after,
        ),
    ]
    assert [gap.kind for gap in check_timeline(recordings).gaps] == [expected]
