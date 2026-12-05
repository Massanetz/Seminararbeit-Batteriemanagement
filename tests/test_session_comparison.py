import math

import numpy as np
import pandas as pd
import pytest

from charging_analysis.metrics import compute_session_metrics
from charging_analysis.model import BatterySpecification, RecordingKind, RecordingSummary
from charging_analysis.session_comparison import (
    KELVIN_AT_ZERO_CELSIUS,
    ChargingPowerClass,
    LinearTrend,
    build_reference_charge_curve,
    capacity_from_reference_curve_ampere_hours,
    classify_charging_power,
    compare_sessions,
    fit_arrhenius,
    fit_linear_trend,
    resistance_at_reference_temperature,
    session_context,
    span_to_detect_slope,
)
from tests.synthetic import START, constant_current_session

BATTERY = BatterySpecification()


def test_linear_trend_recovers_exact_line() -> None:
    kilometers = np.array([0.0, 1.0, 2.0, 3.0])
    trend = fit_linear_trend(kilometers, 5.0 - 0.5 * kilometers)
    assert trend.slope == pytest.approx(-0.5)
    assert trend.intercept == pytest.approx(5.0)
    assert trend.slope_standard_error == pytest.approx(0.0, abs=1e-12)


def test_linear_trend_ignores_missing_values() -> None:
    kilometers = np.array([0.0, 1.0, math.nan, 2.0, 3.0])
    state_of_health = np.array([1.0, 2.0, 50.0, math.nan, 4.0])
    trend = fit_linear_trend(kilometers, state_of_health)
    assert trend.sample_count == 3
    assert trend.slope == pytest.approx(1.0)


def test_linear_trend_is_nan_below_three_points() -> None:
    trend = fit_linear_trend(np.array([0.0, 1.0]), np.array([1.0, 2.0]))
    assert math.isnan(trend.slope)
    assert trend.sample_count == 2


def test_linear_trend_is_nan_for_equal_x() -> None:
    trend = fit_linear_trend(np.full(4, 2.0), np.array([1.0, 2.0, 3.0, 4.0]))
    assert math.isnan(trend.slope)


def test_arrhenius_fit_recovers_activation_temperature() -> None:
    temperatures = np.array([15.0, 25.0, 35.0, 45.0])
    resistances = 0.01 * np.exp(2000.0 / (temperatures + KELVIN_AT_ZERO_CELSIUS))
    fit = fit_arrhenius(temperatures, resistances)
    assert fit.slope == pytest.approx(2000.0)


def test_resistance_correction_to_reference_temperature() -> None:
    fit = LinearTrend(
        slope=2000.0,
        intercept=0.0,
        slope_standard_error=0.0,
        residual_standard_deviation=0.0,
        sample_count=4,
    )
    assert resistance_at_reference_temperature(1.0, 25.0, fit) == pytest.approx(1.0)
    assert resistance_at_reference_temperature(1.2, 15.0, fit) < 1.2


@pytest.mark.parametrize(
    ("peak_kilowatts", "expected"),
    [
        pytest.param(9.5, ChargingPowerClass.LOW, id="11 kW wallbox"),
        pytest.param(13.6, ChargingPowerClass.MEDIUM, id="medium"),
        pytest.param(19.5, ChargingPowerClass.HIGH, id="22 kW"),
    ],
)
def test_classify_charging_power(peak_kilowatts: float, expected: ChargingPowerClass) -> None:
    assert classify_charging_power(peak_kilowatts) is expected


def test_reference_curve_capacity_scales_with_charge() -> None:
    reference_session = constant_current_session(
        capacity_ampere_hours=144.0, start_state_of_charge_percent=5.0, duration_hours=3.8
    )
    reference = build_reference_charge_curve(reference_session, 144.0)
    larger = constant_current_session(
        capacity_ampere_hours=150.0, start_state_of_charge_percent=40.0, duration_hours=1.5
    )
    assert capacity_from_reference_curve_ampere_hours(larger.signals, reference) == pytest.approx(
        150.0, rel=1e-3
    )


def test_reference_curve_capacity_is_nan_outside_reference_range() -> None:
    reference_session = constant_current_session(start_state_of_charge_percent=50.0)
    reference = build_reference_charge_curve(reference_session, 144.0)
    earlier = constant_current_session(start_state_of_charge_percent=20.0)
    assert math.isnan(capacity_from_reference_curve_ampere_hours(earlier.signals, reference))


def drive(
    *, recording_id: str, start: pd.Timestamp, end_percent: float, counter: float
) -> RecordingSummary:
    return RecordingSummary(
        kind=RecordingKind.DRIVING,
        recording_id=recording_id,
        start_time=start,
        end_time=start + pd.Timedelta(minutes=30),
        start_state_of_charge_percent=end_percent + 5.0,
        end_state_of_charge_percent=end_percent,
        state_of_health_percent=93.5,
        start_odometer_kilometers=90000.0,
        end_odometer_kilometers=90020.0,
        start_charge_total_kilowatt_hours=counter,
        end_charge_total_kilowatt_hours=counter,
    )


def test_session_context_from_neighbouring_drives() -> None:
    session = constant_current_session(duration_hours=2.0)
    metrics = compute_session_metrics(session, BATTERY)
    recordings = [
        drive(
            recording_id="1",
            start=START - pd.Timedelta(minutes=30),
            end_percent=20.0,
            counter=16000.0,
        ),
        drive(
            recording_id="2",
            start=START + pd.Timedelta(hours=5),
            end_percent=metrics.end_state_of_charge_percent - 6.0,
            counter=16025.0,
        ),
    ]
    context = session_context(metrics, recordings)
    assert context.odometer_kilometers == pytest.approx(90020.0)
    assert context.counter_energy_kilowatt_hours == pytest.approx(25.0)
    assert context.state_of_charge_change_until_next_drive_percent == pytest.approx(-1.0)
    assert context.parking_hours_until_next_drive == pytest.approx(3.0)
    assert context.recording_is_complete


def test_session_context_without_following_drive_is_incomplete() -> None:
    metrics = compute_session_metrics(constant_current_session(), BATTERY)
    recordings = [
        drive(
            recording_id="1",
            start=START - pd.Timedelta(minutes=30),
            end_percent=20.0,
            counter=16000.0,
        )
    ]
    context = session_context(metrics, recordings)
    assert math.isnan(context.counter_energy_kilowatt_hours)
    assert not context.recording_is_complete


def test_span_to_detect_slope_scales_with_power_of_two_thirds() -> None:
    trend = LinearTrend(
        slope=0.0,
        intercept=0.0,
        slope_standard_error=0.4,
        residual_standard_deviation=1.0,
        sample_count=30,
    )
    assert span_to_detect_slope(trend, 1000.0, 0.8) == pytest.approx(1000.0)
    assert span_to_detect_slope(trend, 1000.0, 0.1) == pytest.approx(4000.0)


def test_compare_sessions_rejects_unknown_reference() -> None:
    session = constant_current_session()
    metrics = compute_session_metrics(session, BATTERY)
    with pytest.raises(ValueError, match="reference session"):
        compare_sessions([session], [metrics], [], "011", BATTERY)
