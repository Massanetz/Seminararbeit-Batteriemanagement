import math

import numpy as np
import pandas as pd
import pytest

from charging_analysis.metrics import (
    cell_resistance_from_pack,
    compute_session_metrics,
    constant_voltage_start_time,
    coulomb_counted_state_of_charge,
    detect_phases,
    estimate_capacity_from_slope_ampere_hours,
    estimate_step_resistance_ohms,
    extrapolate_to_full_state_of_charge,
    integrate_charge_ampere_hours,
    integrate_energy_kilowatt_hours,
    state_of_health_percent,
)
from charging_analysis.model import CURRENT, VOLTAGE, BatterySpecification, ChargingPhase
from tests.synthetic import constant_current_session, with_signal

BATTERY = BatterySpecification()


def test_charge_integration_matches_constant_current() -> None:
    session = constant_current_session(current_amperes=36.0, duration_hours=2.0, idle_samples=0)
    assert integrate_charge_ampere_hours(session.signals) == pytest.approx(72.0, rel=1e-9)


def test_energy_integration_matches_constant_power() -> None:
    session = constant_current_session(idle_samples=0)
    signals = session.signals.assign(**{VOLTAGE: 400.0, CURRENT: 25.0})
    assert integrate_energy_kilowatt_hours(signals) == pytest.approx(20.0, rel=1e-9)


@pytest.mark.parametrize(
    ("quantity", "delta_state_of_charge", "expected"),
    [
        pytest.param(72.0, 50.0, 144.0, id="half charge"),
        pytest.param(137.1, 95.04, 144.255, id="nearly full charge"),
        pytest.param(1.0, 0.5, math.nan, id="below resolution"),
    ],
)
def test_extrapolate_to_full_state_of_charge(
    quantity: float, delta_state_of_charge: float, expected: float
) -> None:
    result = extrapolate_to_full_state_of_charge(quantity, delta_state_of_charge)
    if math.isnan(expected):
        assert math.isnan(result)
    else:
        assert result == pytest.approx(expected, rel=1e-3)


def test_state_of_health_relative_to_nominal() -> None:
    assert state_of_health_percent(146.0, 156.0) == pytest.approx(93.59, abs=0.01)


def test_capacity_recovered_from_exact_coulomb_counting() -> None:
    session = constant_current_session(capacity_ampere_hours=144.0)
    metrics = compute_session_metrics(session, BATTERY)
    assert metrics.capacity_ampere_hours == pytest.approx(144.0, rel=1e-6)
    assert metrics.capacity_from_slope_ampere_hours == pytest.approx(144.0, rel=1e-6)
    assert metrics.reached_end_of_charge


def test_slope_capacity_needs_window_coverage() -> None:
    session = constant_current_session(start_state_of_charge_percent=70.0, duration_hours=0.5)
    assert math.isnan(estimate_capacity_from_slope_ampere_hours(session.signals))


def test_step_resistance_recovers_ohmic_drop() -> None:
    session = constant_current_session(resistance_ohms=0.05)
    assert estimate_step_resistance_ohms(session.signals) == pytest.approx(0.05, rel=0.01)


def test_step_resistance_is_nan_without_idle_start() -> None:
    session = constant_current_session(idle_samples=0)
    assert math.isnan(estimate_step_resistance_ohms(session.signals))


def test_cell_resistance_from_pack_layout() -> None:
    assert cell_resistance_from_pack(48.0, BATTERY) == pytest.approx(1.0)


def test_phases_without_constant_voltage() -> None:
    phases = detect_phases(constant_current_session().signals, BATTERY)
    assert phases.iloc[0] is ChargingPhase.PREPARATION
    assert set(phases.iloc[5:]) == {ChargingPhase.CONSTANT_POWER}


def test_phases_detect_constant_voltage_at_charge_end_voltage() -> None:
    session = constant_current_session()
    voltage = session.signals[VOLTAGE].to_numpy().copy()
    voltage[-100:] = 400.2
    phases = detect_phases(with_signal(session, VOLTAGE, voltage).signals, BATTERY)
    assert phases.iloc[-50] is ChargingPhase.CONSTANT_VOLTAGE
    assert phases.iloc[-200] is ChargingPhase.CONSTANT_POWER


def test_constant_voltage_start_is_none_below_charge_end_voltage() -> None:
    voltage = pd.Series([350.0, 380.0, 395.0], index=pd.date_range("2026-01-01", periods=3))
    assert constant_voltage_start_time(voltage, BATTERY) is None


def test_coulomb_counted_state_of_charge_starts_at_bms_value() -> None:
    session = constant_current_session(start_state_of_charge_percent=20.0)
    trajectory = coulomb_counted_state_of_charge(session.signals, 144.0)
    assert trajectory.iloc[0] == pytest.approx(20.0)
    assert np.allclose(trajectory.to_numpy(), session.signals["state_of_charge_percent"].to_numpy())
