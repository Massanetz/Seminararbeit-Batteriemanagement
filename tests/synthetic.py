"""Synthetic charging sessions with known characteristic values."""

from __future__ import annotations

import numpy as np
import pandas as pd

from charging_analysis.model import (
    CHARGE_STATE,
    CURRENT,
    STATE_OF_CHARGE,
    TEMPERATURE,
    VOLTAGE,
    ChargeState,
    ChargingSession,
    FloatArray,
)

SAMPLE_SECONDS = 2
START = pd.Timestamp("2026-06-30 14:00:00")


def constant_current_session(
    *,
    current_amperes: float = 36.0,
    capacity_ampere_hours: float = 144.0,
    start_state_of_charge_percent: float = 20.0,
    duration_hours: float = 2.0,
    idle_samples: int = 5,
    resistance_ohms: float = 0.05,
) -> ChargingSession:
    """Idle samples at 1 A, then constant current; SoC follows exact Coulomb counting."""
    sample_count = int(duration_hours * 3600 / SAMPLE_SECONDS) + 1
    index = pd.date_range(START, periods=sample_count, freq=f"{SAMPLE_SECONDS}s")
    current = np.full(sample_count, current_amperes)
    current[:idle_samples] = 1.0
    elapsed_hours = np.arange(sample_count) * SAMPLE_SECONDS / 3600
    charge = np.concatenate(([0.0], np.cumsum((current[1:] + current[:-1]) / 2))) * (
        SAMPLE_SECONDS / 3600
    )
    state_of_charge = start_state_of_charge_percent + charge / capacity_ampere_hours * 100
    open_circuit_voltage = 340.0 + 0.5 * (state_of_charge - start_state_of_charge_percent)
    charge_state = np.full(sample_count, int(ChargeState.CHARGING_ACTIVE))
    charge_state[:idle_samples] = int(ChargeState.CHARGE_BREAK)
    charge_state[-1] = int(ChargeState.END_OF_CHARGE)
    signals = pd.DataFrame(
        {
            VOLTAGE: open_circuit_voltage + resistance_ohms * current,
            CURRENT: current,
            STATE_OF_CHARGE: state_of_charge,
            TEMPERATURE: 25.0 + elapsed_hours,
            CHARGE_STATE: charge_state.astype(float),
        },
        index=index,
    )
    return ChargingSession(session_id="900", vehicle_identification_number="TEST", signals=signals)


def with_signal(session: ChargingSession, column: str, values: FloatArray) -> ChargingSession:
    signals = session.signals.copy()
    signals[column] = values
    return ChargingSession(session.session_id, session.vehicle_identification_number, signals)
