"""Open circuit voltage curve of the reference cell (LG E78) from a Basytec check-up test.

The check-up charges the cell fully, then discharges and recharges it in 2 %
steps with a 20-minute rest after each step. The voltage at the end of each
rest approximates the open circuit voltage (OCV) at that state of charge.
"""

from __future__ import annotations

from enum import Enum

import numpy as np
import pandas as pd

from charging_analysis.metrics import PERCENT, SECONDS_PER_HOUR
from charging_analysis.model import FloatArray

TIME_SECONDS = "time_seconds"
TEST_LINE = "test_line"
CELL_VOLTAGE = "voltage_volts"
CELL_CURRENT = "current_amperes"
MEASURED_CAPACITY = "capacity_ampere_hours"

OCV_STATE_OF_CHARGE = "state_of_charge_percent"
OCV_VOLTAGE = "open_circuit_voltage_volts"
OCV_DIRECTION = "direction"

MINIMUM_PULSE_REST_SECONDS = 1000.0
MAXIMUM_PULSE_REST_SECONDS = 1500.0
MINIMUM_FULL_CHARGE_REST_SECONDS = 3000.0
MINIMUM_FULL_CHARGE_VOLTS = 4.15
REST_CURRENT_AMPERES = 0.01


class StepDirection(Enum):
    """Direction of the current step that preceded an OCV rest."""

    CHARGE = "charge"
    DISCHARGE = "discharge"


def reference_capacity_ampere_hours(test: pd.DataFrame) -> float:
    """Discharge capacity the test system measured in the check-up."""
    return float(test[MEASURED_CAPACITY].max())


def extract_open_circuit_voltage_curve(test: pd.DataFrame) -> pd.DataFrame:
    """OCV points after the last full charge, one row per rest.

    SoC is counted from the full charge (100 %) by integrating the current and
    dividing by the measured capacity. Raises ValueError when the test holds no
    full charge followed by pulse rests.
    """
    steps = summarize_steps(test)
    is_pulse_rest = is_rest(steps) & steps["duration_seconds"].between(
        MINIMUM_PULSE_REST_SECONDS, MAXIMUM_PULSE_REST_SECONDS
    )
    if not is_pulse_rest.any():
        raise ValueError("reference test contains no pulse rests")
    first_pulse_rest = is_pulse_rest.idxmax()
    is_full_charge_rest = (
        is_rest(steps)
        & (steps["duration_seconds"] >= MINIMUM_FULL_CHARGE_REST_SECONDS)
        & (steps["end_voltage_volts"] >= MINIMUM_FULL_CHARGE_VOLTS)
        & (steps.index < first_pulse_rest)
    )
    if not is_full_charge_rest.any():
        raise ValueError("reference test contains no full charge before the pulse rests")
    full_charge = steps[is_full_charge_rest].iloc[-1]
    capacity = reference_capacity_ampere_hours(test)
    pulse_rests = steps[is_pulse_rest]
    state_of_charge = (
        PERCENT
        + (pulse_rests["end_charge_ampere_hours"] - full_charge["end_charge_ampere_hours"])
        / capacity
        * PERCENT
    )
    preceding_current = steps["mean_current_amperes"].shift(1).loc[pulse_rests.index]
    direction = np.where(
        preceding_current > 0, StepDirection.CHARGE.value, StepDirection.DISCHARGE.value
    )
    return pd.DataFrame(
        {
            OCV_STATE_OF_CHARGE: state_of_charge.to_numpy(),
            OCV_VOLTAGE: pulse_rests["end_voltage_volts"].to_numpy(),
            OCV_DIRECTION: direction,
        }
    )


def summarize_steps(test: pd.DataFrame) -> pd.DataFrame:
    """One row per contiguous test-plan line: duration, mean current, end voltage and charge."""
    charge = cumulative_cell_charge_ampere_hours(test)
    step_number = (test[TEST_LINE] != test[TEST_LINE].shift()).cumsum()
    grouped = test.assign(charge=charge).groupby(step_number)
    steps = pd.DataFrame(
        {
            "duration_seconds": grouped[TIME_SECONDS].last() - grouped[TIME_SECONDS].first(),
            "mean_current_amperes": grouped[CELL_CURRENT].mean(),
            "end_voltage_volts": grouped[CELL_VOLTAGE].last(),
            "end_charge_ampere_hours": grouped["charge"].last(),
        }
    )
    return steps.reset_index(drop=True)


def is_rest(steps: pd.DataFrame) -> pd.Series:
    return steps["mean_current_amperes"].abs() < REST_CURRENT_AMPERES


def cumulative_cell_charge_ampere_hours(test: pd.DataFrame) -> pd.Series:
    time = test[TIME_SECONDS].to_numpy()
    current = test[CELL_CURRENT].to_numpy()
    increments = np.diff(time) * (current[1:] + current[:-1]) / 2
    return pd.Series(
        np.concatenate(([0.0], np.cumsum(increments))) / SECONDS_PER_HOUR, index=test.index
    )


def mean_open_circuit_voltage(
    curve: pd.DataFrame, state_of_charge_percent: FloatArray
) -> FloatArray:
    """OCV averaged over charge and discharge direction (removes the hysteresis)."""
    voltages = [
        np.interp(
            state_of_charge_percent,
            branch[OCV_STATE_OF_CHARGE].to_numpy(),
            branch[OCV_VOLTAGE].to_numpy(),
        )
        for _, branch in curve.sort_values(OCV_STATE_OF_CHARGE).groupby(OCV_DIRECTION)
    ]
    return np.asarray(np.mean(voltages, axis=0), dtype=np.float64)
