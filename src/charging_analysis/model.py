"""Domain types shared by all layers of the charging analysis."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum, IntEnum

import numpy as np
import numpy.typing as npt
import pandas as pd

FloatArray = npt.NDArray[np.float64]

VOLTAGE = "voltage_volts"
CURRENT = "current_amperes"
STATE_OF_CHARGE = "state_of_charge_percent"
TEMPERATURE = "temperature_celsius"
CHARGE_STATE = "charge_state"

SIGNAL_COLUMNS = (VOLTAGE, CURRENT, STATE_OF_CHARGE, TEMPERATURE, CHARGE_STATE)


class ChargeState(IntEnum):
    """Values of UDS_HV_BATTERY_CHARGE_STATE (signal 4845).

    Codes 1 to 7 come from the signal catalog. Codes 0, 8 and 11 are not
    documented there; their meaning is inferred from the order in which they
    appear in every recorded charging session (0 -> 11 -> 2 -> 8 -> 1).
    """

    IDLE = 0
    END_OF_CHARGE = 1
    CHARGE_BREAK = 2
    CABLE_UNPLUGGED = 3
    CHARGING_FAILURE = 4
    SLOW_CHARGING = 5
    FAST_CHARGING = 6
    DISCHARGING = 7
    CHARGING_ACTIVE = 8
    INITIALISATION = 11


class ChargingPhase(Enum):
    """Phases of an AC charging session as seen at the battery terminals."""

    PREPARATION = "preparation"
    CONSTANT_POWER = "constant_power"
    CONSTANT_VOLTAGE = "constant_voltage"
    FINISHED = "finished"


@dataclass(frozen=True)
class BatterySpecification:
    """Electrical layout and rated values of the traction battery.

    The defaults describe a 96s2p pack of LG E78 cells (78 Ah each), the cell
    type of the reference measurements. The measured charge per 100 % SoC
    (about 145 Ah) rules out the 41 kWh pack with 63 Ah cells.
    """

    nominal_capacity_ampere_hours: float = 156.0
    cells_in_series: int = 96
    cells_in_parallel: int = 2


@dataclass(frozen=True)
class ChargingSession:
    """One recorded charging session in wide format.

    `signals` is indexed by timestamp and holds the columns in SIGNAL_COLUMNS;
    a column is NaN at timestamps where that signal was not sampled. The
    vehicle identification number is None when the file header lacks it.
    """

    session_id: str
    vehicle_identification_number: str | None
    signals: pd.DataFrame


@dataclass(frozen=True)
class SessionMetrics:
    """Characteristic values of one charging session; units are in the names."""

    session_id: str
    start_time: pd.Timestamp
    duration_hours: float
    start_state_of_charge_percent: float
    end_state_of_charge_percent: float
    delta_state_of_charge_percent: float
    charge_ampere_hours: float
    energy_kilowatt_hours: float
    mean_charging_power_kilowatts: float
    peak_charging_power_kilowatts: float
    maximum_current_amperes: float
    maximum_c_rate_per_hour: float
    start_temperature_celsius: float
    minimum_temperature_celsius: float
    maximum_temperature_celsius: float
    maximum_voltage_volts: float
    constant_voltage_share_of_charge_percent: float
    capacity_ampere_hours: float
    capacity_from_slope_ampere_hours: float
    energy_per_full_charge_kilowatt_hours: float
    state_of_health_capacity_percent: float
    step_resistance_milliohms: float
    longest_sampling_gap_seconds: float
    reached_end_of_charge: bool


class RecordingKind(Enum):
    """Kind of a recording file: a driving cycle or a charging session."""

    DRIVING = "driving"
    CHARGING = "charging"


@dataclass(frozen=True)
class RecordingSummary:
    """Start and end values of one recording file.

    The BMS counters (state of health, odometer, total charged energy) are only
    logged during driving; they are NaN for charging recordings.
    """

    kind: RecordingKind
    recording_id: str
    start_time: pd.Timestamp
    end_time: pd.Timestamp
    start_state_of_charge_percent: float
    end_state_of_charge_percent: float
    state_of_health_percent: float = float("nan")
    start_odometer_kilometers: float = float("nan")
    end_odometer_kilometers: float = float("nan")
    start_charge_total_kilowatt_hours: float = float("nan")
    end_charge_total_kilowatt_hours: float = float("nan")
