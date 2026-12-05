"""Reads the vehicle and cell measurement files."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from charging_analysis.model import (
    CHARGE_STATE,
    CURRENT,
    SIGNAL_COLUMNS,
    STATE_OF_CHARGE,
    TEMPERATURE,
    VOLTAGE,
    ChargingSession,
    RecordingKind,
    RecordingSummary,
)
from charging_analysis.reference_cell import (
    CELL_CURRENT,
    CELL_VOLTAGE,
    MEASURED_CAPACITY,
    TEST_LINE,
    TIME_SECONDS,
)

CHARGING_FILE_PREFIX = "Zoe_244E_ladesequenz_"
DRIVING_FILE_PREFIX = "Zoe_244E_timeseries_cycle_"

STATE_OF_HEALTH_SIGNAL_ID = 4830
ODOMETER_SIGNAL_ID = 4055
CHARGE_TOTAL_SIGNAL_ID = 4805
STATE_OF_CHARGE_SIGNAL_ID = 4840
COLUMN_BY_SIGNAL_ID = {
    4820: VOLTAGE,
    4821: CURRENT,
    STATE_OF_CHARGE_SIGNAL_ID: STATE_OF_CHARGE,
    4810: TEMPERATURE,
    4845: CHARGE_STATE,
}
DRIVING_SUMMARY_SIGNAL_IDS = (
    STATE_OF_CHARGE_SIGNAL_ID,
    STATE_OF_HEALTH_SIGNAL_ID,
    ODOMETER_SIGNAL_ID,
    CHARGE_TOTAL_SIGNAL_ID,
)
VEHICLE_IDENTIFICATION_PATTERN = re.compile(r"Fahrzeug-VIN:\s*(\S+)")
REFERENCE_COLUMN_BY_HEADER = {
    "Time[s]": TIME_SECONDS,
    "Line": TEST_LINE,
    "U[V]": CELL_VOLTAGE,
    "I[A]": CELL_CURRENT,
    "cap": MEASURED_CAPACITY,
}


class MeasurementNotFoundError(Exception):
    """A requested measurement file does not exist."""


class MeasurementFormatError(Exception):
    """A measurement file exists but does not have the expected layout."""


@dataclass(frozen=True)
class MeasurementRepositoryOptions:
    charging_directory: Path
    driving_directory: Path
    reference_cell_file: Path


class MeasurementRepository:
    """File access to the charging, driving and reference cell measurements."""

    def __init__(self, options: MeasurementRepositoryOptions) -> None:
        for directory in (options.charging_directory, options.driving_directory):
            if not directory.is_dir():
                raise ValueError(f"measurement directory {directory} does not exist")
        if not options.reference_cell_file.is_file():
            raise ValueError(f"reference cell file {options.reference_cell_file} does not exist")
        self._options = options

    def list_charging_session_ids(self) -> list[str]:
        return sorted(
            path.stem.removeprefix(CHARGING_FILE_PREFIX)
            for path in self._options.charging_directory.glob(f"{CHARGING_FILE_PREFIX}*.csv")
        )

    def load_charging_session(self, session_id: str) -> ChargingSession:
        """Raises MeasurementNotFoundError or MeasurementFormatError."""
        path = self._options.charging_directory / f"{CHARGING_FILE_PREFIX}{session_id}.csv"
        if not path.is_file():
            raise MeasurementNotFoundError(f"charging session {session_id} at {path}")
        try:
            long_format = read_long_format(path)
        except (KeyError, ValueError) as error:
            raise MeasurementFormatError(f"read charging session {session_id}") from error
        return ChargingSession(
            session_id=session_id,
            vehicle_identification_number=read_vehicle_identification_number(path),
            signals=to_wide_format(long_format),
        )

    def summarize_driving_recordings(self) -> list[RecordingSummary]:
        paths = sorted(self._options.driving_directory.glob(f"{DRIVING_FILE_PREFIX}*.csv"))
        try:
            return [summarize_driving_recording(path) for path in paths]
        except (KeyError, ValueError, IndexError) as error:
            raise MeasurementFormatError("summarize driving recordings") from error

    def load_reference_cell_test(self) -> pd.DataFrame:
        path = self._options.reference_cell_file
        try:
            return read_basytec_result(path)
        except (KeyError, ValueError) as error:
            raise MeasurementFormatError(f"read reference cell test {path}") from error


def read_long_format(path: Path) -> pd.DataFrame:
    """Rows of (timestamp, signal id, value) from a telematics export."""
    table = pd.read_csv(
        path, comment="#", encoding="utf-8-sig", usecols=["valueId", "value", "storedOn"]
    )
    return pd.DataFrame(
        {
            "timestamp": pd.to_datetime(table["storedOn"]),
            "signal_id": table["valueId"].astype(int),
            "value": pd.to_numeric(table["value"], errors="coerce"),
        }
    )


def to_wide_format(long_format: pd.DataFrame) -> pd.DataFrame:
    known = long_format[long_format["signal_id"].isin(COLUMN_BY_SIGNAL_ID.keys())]
    wide = known.pivot_table(index="timestamp", columns="signal_id", values="value", aggfunc="last")
    wide = wide.rename(columns=COLUMN_BY_SIGNAL_ID).reindex(columns=list(SIGNAL_COLUMNS))
    wide.columns.name = None
    return wide.sort_index()


def read_vehicle_identification_number(path: Path) -> str | None:
    with path.open(encoding="utf-8-sig") as file:
        for line in file:
            if not line.startswith("#"):
                break
            match = VEHICLE_IDENTIFICATION_PATTERN.search(line)
            if match:
                return match.group(1)
    return None


def summarize_driving_recording(path: Path) -> RecordingSummary:
    long_format = read_long_format(path)
    selected = long_format[long_format["signal_id"].isin(DRIVING_SUMMARY_SIGNAL_IDS)].dropna()

    def first_and_last(signal_id: int) -> tuple[float, float]:
        values = selected.loc[selected["signal_id"] == signal_id, "value"]
        if values.empty:
            return np.nan, np.nan
        return float(values.iloc[0]), float(values.iloc[-1])

    start_state_of_charge, end_state_of_charge = first_and_last(STATE_OF_CHARGE_SIGNAL_ID)
    _, state_of_health = first_and_last(STATE_OF_HEALTH_SIGNAL_ID)
    start_odometer, end_odometer = first_and_last(ODOMETER_SIGNAL_ID)
    start_charge_total, end_charge_total = first_and_last(CHARGE_TOTAL_SIGNAL_ID)
    return RecordingSummary(
        kind=RecordingKind.DRIVING,
        recording_id=path.stem.removeprefix(DRIVING_FILE_PREFIX),
        start_time=long_format["timestamp"].min(),
        end_time=long_format["timestamp"].max(),
        start_state_of_charge_percent=start_state_of_charge,
        end_state_of_charge_percent=end_state_of_charge,
        state_of_health_percent=state_of_health,
        start_odometer_kilometers=start_odometer,
        end_odometer_kilometers=end_odometer,
        start_charge_total_kilowatt_hours=start_charge_total,
        end_charge_total_kilowatt_hours=end_charge_total,
    )


def read_basytec_result(path: Path) -> pd.DataFrame:
    header = read_basytec_header(path)
    table = pd.read_csv(path, sep=r"\s+", comment="#", names=header, encoding="latin-1")
    return table[list(REFERENCE_COLUMN_BY_HEADER)].rename(columns=REFERENCE_COLUMN_BY_HEADER)


def read_basytec_header(path: Path) -> list[str]:
    """Column names from the last comment line, which holds the header."""
    header_line = ""
    with path.open(encoding="latin-1") as file:
        for line in file:
            if not line.startswith("#"):
                break
            header_line = line
    return header_line.lstrip("#").split()
