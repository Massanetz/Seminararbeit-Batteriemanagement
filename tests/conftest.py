"""A data root in the layout of the course data, written with synthetic values."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from charging_analysis.model import CHARGE_STATE, CURRENT, STATE_OF_CHARGE, TEMPERATURE, VOLTAGE
from tests.synthetic import constant_current_session

SIGNAL_ID_BY_COLUMN = {
    VOLTAGE: (4820, "UDS_HV_BATTERY_VOLTAGE", "V"),
    CURRENT: (4821, "UDS_HV_BATTERY_CURRENT", "A"),
    TEMPERATURE: (4810, "UDS_HV_BATTERY_TEMPERATURE", "C"),
    STATE_OF_CHARGE: (4840, "UDS_HV_BATTERY_STATE_OF_CHARGE_SOC", "%"),
    CHARGE_STATE: (4845, "UDS_HV_BATTERY_CHARGE_STATE", ""),
}
VEHICLE = "VF1TEST0000000001"


@pytest.fixture
def data_root(tmp_path: Path) -> Path:
    write_charging_file(tmp_path / "ChargingMode" / "Zoe_244E_ladesequenz_000.csv")
    write_driving_file(tmp_path / "DrivingCycle" / "Zoe_244E_timeseries_cycle_01.csv")
    write_reference_cell_file(tmp_path / "Messdaten" / "LG78_Z01_Checkup_4.txt")
    return tmp_path


def write_charging_file(path: Path) -> None:
    session = constant_current_session(duration_hours=1.0)
    rows: list[tuple[object, ...]] = []
    for column, (signal_id, name, unit) in SIGNAL_ID_BY_COLUMN.items():
        for timestamp, value in zip(session.signals.index, session.signals[column], strict=True):
            stamp = timestamp.strftime("%Y-%m-%d %H:%M:%S")
            rows.append(
                (len(rows), VEHICLE, signal_id, value, stamp, stamp, "244E", stamp, name, unit)
            )
    table = pd.DataFrame(
        rows,
        columns=[
            "entryId",
            "vin",
            "valueId",
            "value",
            "storedOn",
            "lastUpdate",
            "fahrzeug",
            "storedOn_raw",
            "valueName",
            "unit",
        ],
    ).sort_values("storedOn", kind="stable")
    path.parent.mkdir(parents=True)
    with path.open("w", encoding="utf-8-sig", newline="") as file:
        file.write(
            f"# Fahrzeug-VIN: {VEHICLE}\n# Startzeitpunkt der Messung: 2026-06-30 14:00:00\n"
        )
        table.to_csv(file, index=False)


def write_driving_file(path: Path) -> None:
    times = pd.date_range("2026-06-30 12:00:00", "2026-06-30 14:00:00", freq="60s")
    rows: list[tuple[object, ...]] = []
    for index, timestamp in enumerate(times):
        stamp = timestamp.strftime("%Y-%m-%d %H:%M:%S")
        values = {
            4840: 60.0 - 40.0 * index / len(times),
            4830: 93.5,
            4055: 90000.0 + index,
            4805: 16000.0,
        }
        rows.extend(
            (len(rows), VEHICLE, signal_id, value, stamp, stamp, "244E")
            for signal_id, value in values.items()
        )
    path.parent.mkdir(parents=True)
    pd.DataFrame(
        rows, columns=["entryId", "vin", "valueId", "value", "storedOn", "lastUpdate", "fahrzeug"]
    ).to_csv(path, index=False, encoding="utf-8-sig")


def write_reference_cell_file(path: Path) -> None:
    """Full charge, a one-hour rest, then five 2 % discharge pulses with 20-minute rests."""
    capacity = 77.4
    pulse_current = -7.74
    steps = [(38, 4.1, 3600, 7.74)]
    steps.append((40, 4.19, 3600, 0.0))
    voltage = 4.19
    for _ in range(5):
        steps.append((44, voltage - 0.04, 720, pulse_current))
        voltage -= 0.02
        steps.append((45, voltage, 1200, 0.0))
    time = 0.0
    lines = []
    for line, step_voltage, duration, current in steps:
        for second in np.arange(0, duration, 60.0):
            lines.append(
                f"{time + second} 0 0 0 {line} {step_voltage} {current} 0 0 0 0 0 0 0 0 "
                f"25 0 0 1 {capacity} 0"
            )
        time += duration
    header = (
        "#Time[s] DataSet t-Step[s] t-Set[s] Line U[V] I[A] P[W] Ah-Charge Ah-Discharge "
        "Ah-Step Ah-Set Wh-Charge Wh-Discharge Wh-Step T1[°C] Climate-T Cyc-Count State "
        "cap ah_soc_step"
    )
    path.parent.mkdir(parents=True)
    path.write_text(
        "#Resultfile from Basytec Battery Test System\n#\n"
        + header
        + "\n"
        + "\n".join(lines)
        + "\n",
        encoding="latin-1",
    )
