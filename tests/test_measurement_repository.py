from pathlib import Path

import pytest

from charging_analysis.measurement_repository import (
    MeasurementNotFoundError,
    MeasurementRepository,
    MeasurementRepositoryOptions,
)
from charging_analysis.model import SIGNAL_COLUMNS, RecordingKind
from charging_analysis.reference_cell import (
    OCV_STATE_OF_CHARGE,
    extract_open_circuit_voltage_curve,
    reference_capacity_ampere_hours,
)


def repository(data_root: Path) -> MeasurementRepository:
    return MeasurementRepository(
        MeasurementRepositoryOptions(
            charging_directory=data_root / "ChargingMode",
            driving_directory=data_root / "DrivingCycle",
            reference_cell_file=data_root / "Messdaten" / "LG78_Z01_Checkup_4.txt",
        )
    )


def test_loads_charging_session_in_wide_format(data_root: Path) -> None:
    measurements = repository(data_root)
    assert measurements.list_charging_session_ids() == ["000"]
    session = measurements.load_charging_session("000")
    assert session.vehicle_identification_number == "VF1TEST0000000001"
    assert list(session.signals.columns) == list(SIGNAL_COLUMNS)
    assert session.signals.index.is_monotonic_increasing


def test_missing_session_raises_not_found(data_root: Path) -> None:
    with pytest.raises(MeasurementNotFoundError):
        repository(data_root).load_charging_session("999")


def test_missing_directory_fails_at_construction(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="does not exist"):
        repository(tmp_path)


def test_summarizes_driving_recording(data_root: Path) -> None:
    (summary,) = repository(data_root).summarize_driving_recordings()
    assert summary.kind is RecordingKind.DRIVING
    assert summary.recording_id == "01"
    assert summary.start_state_of_charge_percent == pytest.approx(60.0)
    assert summary.state_of_health_percent == pytest.approx(93.5)


def test_open_circuit_voltage_curve_from_reference_test(data_root: Path) -> None:
    test = repository(data_root).load_reference_cell_test()
    curve = extract_open_circuit_voltage_curve(test)
    assert reference_capacity_ampere_hours(test) == pytest.approx(77.4)
    assert len(curve) == 5
    assert curve[OCV_STATE_OF_CHARGE].iloc[0] == pytest.approx(98.0, abs=0.2)
    assert curve[OCV_STATE_OF_CHARGE].iloc[-1] == pytest.approx(90.0, abs=0.5)
