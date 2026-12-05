"""Orchestrates the evaluation of the charging recordings."""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Iterable
from dataclasses import dataclass
from enum import Enum
from typing import Any

import pandas as pd

from charging_analysis.figures import (
    plot_recording_timeline,
    plot_session_overview,
    plot_state_of_charge_linearity,
    plot_voltage_versus_state_of_charge,
)
from charging_analysis.measurement_repository import MeasurementRepository
from charging_analysis.metrics import (
    compute_session_metrics,
    coulomb_counted_state_of_charge,
    cumulative_charge_ampere_hours,
    detect_phases,
)
from charging_analysis.model import (
    STATE_OF_CHARGE,
    BatterySpecification,
    ChargingSession,
    RecordingKind,
    RecordingSummary,
    SessionMetrics,
)
from charging_analysis.reference_cell import (
    extract_open_circuit_voltage_curve,
    reference_capacity_ampere_hours,
)
from charging_analysis.result_repository import ResultRepository
from charging_analysis.separation import (
    SessionContentCheck,
    TimelineCheck,
    check_session_content,
    check_timeline,
)
from charging_analysis.tables import (
    content_check_table,
    session_metrics_table,
    timeline_summary_table,
)


@dataclass(frozen=True)
class SeparationReport:
    content_checks: tuple[SessionContentCheck, ...]
    timeline: TimelineCheck


@dataclass(frozen=True)
class SessionReport:
    metrics: SessionMetrics
    bms_state_of_health_percent: float
    reference_cell_capacity_ampere_hours: float


@dataclass(frozen=True)
class ChargingAnalysisServiceOptions:
    measurement_repository: MeasurementRepository
    result_repository: ResultRepository
    battery: BatterySpecification


class ChargingAnalysisService:
    """Evaluates charging recordings and publishes figures and tables for the report."""

    def __init__(self, options: ChargingAnalysisServiceOptions) -> None:
        self._options = options

    def publish_separation_check(self) -> SeparationReport:
        """Check every charging recording for driving content and against the driving timeline."""
        measurements = self._options.measurement_repository
        sessions = [
            measurements.load_charging_session(session_id)
            for session_id in measurements.list_charging_session_ids()
        ]
        recordings = [
            *measurements.summarize_driving_recordings(),
            *map(summarize_session, sessions),
        ]
        report = SeparationReport(
            content_checks=tuple(check_session_content(session) for session in sessions),
            timeline=check_timeline(recordings),
        )
        results = self._options.result_repository
        results.save_table("trennung_inhalt", content_check_table(report.content_checks))
        results.save_table("trennung_zeitachse", timeline_summary_table(report.timeline))
        results.save_figure(
            "zeitachse_soc", plot_recording_timeline(recordings, report.timeline.gaps)
        )
        results.save_data("trennung_inhalt", records_table(report.content_checks))
        results.save_data("zeitachse_luecken", records_table(report.timeline.gaps))
        results.save_data("aufzeichnungen", records_table(recordings))
        return report

    def publish_session_analysis(self, session_id: str) -> SessionReport:
        """Characteristic values, SoC and SoH evaluation of one charging session."""
        measurements = self._options.measurement_repository
        battery = self._options.battery
        session = measurements.load_charging_session(session_id)
        reference_test = measurements.load_reference_cell_test()
        open_circuit_voltage_curve = extract_open_circuit_voltage_curve(reference_test)
        metrics = compute_session_metrics(session, battery)
        phases = detect_phases(session.signals, battery)
        charge = cumulative_charge_ampere_hours(session.signals)
        coulomb_counted = coulomb_counted_state_of_charge(
            session.signals, metrics.capacity_ampere_hours
        )
        report = SessionReport(
            metrics=metrics,
            bms_state_of_health_percent=state_of_health_before(
                measurements.summarize_driving_recordings(), metrics.start_time
            ),
            reference_cell_capacity_ampere_hours=reference_capacity_ampere_hours(reference_test),
        )
        results = self._options.result_repository
        prefix = f"ladung_{session_id}"
        results.save_figure(
            f"{prefix}_verlauf", plot_session_overview(session.signals, phases, coulomb_counted)
        )
        results.save_figure(
            f"{prefix}_soc_linearitaet",
            plot_state_of_charge_linearity(session.signals, charge, coulomb_counted),
        )
        results.save_figure(
            f"{prefix}_spannung_soc",
            plot_voltage_versus_state_of_charge(
                session.signals, phases, coulomb_counted, open_circuit_voltage_curve, battery
            ),
        )
        results.save_table(
            f"{prefix}_kenngroessen",
            session_metrics_table(metrics, battery, report.bms_state_of_health_percent),
        )
        results.save_data(f"{prefix}_kenngroessen", records_table([metrics]))
        results.save_data("ocv_referenzzelle", open_circuit_voltage_curve)
        return report


def summarize_session(session: ChargingSession) -> RecordingSummary:
    state_of_charge = session.signals[STATE_OF_CHARGE].dropna()
    return RecordingSummary(
        kind=RecordingKind.CHARGING,
        recording_id=session.session_id,
        start_time=session.signals.index[0],
        end_time=session.signals.index[-1],
        start_state_of_charge_percent=float(state_of_charge.iloc[0]),
        end_state_of_charge_percent=float(state_of_charge.iloc[-1]),
    )


def state_of_health_before(recordings: list[RecordingSummary], time: pd.Timestamp) -> float:
    """BMS SoH of the last driving recording that ended before `time`; NaN if there is none."""
    earlier = [
        recording
        for recording in recordings
        if recording.kind is RecordingKind.DRIVING and recording.end_time <= time
    ]
    if not earlier:
        return math.nan
    return max(earlier, key=lambda recording: recording.end_time).state_of_health_percent


def records_table(records: Iterable[Any]) -> pd.DataFrame:
    """Flat table of dataclass records; enums are written by value."""
    return pd.DataFrame(
        [
            {key: enum_value(value) for key, value in dataclasses.asdict(record).items()}
            for record in records
        ]
    )


def enum_value(value: object) -> object:
    return value.value if isinstance(value, Enum) else value
