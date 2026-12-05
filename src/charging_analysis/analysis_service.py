"""Orchestrates the evaluation of the charging recordings."""

from __future__ import annotations

import dataclasses
from collections.abc import Iterable
from dataclasses import dataclass
from enum import Enum
from typing import Any

import pandas as pd

from charging_analysis.figures import (
    plot_capacity_methods,
    plot_charging_behaviour,
    plot_recording_timeline,
    plot_session_overview,
    plot_state_of_charge_linearity,
    plot_state_of_health_over_odometer,
    plot_step_resistance,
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
from charging_analysis.session_comparison import (
    ComparisonSummary,
    SessionComparison,
    compare_sessions,
    state_of_health_before,
    summarize_comparison,
)
from charging_analysis.tables import (
    comparison_sessions_table,
    comparison_summary_table,
    content_check_table,
    power_class_table,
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
class ComparisonReport:
    summary: ComparisonSummary
    reference_session_id: str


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

    def publish_session_comparison(self, reference_session_id: str) -> ComparisonReport:
        """All sessions on a common SoC scale: capacity, SoH and resistance trends,
        charging behaviour and the cross-check with the BMS energy counter."""
        measurements = self._options.measurement_repository
        battery = self._options.battery
        sessions = [
            measurements.load_charging_session(session_id)
            for session_id in measurements.list_charging_session_ids()
        ]
        recordings = measurements.summarize_driving_recordings()
        metrics = [compute_session_metrics(session, battery) for session in sessions]
        comparison = compare_sessions(sessions, metrics, recordings, reference_session_id, battery)
        summary = summarize_comparison(comparison, recordings)
        results = self._options.result_repository
        results.save_figure(
            "alle_kapazitaet_methoden", plot_capacity_methods(comparison.sessions, battery)
        )
        results.save_figure(
            "alle_soh_verlauf", plot_state_of_health_over_odometer(comparison, recordings)
        )
        results.save_figure("alle_widerstand", plot_step_resistance(comparison))
        results.save_figure("alle_ladeverhalten", plot_charging_behaviour(comparison.sessions))
        results.save_table("alle_kenngroessen", comparison_sessions_table(comparison.sessions))
        results.save_table("alle_leistungsklassen", power_class_table(comparison.sessions))
        results.save_table("alle_zusammenfassung", comparison_summary_table(summary))
        results.save_data("alle_ladungen", comparison_records_table(comparison.sessions))
        results.save_data("alle_zusammenfassung", records_table([summary]))
        return ComparisonReport(summary=summary, reference_session_id=reference_session_id)


def comparison_records_table(comparisons: Iterable[SessionComparison]) -> pd.DataFrame:
    """Flat table of the comparison: metrics, context and comparison values side by side."""
    return pd.DataFrame(
        [
            {
                **dataclasses.asdict(item.metrics),
                **dataclasses.asdict(item.context),
                "recording_is_complete": item.context.recording_is_complete,
                "power_class": item.power_class.value,
                "capacity_from_reference_curve_ampere_hours": (
                    item.capacity_from_reference_curve_ampere_hours
                ),
                "state_of_health_from_reference_curve_percent": (
                    item.state_of_health_from_reference_curve_percent
                ),
                "cell_step_resistance_milliohms": item.cell_step_resistance_milliohms,
                "cell_step_resistance_at_reference_temperature_milliohms": (
                    item.cell_step_resistance_at_reference_temperature_milliohms
                ),
            }
            for item in comparisons
        ]
    )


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
