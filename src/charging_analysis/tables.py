"""LaTeX tables (booktabs, German decimal comma) for the report."""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Sequence

import numpy as np
import pandas as pd

from charging_analysis.metrics import cell_resistance_from_pack, state_of_health_percent
from charging_analysis.model import BatterySpecification, SessionMetrics
from charging_analysis.separation import SessionContentCheck, TimelineCheck, TimelineGapKind
from charging_analysis.session_comparison import (
    ChargingPowerClass,
    ComparisonSummary,
    SessionComparison,
)


def format_number(value: float, decimals: int) -> str:
    if math.isnan(value):
        return "--"
    return f"{value:.{decimals}f}".replace(".", ",").replace("-", "$-$")


def pair(first: float, first_decimals: int, second: float, second_decimals: int) -> str:
    return f"{format_number(first, first_decimals)} / {format_number(second, second_decimals)}"


def latex_table(header: Sequence[str], rows: Sequence[Sequence[str]], column_format: str) -> str:
    """A tabular environment; the caller wraps it in table and caption."""
    lines = [
        rf"\begin{{tabular}}{{{column_format}}}",
        r"\toprule",
        " & ".join(header) + r" \\",
        r"\midrule",
        *(" & ".join(row) + r" \\" for row in rows),
        r"\bottomrule",
        r"\end{tabular}",
    ]
    return "\n".join(lines) + "\n"


def session_metrics_table(
    metrics: SessionMetrics,
    battery: BatterySpecification,
    bms_state_of_health_percent: float,
) -> str:
    """Characteristic values of one session as quantity / symbol / value / unit rows."""
    cell_resistance = cell_resistance_from_pack(metrics.step_resistance_milliohms, battery)
    rows = [
        ("Ladedauer (Messung)", r"$t_\mathrm{L}$", format_number(metrics.duration_hours, 2), "h"),
        (
            "SoC zu Beginn",
            r"$\mathrm{SoC}_0$",
            format_number(metrics.start_state_of_charge_percent, 1),
            r"\%",
        ),
        (
            "SoC am Ende",
            r"$\mathrm{SoC}_1$",
            format_number(metrics.end_state_of_charge_percent, 1),
            r"\%",
        ),
        (
            "SoC-Hub",
            r"$\Delta\mathrm{SoC}$",
            format_number(metrics.delta_state_of_charge_percent, 1),
            r"\%-Pkt.",
        ),
        (
            "Geladene Ladungsmenge",
            r"$Q_\mathrm{L}$",
            format_number(metrics.charge_ampere_hours, 1),
            "Ah",
        ),
        (
            "Geladene Energie (batterieseitig)",
            r"$E_\mathrm{L}$",
            format_number(metrics.energy_kilowatt_hours, 2),
            "kWh",
        ),
        (
            "Mittlere Ladeleistung",
            r"$\bar{P}_\mathrm{L}$",
            format_number(metrics.mean_charging_power_kilowatts, 2),
            "kW",
        ),
        (
            "Maximaler Ladestrom / C-Rate",
            r"$I_\mathrm{max}$",
            pair(metrics.maximum_current_amperes, 1, metrics.maximum_c_rate_per_hour, 2),
            r"A / h$^{-1}$",
        ),
        (
            "Batterietemperatur min./max.",
            r"$T_\mathrm{Batt}$",
            pair(metrics.minimum_temperature_celsius, 1, metrics.maximum_temperature_celsius, 1),
            r"\textdegree C",
        ),
        (
            "Ladungsanteil CV-Phase",
            r"$Q_\mathrm{CV}/Q_\mathrm{L}$",
            format_number(metrics.constant_voltage_share_of_charge_percent, 1),
            r"\%",
        ),
        (
            "Kapazität (Hub-Methode)",
            r"$C_{\Delta}$",
            format_number(metrics.capacity_ampere_hours, 1),
            "Ah",
        ),
        (
            r"Kapazität (Steigung 20--80\,\% SoC)",
            r"$C_\mathrm{S}$",
            format_number(metrics.capacity_from_slope_ampere_hours, 1),
            "Ah",
        ),
        (
            "Energieinhalt (extrapoliert)",
            r"$E_\mathrm{akt}$",
            format_number(metrics.energy_per_full_charge_kilowatt_hours, 1),
            "kWh",
        ),
        (
            "SoH (Hub-Methode)",
            r"$\mathrm{SoH}_{C}$",
            format_number(metrics.state_of_health_capacity_percent, 1),
            r"\%",
        ),
        (
            "SoH (Steigung)",
            r"$\mathrm{SoH}_\mathrm{S}$",
            format_number(
                state_of_health_percent(
                    metrics.capacity_from_slope_ampere_hours, battery.nominal_capacity_ampere_hours
                ),
                1,
            ),
            r"\%",
        ),
        (
            "SoH laut BMS (Fahrdaten)",
            r"$\mathrm{SoH}_\mathrm{BMS}$",
            format_number(bms_state_of_health_percent, 2),
            r"\%",
        ),
        (
            r"Sprungwiderstand Pack (2\,s)",
            r"$R_\mathrm{2s}$",
            format_number(metrics.step_resistance_milliohms, 1),
            r"m$\Omega$",
        ),
        (
            "Sprungwiderstand je Zelle",
            r"$R_\mathrm{2s,Z}$",
            format_number(cell_resistance, 2),
            r"m$\Omega$",
        ),
        (
            "Größte Abtastlücke",
            r"$\Delta t_\mathrm{max}$",
            format_number(metrics.longest_sampling_gap_seconds, 0),
            "s",
        ),
    ]
    return latex_table(("Kenngröße", "Symbol", "Wert", "Einheit"), rows, "llrl")


def content_check_table(checks: Sequence[SessionContentCheck]) -> str:
    """One row per charging recording with the criteria of the content check."""
    rows = [
        (
            check.session_id,
            ", ".join(str(state) for state in check.observed_charge_states),
            format_number(check.minimum_current_amperes, 1),
            format_number(check.discharged_ampere_hours, 2),
            format_number(check.largest_state_of_charge_drop_percent, 2),
            "ja" if check.reached_end_of_charge else "nein",
            "ja" if check.is_charging_only else "nein",
        )
        for check in checks
    ]
    header = (
        "Nr.",
        "Ladestatus-Codes",
        r"$I_\mathrm{min}$ in A",
        r"$Q_\mathrm{ent}$ in Ah",
        r"max. SoC-Abfall in \%-Pkt.",
        "Ladeende",
        "nur Laden",
    )
    return latex_table(header, rows, "lllrrcc")


def timeline_summary_table(timeline: TimelineCheck) -> str:
    gap_counts = Counter(gap.kind for gap in timeline.gaps)
    rows = [
        ("Ladeaufzeichnungen (ChargingMode)", str(timeline.charging_recordings)),
        (
            "davon exakt am Ende einer Fahrt beginnend",
            str(timeline.charging_recordings_starting_at_driving_end),
        ),
        ("Zeitliche Überlappungen ($>2$\\,s)", str(timeline.overlaps)),
        (
            "SoC- und Zähleranstieg ohne Ladeaufzeichnung (nicht erfasste Ladung)",
            str(gap_counts[TimelineGapKind.UNRECORDED_CHARGING]),
        ),
        (
            "SoC-Anstieg nach Ladeaufzeichnung (Aufzeichnung abgeschnitten)",
            str(gap_counts[TimelineGapKind.TRUNCATED_CHARGING_RECORDING]),
        ),
        (
            "SoC-Anstieg ohne Anstieg des Energiezählers (SoC-Korrektur)",
            str(gap_counts[TimelineGapKind.STATE_OF_CHARGE_CORRECTION]),
        ),
    ]
    return latex_table(("Prüfkriterium", "Anzahl"), rows, "lr")


def comparison_sessions_table(comparisons: Sequence[SessionComparison]) -> str:
    """One row per session with the values that are compared across sessions."""
    rows = [
        (
            item.metrics.session_id,
            pd.Timestamp(item.metrics.start_time).strftime("%d.%m."),
            format_number(item.context.odometer_kilometers, 0),
            pair(
                item.metrics.start_state_of_charge_percent,
                0,
                item.metrics.end_state_of_charge_percent,
                0,
            ),
            format_number(item.metrics.peak_charging_power_kilowatts, 1),
            format_number(item.metrics.start_temperature_celsius, 1),
            format_number(item.metrics.capacity_ampere_hours, 1),
            format_number(item.metrics.capacity_from_slope_ampere_hours, 1),
            format_number(item.capacity_from_reference_curve_ampere_hours, 1),
            format_number(item.state_of_health_from_reference_curve_percent, 1),
            format_number(item.context.bms_state_of_health_percent, 2),
            format_number(item.cell_step_resistance_milliohms, 2),
            "ja" if item.context.recording_is_complete else "nein",
        )
        for item in comparisons
    ]
    header = (
        "Nr.",
        "Datum",
        "km",
        r"$\mathrm{SoC}_{0}$ / $\mathrm{SoC}_{1}$",
        r"$P_\mathrm{max}$",
        r"$T_{0}$",
        r"$C_{\Delta}$",
        r"$C_\mathrm{S}$",
        r"$C_\mathrm{K}$",
        r"$\mathrm{SoH}_\mathrm{K}$",
        r"$\mathrm{SoH}_\mathrm{BMS}$",
        r"$R_\mathrm{2s,Z}$",
        "vollst.",
    )
    return latex_table(header, rows, "llrcrrrrrrrrc")


def power_class_table(comparisons: Sequence[SessionComparison]) -> str:
    """Charging behaviour per peak power class."""
    rows = []
    for power_class in ChargingPowerClass:
        members = [item for item in comparisons if item.power_class is power_class]
        if not members:
            continue
        rows.append(
            (
                power_class.value,
                str(len(members)),
                format_number(
                    float(
                        np.median([item.metrics.peak_charging_power_kilowatts for item in members])
                    ),
                    1,
                ),
                format_number(
                    float(
                        np.mean([item.metrics.mean_charging_power_kilowatts for item in members])
                    ),
                    1,
                ),
                format_number(
                    float(np.max([item.metrics.maximum_c_rate_per_hour for item in members])), 2
                ),
                format_number(
                    float(
                        np.mean(
                            [
                                item.metrics.maximum_temperature_celsius
                                - item.metrics.start_temperature_celsius
                                for item in members
                            ]
                        )
                    ),
                    1,
                ),
                format_number(
                    float(
                        np.mean([item.metrics.start_state_of_charge_percent for item in members])
                    ),
                    0,
                ),
            )
        )
    header = (
        "Klasse",
        r"$n$",
        r"$\tilde{P}_\mathrm{max}$ / kW",
        r"$\bar{P}_\mathrm{L}$ / kW",
        r"C-Rate$_\mathrm{max}$ / h$^{-1}$",
        r"$\overline{\Delta T}$ / K",
        r"$\overline{\mathrm{SoC}}_{0}$ / \%",
    )
    return latex_table(header, rows, "lrrrrrr")


def comparison_summary_table(summary: ComparisonSummary) -> str:
    """Key figures of the comparison as quantity / value / unit rows."""
    rows = [
        ("Ausgewertete Ladevorgänge", str(summary.session_count), ""),
        (
            r"Kapazität $C_\mathrm{K}$ (Mittelwert $\pm$ Std.-Abw.)",
            pair_with_deviation(
                summary.reference_curve_capacity_mean_ampere_hours,
                summary.reference_curve_capacity_standard_deviation_ampere_hours,
                1,
            ),
            "Ah",
        ),
        (
            r"Std.-Abw.\ $C_{\Delta}$ / $C_\mathrm{S}$ zum Vergleich",
            pair(
                summary.hub_capacity_standard_deviation_ampere_hours,
                1,
                summary.slope_capacity_standard_deviation_ampere_hours,
                1,
            ),
            "Ah",
        ),
        (
            r"$\mathrm{SoH}_\mathrm{K}$ (Mittelwert $\pm$ Std.-Abw.)",
            pair_with_deviation(
                summary.state_of_health_mean_percent,
                summary.state_of_health_standard_deviation_percent,
                1,
            ),
            r"\%",
        ),
        (
            r"$\mathrm{SoH}_\mathrm{BMS}$ erste / letzte Fahrt",
            pair(
                summary.bms_state_of_health_first_percent,
                2,
                summary.bms_state_of_health_last_percent,
                2,
            ),
            r"\%",
        ),
        (
            r"Trend $\mathrm{SoH}_\mathrm{K}$ ($\pm$ Standardfehler)",
            pair_with_deviation(
                summary.state_of_health_slope_percent,
                summary.state_of_health_slope_standard_error_percent,
                2,
            ),
            r"\%-Pkt./1000\,km",
        ),
        (
            r"Trend $\mathrm{SoH}_\mathrm{BMS}$",
            format_number(summary.bms_state_of_health_slope_percent, 3),
            r"\%-Pkt./1000\,km",
        ),
        (
            "Kilometerspanne der Ladevorgänge",
            format_number(summary.odometer_span_kilometers, 0),
            "km",
        ),
        (
            r"Nötige Strecke für den Nachweis des BMS-Trends ($2\sigma$)",
            format_number(round(summary.span_to_detect_bms_slope_kilometers, -3), 0),
            "km",
        ),
        (
            r"Aktivierungsenergie $R_\mathrm{2s}$ (Arrhenius)",
            format_number(summary.activation_energy_kilojoules_per_mole, 1),
            "kJ/mol",
        ),
        (
            r"$R_\mathrm{2s,Z}$ bei \SI{25}{\celsius} (Mittelwert $\pm$ Std.-Abw.)",
            pair_with_deviation(
                summary.resistance_at_reference_temperature_mean_milliohms,
                summary.resistance_at_reference_temperature_standard_deviation_milliohms,
                2,
            ),
            r"m$\Omega$",
        ),
        (
            r"Trend $R_\mathrm{2s,Z}$ bei \SI{25}{\celsius} ($\pm$ Standardfehler)",
            pair_with_deviation(
                summary.resistance_slope_milliohms,
                summary.resistance_slope_standard_error_milliohms,
                3,
            ),
            r"m$\Omega$/1000\,km",
        ),
        (
            rf"Zählerzuwachs / integrierte Energie ({summary.complete_recording_count} "
            r"vollst.\ Ladungen)",
            pair_with_deviation(
                summary.counter_to_integrated_energy_ratio_mean,
                summary.counter_to_integrated_energy_ratio_standard_deviation,
                3,
            ),
            "",
        ),
        (
            "Anteil der Aufzeichnungen am Zählerzuwachs (mit abgeschn. Teilen)",
            format_number(summary.recorded_share_of_counter_rise_percent, 0),
            r"\%",
        ),
        (
            "SoC-Änderung vom Ladeende bis zur nächsten Fahrt",
            format_number(summary.mean_state_of_charge_change_until_next_drive_percent, 2),
            r"\%-Pkt.",
        ),
        (
            r"Standzeit nach Vollladung (Median)",
            format_number(summary.median_parking_hours_after_full_charge, 1),
            "h",
        ),
        (
            r"Zeitanteil Standzeit nach Vollladung",
            format_number(summary.share_of_period_parked_after_full_charge_percent, 0),
            r"\%",
        ),
    ]
    # A fixed-width first column wraps the long labels instead of widening the table.
    return latex_table(("Kenngröße", "Wert", "Einheit"), rows, r"p{0.55\textwidth}rl")


def pair_with_deviation(value: float, deviation: float, decimals: int) -> str:
    return rf"{format_number(value, decimals)} $\pm$ {format_number(deviation, decimals)}"
