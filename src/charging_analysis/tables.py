"""LaTeX tables (booktabs, German decimal comma) for the report."""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Sequence

from charging_analysis.metrics import cell_resistance_from_pack, state_of_health_percent
from charging_analysis.model import BatterySpecification, SessionMetrics
from charging_analysis.separation import SessionContentCheck, TimelineCheck, TimelineGapKind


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
            "SoC-Anstieg ohne Ladeaufzeichnung (nicht erfasste Ladung)",
            str(gap_counts[TimelineGapKind.UNRECORDED_CHARGING]),
        ),
        (
            "SoC-Anstieg nach Ladeaufzeichnung (Aufzeichnung abgeschnitten)",
            str(gap_counts[TimelineGapKind.TRUNCATED_CHARGING_RECORDING]),
        ),
    ]
    return latex_table(("Prüfkriterium", "Anzahl"), rows, "lr")
