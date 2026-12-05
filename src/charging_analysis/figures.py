"""Figures for the report; each function returns a matplotlib Figure without drawing on screen."""

from __future__ import annotations

import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.dates import DateFormatter
from matplotlib.figure import Figure

from charging_analysis.metrics import SECONDS_PER_HOUR, values_at
from charging_analysis.model import (
    CURRENT,
    STATE_OF_CHARGE,
    TEMPERATURE,
    VOLTAGE,
    BatterySpecification,
    ChargingPhase,
    FloatArray,
    RecordingKind,
    RecordingSummary,
)
from charging_analysis.reference_cell import (
    OCV_DIRECTION,
    OCV_STATE_OF_CHARGE,
    OCV_VOLTAGE,
    StepDirection,
    mean_open_circuit_voltage,
)
from charging_analysis.separation import TimelineGap, TimelineGapKind

# Categorical slots 1-3 of the validated reference palette (all-pairs safe).
SERIES_BLUE = "#257de0"
SERIES_ORANGE = "#f47230"
SERIES_AQUA = "#00b894"
REFERENCE_GRAY = "#8c8c8c"
TEXT_PRIMARY = "#191919"
TEXT_SECONDARY = "#666666"
GRID_GRAY = "#e6e6e6"
PHASE_SHADE = "#f2f2f2"

LINE_WIDTH = 1.6
PAGE_WIDTH_INCHES = 6.3
MILLIOHMS_PER_OHM = 1000.0

PHASE_LABELS = {
    ChargingPhase.PREPARATION: "Vorbereitung",
    ChargingPhase.CONSTANT_POWER: "CP-Phase",
    ChargingPhase.CONSTANT_VOLTAGE: "CV-Phase",
    ChargingPhase.FINISHED: "Ende",
}


def plot_session_overview(
    signals: pd.DataFrame, phases: pd.Series, coulomb_counted_state_of_charge: pd.Series
) -> Figure:
    """Current, voltage, SoC and temperature over time, with the charging phases shaded."""
    figure = Figure(figsize=(PAGE_WIDTH_INCHES, 7.2), layout="constrained")
    axes = figure.subplots(4, 1, sharex=True)
    start = signals.index[0]

    def hours(index: pd.Index) -> FloatArray:
        return np.asarray((pd.DatetimeIndex(index) - start).total_seconds()) / SECONDS_PER_HOUR

    current = signals[CURRENT].dropna()
    voltage = signals[VOLTAGE].dropna()
    state_of_charge = signals[STATE_OF_CHARGE].dropna()
    temperature = signals[TEMPERATURE].dropna()
    axes[0].plot(hours(current.index), current, color=SERIES_BLUE, linewidth=LINE_WIDTH)
    axes[0].set_ylabel("Strom $I$ in A")
    axes[1].plot(hours(voltage.index), voltage, color=SERIES_BLUE, linewidth=LINE_WIDTH)
    axes[1].set_ylabel("Spannung $U$ in V")
    axes[2].plot(
        hours(state_of_charge.index),
        state_of_charge,
        color=SERIES_BLUE,
        linewidth=LINE_WIDTH,
        label="SoC BMS",
    )
    axes[2].plot(
        hours(coulomb_counted_state_of_charge.index),
        coulomb_counted_state_of_charge,
        color=SERIES_ORANGE,
        linewidth=LINE_WIDTH,
        linestyle="--",
        label="SoC Coulomb-Counting",
    )
    axes[2].set_ylabel("SoC in %")
    axes[2].legend(loc="lower right", frameon=False)
    axes[3].plot(hours(temperature.index), temperature, color=SERIES_BLUE, linewidth=LINE_WIDTH)
    axes[3].set_ylabel(r"$T_\mathrm{Batt}$ in °C")
    axes[3].set_xlabel("Zeit seit Messbeginn in h")
    for axis in axes:
        shade_phases(axis, phases, start)
        style_axis(axis)
    label_phases(axes[0], phases, start)
    return figure


def shade_phases(axis: Axes, phases: pd.Series, start: pd.Timestamp) -> None:
    for phase, (begin, end) in phase_intervals_hours(phases, start).items():
        if phase is ChargingPhase.CONSTANT_VOLTAGE:
            axis.axvspan(begin, end, color=PHASE_SHADE, zorder=0)


def label_phases(axis: Axes, phases: pd.Series, start: pd.Timestamp) -> None:
    for phase, (begin, end) in phase_intervals_hours(phases, start).items():
        if phase in (ChargingPhase.CONSTANT_POWER, ChargingPhase.CONSTANT_VOLTAGE):
            axis.text(
                (begin + end) / 2,
                1.02,
                PHASE_LABELS[phase],
                transform=axis.get_xaxis_transform(),
                ha="center",
                va="bottom",
                color=TEXT_SECONDARY,
                fontsize=8,
            )


def phase_intervals_hours(
    phases: pd.Series, start: pd.Timestamp
) -> dict[ChargingPhase, tuple[float, float]]:
    intervals: dict[ChargingPhase, tuple[float, float]] = {}
    for phase in ChargingPhase:
        timestamps = phases.index[phases == phase]
        if len(timestamps) == 0:
            continue
        begin = (timestamps[0] - start).total_seconds() / SECONDS_PER_HOUR
        end = (timestamps[-1] - start).total_seconds() / SECONDS_PER_HOUR
        intervals[phase] = (begin, end)
    return intervals


def plot_state_of_charge_linearity(
    signals: pd.DataFrame, charge: pd.Series, coulomb_counted_state_of_charge: pd.Series
) -> Figure:
    """BMS SoC against charged ampere-hours, and its deviation from Coulomb counting."""
    figure = Figure(figsize=(PAGE_WIDTH_INCHES, 4.6), layout="constrained")
    upper, lower = figure.subplots(2, 1, sharex=True, height_ratios=[2, 1])
    state_of_charge = signals[STATE_OF_CHARGE].dropna()
    charge_at_state_of_charge = values_at(charge, state_of_charge.index).to_numpy()
    upper.plot(
        charge_at_state_of_charge,
        state_of_charge,
        color=SERIES_BLUE,
        linewidth=LINE_WIDTH,
        label="SoC BMS",
    )
    upper.plot(
        charge.to_numpy(),
        coulomb_counted_state_of_charge.to_numpy(),
        color=SERIES_ORANGE,
        linewidth=LINE_WIDTH,
        linestyle="--",
        label="SoC Coulomb-Counting (linear)",
    )
    upper.set_ylabel("SoC in %")
    upper.legend(loc="lower right", frameon=False)
    coulomb_at_state_of_charge = np.interp(
        charge_at_state_of_charge, charge.to_numpy(), coulomb_counted_state_of_charge.to_numpy()
    )
    lower.plot(
        charge_at_state_of_charge,
        state_of_charge.to_numpy() - coulomb_at_state_of_charge,
        color=SERIES_BLUE,
        linewidth=LINE_WIDTH,
    )
    lower.axhline(0, color=REFERENCE_GRAY, linewidth=0.8)
    lower.set_ylabel(r"$\Delta$SoC in %-Pkt.")
    lower.set_xlabel("Geladene Ladungsmenge $Q$ in Ah")
    for axis in (upper, lower):
        style_axis(axis)
    return figure


def plot_voltage_versus_state_of_charge(
    signals: pd.DataFrame,
    phases: pd.Series,
    coulomb_counted_state_of_charge: pd.Series,
    open_circuit_voltage_curve: pd.DataFrame,
    battery: BatterySpecification,
) -> Figure:
    """Mean cell voltage while charging over both SoC scales against the reference OCV.

    The lower panel shows the apparent cell resistance (U - OCV) / I for both SoC scales.
    """
    figure = Figure(figsize=(PAGE_WIDTH_INCHES, 5.2), layout="constrained")
    upper, lower = figure.subplots(2, 1, sharex=True, height_ratios=[2, 1])
    charging = phases.index[phases == ChargingPhase.CONSTANT_POWER]
    cell_voltage = values_at(signals[VOLTAGE], charging).to_numpy() / battery.cells_in_series
    cell_current = signals[CURRENT].loc[charging].to_numpy() / battery.cells_in_parallel
    for direction, label in (
        (StepDirection.CHARGE, "OCV Referenzzelle (Laden)"),
        (StepDirection.DISCHARGE, "OCV Referenzzelle (Entladen)"),
    ):
        branch = open_circuit_voltage_curve[
            open_circuit_voltage_curve[OCV_DIRECTION] == direction.value
        ].sort_values(OCV_STATE_OF_CHARGE)
        upper.plot(
            branch[OCV_STATE_OF_CHARGE],
            branch[OCV_VOLTAGE],
            color=REFERENCE_GRAY,
            linewidth=1.0,
            linestyle="-" if direction is StepDirection.CHARGE else ":",
            label=label,
        )
    scales = (
        (
            values_at(signals[STATE_OF_CHARGE], charging),
            SERIES_BLUE,
            "-",
            "Fahrzeug über SoC (BMS)",
        ),
        (
            coulomb_counted_state_of_charge.loc[charging],
            SERIES_ORANGE,
            "--",
            "Fahrzeug über SoC (Coulomb-Counting)",
        ),
    )
    for state_of_charge, color, line_style, label in scales:
        upper.plot(
            state_of_charge,
            cell_voltage,
            color=color,
            linewidth=LINE_WIDTH,
            linestyle=line_style,
            label=label,
        )
        open_circuit_voltage = mean_open_circuit_voltage(
            open_circuit_voltage_curve, state_of_charge.to_numpy()
        )
        apparent_resistance = (cell_voltage - open_circuit_voltage) / cell_current
        lower.plot(
            state_of_charge,
            apparent_resistance * MILLIOHMS_PER_OHM,
            color=color,
            linewidth=1.0,
            linestyle=line_style,
        )
    upper.set_ylabel("mittlere Zellspannung in V")
    upper.legend(loc="lower right", frameon=False, fontsize=8)
    lower.set_ylabel(r"$(U-U_\mathrm{OCV})/I$" + "\nje Zelle in mΩ")
    lower.set_xlabel("SoC in %")
    lower.set_xlim(0, 100)
    for axis in (upper, lower):
        style_axis(axis)
    return figure


def plot_recording_timeline(
    recordings: list[RecordingSummary], gaps: tuple[TimelineGap, ...]
) -> Figure:
    """SoC at start and end of every recording over the measurement period."""
    figure = Figure(figsize=(PAGE_WIDTH_INCHES, 3.4), layout="constrained")
    axis = figure.subplots()
    style_by_kind = {
        RecordingKind.DRIVING: (REFERENCE_GRAY, "Fahrt (DrivingCycle)"),
        RecordingKind.CHARGING: (SERIES_BLUE, "Ladung (ChargingMode)"),
    }
    labelled: set[str] = set()
    for recording in sorted(recordings, key=lambda item: item.start_time):
        color, label = style_by_kind[recording.kind]
        axis.plot(
            pd.to_datetime([recording.start_time, recording.end_time]).to_numpy(),
            [recording.start_state_of_charge_percent, recording.end_state_of_charge_percent],
            color=color,
            linewidth=LINE_WIDTH if recording.kind is RecordingKind.CHARGING else 1.0,
            label=None if label in labelled else label,
        )
        labelled.add(label)
    style_by_gap = {
        TimelineGapKind.UNRECORDED_CHARGING: (SERIES_ORANGE, "Ladung ohne Aufzeichnung"),
        TimelineGapKind.TRUNCATED_CHARGING_RECORDING: (
            SERIES_AQUA,
            "Ladeaufzeichnung abgeschnitten",
        ),
    }
    for gap in gaps:
        color, label = style_by_gap[gap.kind]
        axis.plot(
            pd.to_datetime([gap.gap_start, gap.gap_end]).to_numpy(),
            [gap.state_of_charge_before_percent, gap.state_of_charge_after_percent],
            color=color,
            linewidth=1.0,
            linestyle="--",
            label=None if label in labelled else label,
        )
        labelled.add(label)
    axis.set_ylabel("SoC in %")
    axis.set_ylim(0, 105)
    axis.legend(loc="lower left", bbox_to_anchor=(0, 1.0), frameon=False, fontsize=8, ncols=2)
    # matplotlib.dates ships without type annotations.
    date_format = DateFormatter("%d.%m.")  # type: ignore[no-untyped-call]
    axis.xaxis.set_major_formatter(date_format)
    style_axis(axis)
    return figure


def style_axis(axis: Axes) -> None:
    axis.grid(True, color=GRID_GRAY, linewidth=0.6)
    axis.set_axisbelow(True)
    for side in ("top", "right"):
        axis.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        axis.spines[side].set_color(TEXT_SECONDARY)
    axis.tick_params(colors=TEXT_SECONDARY, labelcolor=TEXT_PRIMARY, labelsize=8)
    axis.yaxis.label.set_color(TEXT_PRIMARY)
    axis.xaxis.label.set_color(TEXT_PRIMARY)
