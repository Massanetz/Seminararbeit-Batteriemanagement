"""Pure calculations across charging sessions: capacity on a common SoC scale,
context from the driving data, charging power classes and trends."""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Sequence
from dataclasses import dataclass
from enum import Enum

import numpy as np
import pandas as pd

from charging_analysis.metrics import (
    PERCENT,
    cell_resistance_from_pack,
    charge_over_state_of_charge,
    integrate_charge_ampere_hours,
    state_of_health_percent,
)
from charging_analysis.model import (
    STATE_OF_CHARGE,
    BatterySpecification,
    ChargingSession,
    FloatArray,
    RecordingKind,
    RecordingSummary,
    SessionMetrics,
)
from charging_analysis.separation import MINIMUM_UNRECORDED_CHARGE_RISE_PERCENT

KELVIN_AT_ZERO_CELSIUS = 273.15
REFERENCE_TEMPERATURE_CELSIUS = 25.0
MINIMUM_TREND_SAMPLES = 3
MINIMUM_REFERENCE_DELTA_PERCENT = 1.0
# Peak charging power at the battery terminals clusters at about 9.5 kW, 13.6 kW
# and 19 kW; the bounds lie in the empty ranges between the clusters.
MEDIUM_POWER_LOWER_BOUND_KILOWATTS = 11.0
HIGH_POWER_LOWER_BOUND_KILOWATTS = 16.0
# Two standard errors: a slope this large differs from zero at about 95 %.
DETECTION_STANDARD_ERRORS = 2.0
# The standard error of a fitted slope falls with span**1.5 when the sessions
# keep their density along the span.
SLOPE_ERROR_SPAN_EXPONENT = 1.5
# Slopes over the odometer are reported per 1000 km.
TREND_DISTANCE_KILOMETERS = 1000.0
GAS_CONSTANT_JOULES_PER_MOLE_KELVIN = 8.314
JOULES_PER_KILOJOULE = 1000.0
FULL_CHARGE_PERCENT = 99.0


class ChargingPowerClass(Enum):
    """Peak charging power class at the battery terminals."""

    LOW = "ca. 9,5 kW"
    MEDIUM = "ca. 13,6 kW"
    HIGH = "ca. 19 kW"


@dataclass(frozen=True)
class ReferenceChargeCurve:
    """Charge over BMS SoC of one nearly full charging session.

    The BMS SoC is not proportional to the charge. Assuming every session
    follows the same SoC characteristic, the curve converts the SoC change of
    any session into the charge the reference session needed for it.
    """

    session_id: str
    charge_by_state_of_charge: pd.Series
    capacity_ampere_hours: float


@dataclass(frozen=True)
class SessionContext:
    """Values of a charging session taken from the driving recordings around it.

    The counter energy is the rise of the BMS charge energy counter (signal
    4805) from the drive before to the drive after the session. The SoC change
    and the parking time run from the end of the recording to the next drive.
    Values are NaN when the neighbouring drive is missing.
    """

    session_id: str
    odometer_kilometers: float
    bms_state_of_health_percent: float
    counter_energy_kilowatt_hours: float
    state_of_charge_change_until_next_drive_percent: float
    parking_hours_until_next_drive: float

    @property
    def recording_is_complete(self) -> bool:
        """False when the SoC rose after the recording ended, i.e. charging went on unrecorded."""
        return (
            self.state_of_charge_change_until_next_drive_percent
            < MINIMUM_UNRECORDED_CHARGE_RISE_PERCENT
        )


@dataclass(frozen=True)
class SessionComparison:
    """Characteristic values of one session on scales comparable across sessions."""

    metrics: SessionMetrics
    context: SessionContext
    power_class: ChargingPowerClass
    capacity_from_reference_curve_ampere_hours: float
    state_of_health_from_reference_curve_percent: float
    cell_step_resistance_milliohms: float
    cell_step_resistance_at_reference_temperature_milliohms: float


@dataclass(frozen=True)
class LinearTrend:
    """Least-squares line: dependent = intercept + slope * independent, with the
    standard error of the slope."""

    slope: float
    intercept: float
    slope_standard_error: float
    residual_standard_deviation: float
    sample_count: int

    def value_at(self, independent_values: FloatArray) -> FloatArray:
        return self.intercept + self.slope * independent_values

    @property
    def detectable_slope(self) -> float:
        return DETECTION_STANDARD_ERRORS * self.slope_standard_error


@dataclass(frozen=True)
class SessionComparisonResult:
    """All sessions on comparable scales plus the trends and fits across them.

    The resistance temperature fit relates ln of the cell step resistance in
    milliohms to 1 / T in 1/K; the trends run over the odometer in km.
    """

    sessions: tuple[SessionComparison, ...]
    reference_session_id: str
    state_of_health_trend_per_kilometer: LinearTrend
    bms_state_of_health_trend_per_kilometer: LinearTrend
    resistance_temperature_fit: LinearTrend
    resistance_trend_per_kilometer: LinearTrend
    odometer_span_kilometers: float


def compare_sessions(
    sessions: Sequence[ChargingSession],
    metrics: Sequence[SessionMetrics],
    recordings: Sequence[RecordingSummary],
    reference_session_id: str,
    battery: BatterySpecification,
) -> SessionComparisonResult:
    """Put every session on the reference SoC characteristic and fit the trends.

    `metrics` are matched to `sessions` by session id; `recordings` must
    contain the driving recordings with their BMS counters.
    """
    metrics_by_id = {item.session_id: item for item in metrics}
    session_by_id = {session.session_id: session for session in sessions}
    if reference_session_id not in session_by_id:
        raise ValueError(f"reference session {reference_session_id} is not among the sessions")
    reference = build_reference_charge_curve(
        session_by_id[reference_session_id],
        metrics_by_id[reference_session_id].capacity_ampere_hours,
    )
    cell_resistances = np.array(
        [cell_resistance_from_pack(item.step_resistance_milliohms, battery) for item in metrics]
    )
    temperatures = np.array([item.start_temperature_celsius for item in metrics])
    resistance_temperature_fit = fit_arrhenius(temperatures, cell_resistances)
    comparisons = tuple(
        compare_session(session, metrics_by_id[session.session_id], recordings, reference, battery)
        for session in sessions
    )
    comparisons = tuple(
        with_resistance_at_reference_temperature(comparison, resistance_temperature_fit)
        for comparison in comparisons
    )
    odometer = np.array([item.context.odometer_kilometers for item in comparisons])
    drives = [item for item in recordings if item.kind is RecordingKind.DRIVING]
    return SessionComparisonResult(
        sessions=comparisons,
        reference_session_id=reference_session_id,
        state_of_health_trend_per_kilometer=fit_linear_trend(
            odometer,
            np.array([item.state_of_health_from_reference_curve_percent for item in comparisons]),
        ),
        bms_state_of_health_trend_per_kilometer=fit_linear_trend(
            np.array([item.start_odometer_kilometers for item in drives]),
            np.array([item.state_of_health_percent for item in drives]),
        ),
        resistance_temperature_fit=resistance_temperature_fit,
        resistance_trend_per_kilometer=fit_linear_trend(
            odometer,
            np.array(
                [
                    item.cell_step_resistance_at_reference_temperature_milliohms
                    for item in comparisons
                ]
            ),
        ),
        odometer_span_kilometers=float(np.nanmax(odometer) - np.nanmin(odometer)),
    )


def compare_session(
    session: ChargingSession,
    metrics: SessionMetrics,
    recordings: Sequence[RecordingSummary],
    reference: ReferenceChargeCurve,
    battery: BatterySpecification,
) -> SessionComparison:
    """Comparison values of one session; the temperature-corrected resistance is NaN
    until with_resistance_at_reference_temperature fills it."""
    capacity = capacity_from_reference_curve_ampere_hours(session.signals, reference)
    return SessionComparison(
        metrics=metrics,
        context=session_context(metrics, recordings),
        power_class=classify_charging_power(metrics.peak_charging_power_kilowatts),
        capacity_from_reference_curve_ampere_hours=capacity,
        state_of_health_from_reference_curve_percent=state_of_health_percent(
            capacity, battery.nominal_capacity_ampere_hours
        ),
        cell_step_resistance_milliohms=cell_resistance_from_pack(
            metrics.step_resistance_milliohms, battery
        ),
        cell_step_resistance_at_reference_temperature_milliohms=math.nan,
    )


def with_resistance_at_reference_temperature(
    comparison: SessionComparison, resistance_temperature_fit: LinearTrend
) -> SessionComparison:
    return dataclasses.replace(
        comparison,
        cell_step_resistance_at_reference_temperature_milliohms=resistance_at_reference_temperature(
            comparison.cell_step_resistance_milliohms,
            comparison.metrics.start_temperature_celsius,
            resistance_temperature_fit,
        ),
    )


def build_reference_charge_curve(
    session: ChargingSession, capacity_ampere_hours: float
) -> ReferenceChargeCurve:
    return ReferenceChargeCurve(
        session_id=session.session_id,
        charge_by_state_of_charge=charge_over_state_of_charge(session.signals),
        capacity_ampere_hours=capacity_ampere_hours,
    )


def capacity_from_reference_curve_ampere_hours(
    signals: pd.DataFrame, reference: ReferenceChargeCurve
) -> float:
    """Capacity of a session relative to the reference session over the same SoC range.

    The ratio of the charged ampere-hours to the charge the reference session
    needed between the same start and end SoC scales the reference capacity.
    NaN when the SoC range lies outside the reference curve or is shorter
    than one percent point.
    """
    state_of_charge = signals[STATE_OF_CHARGE].dropna()
    start = float(state_of_charge.iloc[0])
    end = float(state_of_charge.iloc[-1])
    curve = reference.charge_by_state_of_charge
    lowest, highest = float(curve.index[0]), float(curve.index[-1])
    if end - start < MINIMUM_REFERENCE_DELTA_PERCENT or start < lowest or end > highest:
        return math.nan
    reference_charge = float(
        np.interp(end, curve.index.to_numpy(), curve.to_numpy())
        - np.interp(start, curve.index.to_numpy(), curve.to_numpy())
    )
    if reference_charge <= 0:
        return math.nan
    return (
        integrate_charge_ampere_hours(signals) / reference_charge * reference.capacity_ampere_hours
    )


def session_context(
    metrics: SessionMetrics, recordings: Sequence[RecordingSummary]
) -> SessionContext:
    end_time = metrics.start_time + pd.Timedelta(hours=metrics.duration_hours)
    before = driving_before(recordings, metrics.start_time)
    after = driving_after(recordings, metrics.start_time)
    if before is None or after is None:
        counter_energy = math.nan
        state_of_charge_change = math.nan
        parking_hours = math.nan
    else:
        counter_energy = (
            after.start_charge_total_kilowatt_hours - before.end_charge_total_kilowatt_hours
        )
        state_of_charge_change = (
            after.start_state_of_charge_percent - metrics.end_state_of_charge_percent
        )
        parking_hours = (after.start_time - end_time).total_seconds() / 3600.0
    return SessionContext(
        session_id=metrics.session_id,
        odometer_kilometers=math.nan if before is None else before.end_odometer_kilometers,
        bms_state_of_health_percent=math.nan if before is None else before.state_of_health_percent,
        counter_energy_kilowatt_hours=counter_energy,
        state_of_charge_change_until_next_drive_percent=state_of_charge_change,
        parking_hours_until_next_drive=parking_hours,
    )


def driving_before(
    recordings: Sequence[RecordingSummary], time: pd.Timestamp
) -> RecordingSummary | None:
    """The last driving recording that ended at or before `time`."""
    earlier = [
        recording
        for recording in recordings
        if recording.kind is RecordingKind.DRIVING and recording.end_time <= time
    ]
    return max(earlier, key=lambda recording: recording.end_time, default=None)


def driving_after(
    recordings: Sequence[RecordingSummary], time: pd.Timestamp
) -> RecordingSummary | None:
    """The first driving recording that started after `time`."""
    later = [
        recording
        for recording in recordings
        if recording.kind is RecordingKind.DRIVING and recording.start_time > time
    ]
    return min(later, key=lambda recording: recording.start_time, default=None)


def state_of_health_before(recordings: Sequence[RecordingSummary], time: pd.Timestamp) -> float:
    """BMS SoH of the last driving recording that ended before `time`; NaN if there is none."""
    before = driving_before(recordings, time)
    return math.nan if before is None else before.state_of_health_percent


def classify_charging_power(peak_kilowatts: float) -> ChargingPowerClass:
    if peak_kilowatts >= HIGH_POWER_LOWER_BOUND_KILOWATTS:
        return ChargingPowerClass.HIGH
    if peak_kilowatts >= MEDIUM_POWER_LOWER_BOUND_KILOWATTS:
        return ChargingPowerClass.MEDIUM
    return ChargingPowerClass.LOW


def fit_linear_trend(independent_values: FloatArray, dependent_values: FloatArray) -> LinearTrend:
    """Least-squares line through the pairs where both values are finite.

    All fields are NaN below three pairs or when all independent values are
    equal, where no slope or standard error exists.
    """
    is_finite = np.isfinite(independent_values) & np.isfinite(dependent_values)
    independent = independent_values[is_finite]
    dependent = dependent_values[is_finite]
    sample_count = int(is_finite.sum())
    undefined = LinearTrend(math.nan, math.nan, math.nan, math.nan, sample_count)
    if sample_count < MINIMUM_TREND_SAMPLES:
        return undefined
    independent_deviation = independent - independent.mean()
    sum_of_squares = float(np.sum(independent_deviation**2))
    if sum_of_squares == 0:
        return undefined
    slope = float(np.sum(independent_deviation * (dependent - dependent.mean()))) / sum_of_squares
    intercept = float(dependent.mean()) - slope * float(independent.mean())
    residuals = dependent - (intercept + slope * independent)
    residual_variance = float(np.sum(residuals**2)) / (sample_count - 2)
    return LinearTrend(
        slope=slope,
        intercept=intercept,
        slope_standard_error=math.sqrt(residual_variance / sum_of_squares),
        residual_standard_deviation=math.sqrt(residual_variance),
        sample_count=sample_count,
    )


def fit_arrhenius(temperatures_celsius: FloatArray, resistances: FloatArray) -> LinearTrend:
    """Line ln(R) = intercept + slope / T with T in kelvin.

    The slope is the activation temperature E_A / k_B; non-positive
    resistances are left out.
    """
    is_positive = resistances > 0
    return fit_linear_trend(
        1.0 / (temperatures_celsius[is_positive] + KELVIN_AT_ZERO_CELSIUS),
        np.log(resistances[is_positive]),
    )


def resistance_at_reference_temperature(
    resistance: float, temperature_celsius: float, resistance_temperature_fit: LinearTrend
) -> float:
    """Resistance moved from its measuring temperature to 25 °C along the Arrhenius fit."""
    activation_temperature_kelvin = resistance_temperature_fit.slope
    return resistance * math.exp(
        activation_temperature_kelvin
        * (
            1.0 / (REFERENCE_TEMPERATURE_CELSIUS + KELVIN_AT_ZERO_CELSIUS)
            - 1.0 / (temperature_celsius + KELVIN_AT_ZERO_CELSIUS)
        )
    )


def span_to_detect_slope(trend: LinearTrend, current_span: float, target_slope: float) -> float:
    """Span over which a slope of `target_slope` would differ from zero at about 95 %,
    if further sessions arrive at the same density and scatter."""
    if trend.detectable_slope <= 0 or target_slope == 0:
        return math.nan
    return current_span * math.pow(
        trend.detectable_slope / abs(target_slope), 1.0 / SLOPE_ERROR_SPAN_EXPONENT
    )


def mean_or_nan(values: FloatArray) -> float:
    return float(values.mean()) if values.size else math.nan


def median_or_nan(values: FloatArray) -> float:
    return float(np.median(values)) if values.size else math.nan


def mean_and_standard_deviation(values: FloatArray) -> tuple[float, float]:
    finite = values[np.isfinite(values)]
    if finite.size < 2:
        return math.nan, math.nan
    return float(finite.mean()), float(finite.std(ddof=1))


def counter_to_integrated_energy_ratios(comparisons: Sequence[SessionComparison]) -> FloatArray:
    """Ratio of the BMS energy counter rise to the integrated energy, complete recordings only."""
    return np.array(
        [
            item.context.counter_energy_kilowatt_hours / item.metrics.energy_kilowatt_hours
            for item in comparisons
            if item.context.recording_is_complete
        ]
    )


def share_of_charged_energy_recorded_percent(
    comparisons: Sequence[SessionComparison], counter_rise_kilowatt_hours: float
) -> float:
    """Share of the counter rise over the whole period that the recorded sessions explain;
    NaN when the counter did not rise."""
    if counter_rise_kilowatt_hours <= 0:
        return math.nan
    recorded = sum(
        item.context.counter_energy_kilowatt_hours
        for item in comparisons
        if math.isfinite(item.context.counter_energy_kilowatt_hours)
    )
    return recorded / counter_rise_kilowatt_hours * PERCENT


@dataclass(frozen=True)
class ComparisonSummary:
    """Key figures of the comparison of all sessions; slopes are per 1000 km."""

    session_count: int
    reference_curve_capacity_mean_ampere_hours: float
    reference_curve_capacity_standard_deviation_ampere_hours: float
    hub_capacity_standard_deviation_ampere_hours: float
    slope_capacity_standard_deviation_ampere_hours: float
    state_of_health_mean_percent: float
    state_of_health_standard_deviation_percent: float
    bms_state_of_health_first_percent: float
    bms_state_of_health_last_percent: float
    state_of_health_slope_percent: float
    state_of_health_slope_standard_error_percent: float
    bms_state_of_health_slope_percent: float
    odometer_span_kilometers: float
    span_to_detect_bms_slope_kilometers: float
    activation_energy_kilojoules_per_mole: float
    resistance_at_reference_temperature_mean_milliohms: float
    resistance_at_reference_temperature_standard_deviation_milliohms: float
    resistance_slope_milliohms: float
    resistance_slope_standard_error_milliohms: float
    counter_to_integrated_energy_ratio_mean: float
    counter_to_integrated_energy_ratio_standard_deviation: float
    complete_recording_count: int
    recorded_share_of_counter_rise_percent: float
    mean_state_of_charge_change_until_next_drive_percent: float
    median_parking_hours_after_full_charge: float
    share_of_period_parked_after_full_charge_percent: float


def summarize_comparison(
    result: SessionComparisonResult, recordings: Sequence[RecordingSummary]
) -> ComparisonSummary:
    sessions = result.sessions
    drives = sorted(
        (item for item in recordings if item.kind is RecordingKind.DRIVING),
        key=lambda item: item.start_time,
    )
    if not drives:
        raise ValueError("the comparison needs at least one driving recording")
    capacity_mean, capacity_deviation = mean_and_standard_deviation(
        np.array([item.capacity_from_reference_curve_ampere_hours for item in sessions])
    )
    health_mean, health_deviation = mean_and_standard_deviation(
        np.array([item.state_of_health_from_reference_curve_percent for item in sessions])
    )
    resistance_mean, resistance_deviation = mean_and_standard_deviation(
        np.array(
            [item.cell_step_resistance_at_reference_temperature_milliohms for item in sessions]
        )
    )
    ratios = counter_to_integrated_energy_ratios(sessions)
    ratio_mean, ratio_deviation = mean_and_standard_deviation(ratios)
    complete = [item for item in sessions if item.context.recording_is_complete]
    full_charges = [
        item
        for item in sessions
        if item.metrics.end_state_of_charge_percent >= FULL_CHARGE_PERCENT
        and math.isfinite(item.context.parking_hours_until_next_drive)
    ]
    parking_after_full_charge = np.array(
        [item.context.parking_hours_until_next_drive for item in full_charges]
    )
    period_hours = (drives[-1].end_time - drives[0].start_time).total_seconds() / 3600.0
    counter_rise = (
        drives[-1].end_charge_total_kilowatt_hours - drives[0].start_charge_total_kilowatt_hours
    )
    state_of_health_trend = result.state_of_health_trend_per_kilometer
    bms_trend = result.bms_state_of_health_trend_per_kilometer
    resistance_trend = result.resistance_trend_per_kilometer
    return ComparisonSummary(
        session_count=len(sessions),
        reference_curve_capacity_mean_ampere_hours=capacity_mean,
        reference_curve_capacity_standard_deviation_ampere_hours=capacity_deviation,
        hub_capacity_standard_deviation_ampere_hours=mean_and_standard_deviation(
            np.array([item.metrics.capacity_ampere_hours for item in sessions])
        )[1],
        slope_capacity_standard_deviation_ampere_hours=mean_and_standard_deviation(
            np.array([item.metrics.capacity_from_slope_ampere_hours for item in sessions])
        )[1],
        state_of_health_mean_percent=health_mean,
        state_of_health_standard_deviation_percent=health_deviation,
        bms_state_of_health_first_percent=drives[0].state_of_health_percent,
        bms_state_of_health_last_percent=drives[-1].state_of_health_percent,
        state_of_health_slope_percent=state_of_health_trend.slope * TREND_DISTANCE_KILOMETERS,
        state_of_health_slope_standard_error_percent=state_of_health_trend.slope_standard_error
        * TREND_DISTANCE_KILOMETERS,
        bms_state_of_health_slope_percent=bms_trend.slope * TREND_DISTANCE_KILOMETERS,
        odometer_span_kilometers=result.odometer_span_kilometers,
        span_to_detect_bms_slope_kilometers=span_to_detect_slope(
            state_of_health_trend, result.odometer_span_kilometers, bms_trend.slope
        ),
        activation_energy_kilojoules_per_mole=result.resistance_temperature_fit.slope
        * GAS_CONSTANT_JOULES_PER_MOLE_KELVIN
        / JOULES_PER_KILOJOULE,
        resistance_at_reference_temperature_mean_milliohms=resistance_mean,
        resistance_at_reference_temperature_standard_deviation_milliohms=resistance_deviation,
        resistance_slope_milliohms=resistance_trend.slope * TREND_DISTANCE_KILOMETERS,
        resistance_slope_standard_error_milliohms=resistance_trend.slope_standard_error
        * TREND_DISTANCE_KILOMETERS,
        counter_to_integrated_energy_ratio_mean=ratio_mean,
        counter_to_integrated_energy_ratio_standard_deviation=ratio_deviation,
        complete_recording_count=len(complete),
        recorded_share_of_counter_rise_percent=share_of_charged_energy_recorded_percent(
            sessions, counter_rise
        ),
        mean_state_of_charge_change_until_next_drive_percent=mean_or_nan(
            np.array(
                [item.context.state_of_charge_change_until_next_drive_percent for item in complete]
            )
        ),
        median_parking_hours_after_full_charge=median_or_nan(parking_after_full_charge),
        share_of_period_parked_after_full_charge_percent=(
            float(parking_after_full_charge.sum()) / period_hours * PERCENT
            if period_hours > 0
            else math.nan
        ),
    )
