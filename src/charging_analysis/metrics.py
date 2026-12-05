"""Pure calculations of characteristic values (SoC, SoH, energy) of a charging session."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

from charging_analysis.model import (
    CHARGE_STATE,
    CURRENT,
    STATE_OF_CHARGE,
    TEMPERATURE,
    VOLTAGE,
    BatterySpecification,
    ChargeState,
    ChargingPhase,
    ChargingSession,
    FloatArray,
    SessionMetrics,
)

SECONDS_PER_HOUR = 3600.0
WATTS_PER_KILOWATT = 1000.0
MILLIOHMS_PER_OHM = 1000.0
PERCENT = 100.0

ACTIVE_CHARGING_CURRENT_AMPERES = 3.0
# The charger holds the pack at about 4.17 V per cell in the constant voltage phase.
CONSTANT_VOLTAGE_MINIMUM_CELL_VOLTS = 4.15
CONSTANT_VOLTAGE_TOLERANCE_VOLTS = 1.5
# Voltage and current are not sampled synchronously: in the first sample after
# the current step the voltage has often not responded yet. The step response
# is therefore read a fixed delay after the step.
STEP_RESPONSE_DELAY_SECONDS = 2.0
# Samples further away from the step or from the response time would add
# relaxation to the voltage difference.
MAXIMUM_STEP_SAMPLE_OFFSET_SECONDS = 3.0
# Some sessions start with a current spike that collapses again; only a step
# after which the current stays active counts as charge start.
SUSTAINED_STEP_SAMPLES = 10
PEAK_POWER_PERCENTILE = 95.0
# The BMS SoC is compressed near 100 % (constant voltage phase), so a slope
# estimate uses a window in which SoC and charge are nearly proportional.
SLOPE_WINDOW_LOWER_PERCENT = 20.0
SLOPE_WINDOW_UPPER_PERCENT = 80.0
MINIMUM_SLOPE_WINDOW_COVERAGE_PERCENT = 20.0


def compute_session_metrics(
    session: ChargingSession, battery: BatterySpecification
) -> SessionMetrics:
    """Characteristic values of one session; capacity and SoH can be NaN (see
    extrapolate_to_full_state_of_charge) and the step resistance can be NaN
    (see estimate_step_resistance_ohms)."""
    signals = session.signals
    state_of_charge = signals[STATE_OF_CHARGE].dropna()
    temperature = signals[TEMPERATURE].dropna()
    current = signals[CURRENT].dropna()
    start_state_of_charge = float(state_of_charge.iloc[0])
    end_state_of_charge = float(state_of_charge.iloc[-1])
    delta_state_of_charge = end_state_of_charge - start_state_of_charge
    charge = integrate_charge_ampere_hours(signals)
    energy = integrate_energy_kilowatt_hours(signals)
    capacity = extrapolate_to_full_state_of_charge(charge, delta_state_of_charge)
    pack_resistance = estimate_step_resistance_ohms(signals)
    return SessionMetrics(
        session_id=session.session_id,
        start_time=signals.index[0],
        duration_hours=duration_hours(signals.index),
        start_state_of_charge_percent=start_state_of_charge,
        end_state_of_charge_percent=end_state_of_charge,
        delta_state_of_charge_percent=delta_state_of_charge,
        charge_ampere_hours=charge,
        energy_kilowatt_hours=energy,
        mean_charging_power_kilowatts=mean_active_charging_power_kilowatts(signals),
        peak_charging_power_kilowatts=peak_charging_power_kilowatts(signals),
        maximum_current_amperes=float(current.max()),
        maximum_c_rate_per_hour=float(current.max()) / battery.nominal_capacity_ampere_hours,
        start_temperature_celsius=float(temperature.iloc[0]),
        minimum_temperature_celsius=float(temperature.min()),
        maximum_temperature_celsius=float(temperature.max()),
        maximum_voltage_volts=float(signals[VOLTAGE].max()),
        constant_voltage_share_of_charge_percent=constant_voltage_share_of_charge_percent(
            signals, battery
        ),
        capacity_ampere_hours=capacity,
        capacity_from_slope_ampere_hours=estimate_capacity_from_slope_ampere_hours(signals),
        energy_per_full_charge_kilowatt_hours=extrapolate_to_full_state_of_charge(
            energy, delta_state_of_charge
        ),
        state_of_health_capacity_percent=state_of_health_percent(
            capacity, battery.nominal_capacity_ampere_hours
        ),
        step_resistance_milliohms=pack_resistance * MILLIOHMS_PER_OHM,
        longest_sampling_gap_seconds=longest_sampling_gap_seconds(current.index),
        reached_end_of_charge=reached_end_of_charge(signals),
    )


def seconds_since_start(timestamps: pd.Index) -> FloatArray:
    """Elapsed seconds of each timestamp relative to the first one."""
    datetime_index = pd.DatetimeIndex(timestamps)
    return np.asarray((datetime_index - datetime_index[0]).total_seconds(), dtype=float)


def values_at(series: pd.Series, timestamps: pd.Index) -> pd.Series:
    """Series values at other timestamps, interpolated linearly in time."""
    combined = series.reindex(series.index.union(timestamps))
    return combined.interpolate(method="time", limit_direction="both").loc[timestamps]


def duration_hours(timestamps: pd.Index) -> float:
    return float(seconds_since_start(timestamps)[-1]) / SECONDS_PER_HOUR


def longest_sampling_gap_seconds(timestamps: pd.Index) -> float:
    if len(timestamps) < 2:
        return math.nan
    return float(np.diff(seconds_since_start(timestamps)).max())


def cumulative_charge_ampere_hours(signals: pd.DataFrame) -> pd.Series:
    """Charge fed into the battery since the session start (trapezoidal rule)."""
    current = signals[CURRENT].dropna()
    elapsed_seconds = seconds_since_start(current.index)
    increments = np.diff(elapsed_seconds) * (current.to_numpy()[1:] + current.to_numpy()[:-1]) / 2
    cumulative = np.concatenate(([0.0], np.cumsum(increments))) / SECONDS_PER_HOUR
    return pd.Series(cumulative, index=current.index, name="charge_ampere_hours")


def integrate_charge_ampere_hours(signals: pd.DataFrame) -> float:
    return float(cumulative_charge_ampere_hours(signals).iloc[-1])


def charging_power_watts(signals: pd.DataFrame) -> pd.Series:
    """Battery-side power at every current sample; voltage is interpolated in time."""
    voltage = signals[VOLTAGE].interpolate(method="time", limit_direction="both")
    current = signals[CURRENT].dropna()
    return (current * voltage.loc[current.index]).rename("power_watts")


def integrate_energy_kilowatt_hours(signals: pd.DataFrame) -> float:
    power = charging_power_watts(signals)
    elapsed_seconds = seconds_since_start(power.index)
    energy_watt_seconds = np.trapezoid(power.to_numpy(), elapsed_seconds)
    return float(energy_watt_seconds) / SECONDS_PER_HOUR / WATTS_PER_KILOWATT


def active_charging_power_watts(signals: pd.DataFrame) -> pd.Series:
    power = charging_power_watts(signals)
    return power[signals[CURRENT].dropna() > ACTIVE_CHARGING_CURRENT_AMPERES]


def mean_active_charging_power_kilowatts(signals: pd.DataFrame) -> float:
    power = active_charging_power_watts(signals)
    if power.empty:
        return math.nan
    return float(power.mean()) / WATTS_PER_KILOWATT


def peak_charging_power_kilowatts(signals: pd.DataFrame) -> float:
    """95th percentile of the active charging power: the power level the charger
    delivers, insensitive to single spikes and to reduced-power phases."""
    power = active_charging_power_watts(signals)
    if power.empty:
        return math.nan
    return float(np.percentile(power.to_numpy(), PEAK_POWER_PERCENTILE)) / WATTS_PER_KILOWATT


def extrapolate_to_full_state_of_charge(
    quantity: float, delta_state_of_charge_percent: float
) -> float:
    """Quantity (charge in Ah or energy in kWh) that corresponds to 100 % SoC.

    Linear extrapolation from a partial charge; NaN below one percent point of
    SoC change, where the SoC resolution dominates the result.
    """
    minimum_delta_state_of_charge_percent = 1.0
    if delta_state_of_charge_percent < minimum_delta_state_of_charge_percent:
        return math.nan
    return quantity / delta_state_of_charge_percent * PERCENT


def estimate_capacity_from_slope_ampere_hours(signals: pd.DataFrame) -> float:
    """Capacity from the slope of charge over BMS SoC between 20 % and 80 % SoC.

    NaN when the session covers less than 20 percent points of that window.
    """
    state_of_charge = signals[STATE_OF_CHARGE].dropna()
    charge = values_at(cumulative_charge_ampere_hours(signals), state_of_charge.index)
    in_window = state_of_charge.between(SLOPE_WINDOW_LOWER_PERCENT, SLOPE_WINDOW_UPPER_PERCENT)
    window = state_of_charge[in_window]
    if window.empty or window.max() - window.min() < MINIMUM_SLOPE_WINDOW_COVERAGE_PERCENT:
        return math.nan
    slope_ampere_hours_per_percent = np.polyfit(window.to_numpy(), charge[in_window].to_numpy(), 1)[
        0
    ]
    return float(slope_ampere_hours_per_percent) * PERCENT


def charge_over_state_of_charge(signals: pd.DataFrame) -> pd.Series:
    """Charged ampere-hours as a function of the BMS SoC.

    Indexed by the distinct SoC values in ascending order; the charge is made
    non-decreasing so that it can be interpolated.
    """
    state_of_charge = signals[STATE_OF_CHARGE].dropna()
    charge = values_at(cumulative_charge_ampere_hours(signals), state_of_charge.index)
    by_state_of_charge = (
        pd.Series(charge.to_numpy(), index=state_of_charge.to_numpy()).groupby(level=0).mean()
    )
    return by_state_of_charge.cummax().rename("charge_ampere_hours")


def state_of_health_percent(capacity_ampere_hours: float, nominal_ampere_hours: float) -> float:
    return capacity_ampere_hours / nominal_ampere_hours * PERCENT


def coulomb_counted_state_of_charge(
    signals: pd.DataFrame, capacity_ampere_hours: float
) -> pd.Series:
    """SoC trajectory obtained by integrating the current from the first BMS SoC value."""
    initial_state_of_charge = float(signals[STATE_OF_CHARGE].dropna().iloc[0])
    charge = cumulative_charge_ampere_hours(signals)
    trajectory = initial_state_of_charge + charge / capacity_ampere_hours * PERCENT
    return trajectory.rename("coulomb_counted_state_of_charge_percent")


def detect_phases(signals: pd.DataFrame, battery: BatterySpecification) -> pd.Series:
    """Charging phase at every current sample.

    Preparation lasts until the current first exceeds the active threshold,
    finished starts after it last does. Between them the session is in the
    constant voltage phase once the pack voltage has reached the charge end
    voltage, otherwise in the constant power phase.
    """
    current = signals[CURRENT].dropna()
    voltage = signals[VOLTAGE].interpolate(method="time", limit_direction="both").loc[current.index]
    is_active = current > ACTIVE_CHARGING_CURRENT_AMPERES
    phases = pd.Series(ChargingPhase.PREPARATION, index=current.index, name="phase")
    if not is_active.any():
        return phases
    first_active = is_active.idxmax()
    last_active = is_active[::-1].idxmax()
    phases[current.index > last_active] = ChargingPhase.FINISHED
    within_charging = (current.index >= first_active) & (current.index <= last_active)
    phases[within_charging] = ChargingPhase.CONSTANT_POWER
    constant_voltage_start = constant_voltage_start_time(voltage[within_charging], battery)
    if constant_voltage_start is not None:
        phases[within_charging & (current.index >= constant_voltage_start)] = (
            ChargingPhase.CONSTANT_VOLTAGE
        )
    return phases


def constant_voltage_start_time(
    charging_voltage: pd.Series, battery: BatterySpecification
) -> pd.Timestamp | None:
    """First time the pack reaches its charge end voltage, or None if it never does."""
    charge_end_voltage = battery.cells_in_series * CONSTANT_VOLTAGE_MINIMUM_CELL_VOLTS
    maximum_voltage = charging_voltage.max()
    if charging_voltage.empty or maximum_voltage < charge_end_voltage:
        return None
    is_at_limit = charging_voltage >= maximum_voltage - CONSTANT_VOLTAGE_TOLERANCE_VOLTS
    return pd.Timestamp(is_at_limit.idxmax())


def constant_voltage_share_of_charge_percent(
    signals: pd.DataFrame, battery: BatterySpecification
) -> float:
    phases = detect_phases(signals, battery)
    charge = cumulative_charge_ampere_hours(signals)
    total = float(charge.iloc[-1])
    if total <= 0:
        return math.nan
    in_constant_voltage = phases == ChargingPhase.CONSTANT_VOLTAGE
    if not in_constant_voltage.any():
        return 0.0
    charge_at_constant_voltage_start = float(charge[in_constant_voltage].iloc[0])
    charge_at_constant_voltage_end = float(charge[in_constant_voltage].iloc[-1])
    return (charge_at_constant_voltage_end - charge_at_constant_voltage_start) / total * PERCENT


def estimate_step_resistance_ohms(signals: pd.DataFrame) -> float:
    """Pack resistance from the voltage response to the current step at charge start.

    Compares the last sample before the sustained step with the sample two
    seconds after it: a 2-s DC resistance (ohmic part plus fast polarisation).
    NaN when there is no sustained step or no samples close enough to it.
    """
    current = signals[CURRENT].dropna()
    voltage = values_at(signals[VOLTAGE].dropna(), current.index)
    step_position = sustained_step_position(current)
    if step_position is None:
        return math.nan
    elapsed_seconds = seconds_since_start(current.index)
    before_position = step_position - 1
    response_time = elapsed_seconds[step_position] + STEP_RESPONSE_DELAY_SECONDS
    response_position = int(np.searchsorted(elapsed_seconds, response_time))
    if response_position >= len(current):
        return math.nan
    before_offset = elapsed_seconds[step_position] - elapsed_seconds[before_position]
    response_offset = elapsed_seconds[response_position] - elapsed_seconds[step_position]
    if (
        before_offset > MAXIMUM_STEP_SAMPLE_OFFSET_SECONDS
        or response_offset > MAXIMUM_STEP_SAMPLE_OFFSET_SECONDS
    ):
        return math.nan
    delta_voltage = voltage.iloc[response_position] - voltage.iloc[before_position]
    delta_current = current.iloc[response_position] - current.iloc[before_position]
    return float(delta_voltage / delta_current)


def sustained_step_position(current: pd.Series) -> int | None:
    """Position of the first sample at which the current becomes and stays active,
    or None when the session never starts charging from an idle state."""
    is_active = (current > ACTIVE_CHARGING_CURRENT_AMPERES).to_numpy()
    step_positions = np.flatnonzero(~is_active[:-1] & is_active[1:]) + 1
    for position in step_positions:
        if is_active[position : position + SUSTAINED_STEP_SAMPLES].all():
            return int(position)
    return None


def cell_resistance_from_pack(pack_resistance: float, battery: BatterySpecification) -> float:
    """Resistance of one cell in the unit of the pack resistance (series and parallel layout)."""
    return pack_resistance * battery.cells_in_parallel / battery.cells_in_series


def reached_end_of_charge(signals: pd.DataFrame) -> bool:
    return bool((signals[CHARGE_STATE].dropna() == ChargeState.END_OF_CHARGE).any())
