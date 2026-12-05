"""Command line entry point: reads the configuration, wires the components, runs one command."""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from charging_analysis import __version__
from charging_analysis.analysis_service import (
    ChargingAnalysisService,
    ChargingAnalysisServiceOptions,
)
from charging_analysis.measurement_repository import (
    MeasurementFormatError,
    MeasurementNotFoundError,
    MeasurementRepository,
    MeasurementRepositoryOptions,
)
from charging_analysis.model import BatterySpecification
from charging_analysis.result_repository import ResultRepository, ResultRepositoryOptions

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA_ROOT = PROJECT_ROOT.parent
REFERENCE_CELL_FILE = Path("Messdaten") / "LG78_Z01_Checkup_4.txt"
# The session with the widest SoC range (4.9 % to 100 %) defines the SoC characteristic.
DEFAULT_REFERENCE_SESSION = "011"
EXIT_SUCCESS = 0
EXIT_FAILURE = 1


def main(arguments: Sequence[str] | None = None) -> int:
    parsed = parse_arguments(arguments)
    service = build_service(parsed)
    started = time.perf_counter()
    event: dict[str, Any] = {"event": "charging_analysis_run", "version": __version__}
    event["command"] = parsed.command
    try:
        event["result"] = run_command(service, parsed)
        event["outcome"] = "success"
        exit_code = EXIT_SUCCESS
    except (MeasurementNotFoundError, MeasurementFormatError, ValueError) as error:
        event["outcome"] = "failure"
        event["error"] = f"{type(error).__name__}: {error}"
        exit_code = EXIT_FAILURE
    event["duration_seconds"] = round(time.perf_counter() - started, 2)
    print(json.dumps(event, default=str, ensure_ascii=False), file=sys.stderr)
    return exit_code


def parse_arguments(arguments: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="charging_analysis", description=__doc__)
    parser.add_argument(
        "--data-root",
        type=Path,
        default=DEFAULT_DATA_ROOT,
        help="folder holding ChargingMode, DrivingCycle and Messdaten",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=PROJECT_ROOT,
        help="folder that receives report/figures, report/tables and results",
    )
    parser.add_argument(
        "--nominal-capacity",
        type=float,
        default=BatterySpecification.nominal_capacity_ampere_hours,
        help="nominal pack capacity in Ah used as SoH reference",
    )
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("separation", help="check that ChargingMode holds charging only")
    session_parser = commands.add_parser("session", help="evaluate one charging session")
    session_parser.add_argument("session_id", help="three-digit number of the session, e.g. 011")
    comparison_parser = commands.add_parser(
        "comparison", help="compare all charging sessions (capacity, SoH, resistance, behaviour)"
    )
    comparison_parser.add_argument(
        "--reference-session",
        default=DEFAULT_REFERENCE_SESSION,
        help="nearly full charging session whose charge over SoC is the common scale",
    )
    return parser.parse_args(arguments)


def build_service(parsed: argparse.Namespace) -> ChargingAnalysisService:
    data_root: Path = parsed.data_root
    output_root: Path = parsed.output_root
    measurement_repository = MeasurementRepository(
        MeasurementRepositoryOptions(
            charging_directory=data_root / "ChargingMode",
            driving_directory=data_root / "DrivingCycle",
            reference_cell_file=data_root / REFERENCE_CELL_FILE,
        )
    )
    result_repository = ResultRepository(
        ResultRepositoryOptions(
            figure_directory=output_root / "report" / "figures",
            table_directory=output_root / "report" / "tables",
            data_directory=output_root / "results",
        )
    )
    return ChargingAnalysisService(
        ChargingAnalysisServiceOptions(
            measurement_repository=measurement_repository,
            result_repository=result_repository,
            battery=BatterySpecification(nominal_capacity_ampere_hours=parsed.nominal_capacity),
        )
    )


def run_command(service: ChargingAnalysisService, parsed: argparse.Namespace) -> dict[str, Any]:
    if parsed.command == "separation":
        separation = service.publish_separation_check()
        return {
            "charging_recordings": separation.timeline.charging_recordings,
            "charging_only": sum(check.is_charging_only for check in separation.content_checks),
            "timeline_gaps": len(separation.timeline.gaps),
        }
    if parsed.command == "comparison":
        comparison = service.publish_session_comparison(parsed.reference_session)
        return dataclasses.asdict(comparison)
    session = service.publish_session_analysis(parsed.session_id)
    return dataclasses.asdict(session)
