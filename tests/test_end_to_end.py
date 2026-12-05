import json
import subprocess
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.end_to_end


def run_cli(data_root: Path, output_root: Path, *command: str) -> tuple[int, dict[str, object]]:
    completed = subprocess.run(
        [
            sys.executable,
            "-m",
            "charging_analysis",
            "--data-root",
            str(data_root),
            "--output-root",
            str(output_root),
            *command,
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
    )
    return completed.returncode, json.loads(completed.stderr.strip().splitlines()[-1])


def test_session_command_publishes_figures_and_tables(data_root: Path, tmp_path: Path) -> None:
    output_root = tmp_path / "output"
    exit_code, event = run_cli(data_root, output_root, "session", "000")
    assert exit_code == 0, event
    assert event["outcome"] == "success"
    assert (output_root / "report" / "figures" / "ladung_000_verlauf.pdf").is_file()
    assert (output_root / "report" / "tables" / "ladung_000_kenngroessen.tex").is_file()


def test_separation_command_reports_counts(data_root: Path, tmp_path: Path) -> None:
    exit_code, event = run_cli(data_root, tmp_path / "output", "separation")
    assert exit_code == 0, event
    assert event["result"] == {"charging_recordings": 1, "charging_only": 1, "timeline_gaps": 0}


def test_comparison_command_publishes_figures_and_tables(data_root: Path, tmp_path: Path) -> None:
    output_root = tmp_path / "output"
    exit_code, event = run_cli(data_root, output_root, "comparison", "--reference-session", "000")
    assert exit_code == 0, event
    assert event["outcome"] == "success"
    assert (output_root / "report" / "figures" / "alle_soh_verlauf.pdf").is_file()
    assert (output_root / "report" / "tables" / "alle_zusammenfassung.tex").is_file()
    assert (output_root / "results" / "alle_ladungen.csv").is_file()


def test_unknown_session_fails_with_one_event(data_root: Path, tmp_path: Path) -> None:
    exit_code, event = run_cli(data_root, tmp_path / "output", "session", "999")
    assert exit_code == 1
    assert event["outcome"] == "failure"
    assert "MeasurementNotFoundError" in str(event["error"])
