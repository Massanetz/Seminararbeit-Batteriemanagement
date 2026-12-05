"""Writes figures, LaTeX tables and CSV results of the analysis."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd
from matplotlib.figure import Figure


@dataclass(frozen=True)
class ResultRepositoryOptions:
    figure_directory: Path
    table_directory: Path
    data_directory: Path


class ResultRepository:
    """Output files; directories are created on construction."""

    def __init__(self, options: ResultRepositoryOptions) -> None:
        for directory in (
            options.figure_directory,
            options.table_directory,
            options.data_directory,
        ):
            directory.mkdir(parents=True, exist_ok=True)
        self._options = options

    def save_figure(self, name: str, figure: Figure) -> Path:
        path = self._options.figure_directory / f"{name}.pdf"
        figure.savefig(path)
        return path

    def save_table(self, name: str, latex: str) -> Path:
        path = self._options.table_directory / f"{name}.tex"
        path.write_text(latex, encoding="utf-8")
        return path

    def save_data(self, name: str, table: pd.DataFrame) -> Path:
        path = self._options.data_directory / f"{name}.csv"
        table.to_csv(path, index=False, sep=";", decimal=",")
        return path
