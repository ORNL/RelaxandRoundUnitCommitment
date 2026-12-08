#!/usr/bin/env python3
"""Convert hourly demand data to normalized 15-minute interval values.

The input is interpreted as hourly boundary values. For every pair of
consecutive hourly demands, the script writes four values corresponding to
the beginning of the 00, 15, 30, and 45 minute intervals. The final hourly
boundary is used for interpolation but is not written as a separate interval.
"""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timedelta
import math
from pathlib import Path
from typing import Sequence


DEFAULT_TIME_COLUMN = "datetime_beginning_ept"
DEFAULT_DEMAND_COLUMN = "demand"
TIME_FORMAT = "%m/%d/%y %H:%M"
QUARTERS_PER_HOUR = 4


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Linearly interpolate hourly demand to 15-minute intervals, "
            "divide every value by the annual maximum, and write one ratio "
            "per line."
        )
    )
    parser.add_argument(
        "input_csv",
        nargs="?",
        default="PJM_1year_dem.csv",
        type=Path,
        help="hourly input CSV (default: PJM_1year_dem.csv)",
    )
    parser.add_argument(
        "-o",
        "--output",
        default=Path("ratios.txt"),
        type=Path,
        help="output text file (default: ratios.txt)",
    )
    parser.add_argument(
        "--time-column",
        default=DEFAULT_TIME_COLUMN,
        help=f"timestamp column (default: {DEFAULT_TIME_COLUMN})",
    )
    parser.add_argument(
        "--demand-column",
        default=DEFAULT_DEMAND_COLUMN,
        help=f"demand column (default: {DEFAULT_DEMAND_COLUMN})",
    )
    return parser.parse_args()


def read_hourly_data(
    csv_path: Path, time_column: str, demand_column: str
) -> tuple[list[datetime], list[float]]:
    timestamps: list[datetime] = []
    demands: list[float] = []

    # utf-8-sig accepts an optional UTF-8 BOM, which the supplied PJM file has.
    with csv_path.open("r", encoding="utf-8-sig", newline="") as input_file:
        reader = csv.DictReader(input_file)
        fieldnames = reader.fieldnames or []
        missing = [
            column
            for column in (time_column, demand_column)
            if column not in fieldnames
        ]
        if missing:
            raise ValueError(
                f"Missing required column(s): {', '.join(missing)}. "
                f"Available columns: {', '.join(fieldnames) or '(none)'}"
            )

        for row_number, row in enumerate(reader, start=2):
            try:
                timestamp = datetime.strptime(row[time_column].strip(), TIME_FORMAT)
            except (AttributeError, TypeError, ValueError) as error:
                raise ValueError(
                    f"Invalid timestamp on CSV row {row_number}: "
                    f"{row.get(time_column)!r}; expected format M/D/YY H:MM"
                ) from error

            try:
                demand = float(row[demand_column])
            except (TypeError, ValueError) as error:
                raise ValueError(
                    f"Invalid demand on CSV row {row_number}: "
                    f"{row.get(demand_column)!r}"
                ) from error

            if not math.isfinite(demand):
                raise ValueError(
                    f"Demand on CSV row {row_number} is not finite: {demand!r}"
                )

            timestamps.append(timestamp)
            demands.append(demand)

    if len(demands) < 2:
        raise ValueError("The input must contain at least two hourly data rows.")

    expected_step = timedelta(hours=1)
    for index, (start, end) in enumerate(
        zip(timestamps, timestamps[1:]), start=2
    ):
        if end - start != expected_step:
            raise ValueError(
                "Timestamps must be consecutive and exactly one hour apart; "
                f"CSV rows {index} and {index + 1} contain {start} and {end}."
            )

    return timestamps, demands


def write_normalized_quarter_hours(
    demands: Sequence[float], output_path: Path
) -> tuple[int, float]:
    maximum = max(demands)
    if maximum <= 0.0:
        raise ValueError(
            f"The maximum demand must be positive before normalization; got {maximum}."
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    number_written = 0

    with output_path.open("w", encoding="utf-8", newline="\n") as output_file:
        for start, end in zip(demands, demands[1:]):
            change = end - start
            for quarter in range(QUARTERS_PER_HOUR):
                fraction = quarter / QUARTERS_PER_HOUR
                interpolated_demand = start + fraction * change
                ratio = interpolated_demand / maximum
                output_file.write(f"{ratio!r}\n")
                number_written += 1

    return number_written, maximum


def main() -> None:
    arguments = parse_arguments()
    _, demands = read_hourly_data(
        arguments.input_csv, arguments.time_column, arguments.demand_column
    )
    number_written, maximum = write_normalized_quarter_hours(
        demands, arguments.output
    )

    print(f"Wrote {number_written:,} ratios to {arguments.output}")
    print(f"Maximum hourly demand: {maximum:.10g} MW")


if __name__ == "__main__":
    main()
