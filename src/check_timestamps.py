"""
check_timestamps.py - read-only scan of every row in each CICIDS2018 file.

For each file it reads every row once and reports:
  * the earliest and latest timestamp in the whole file. The rows are NOT in
    time order, so the first and last rows say nothing about the range.
  * the number of rows for each date and for each hour of the day,
  * header copies, timestamps that cannot be read, blank lines and short lines.

Purpose: a file cut short at the row limit should stop early in the day, so
its hourly counts drop off compared with complete files. Compare the output
with the row counts in results\\phase3\\per_file_checks.csv.

Nothing is written. Each raw file is opened in text read mode.
Expect several minutes for all ten files.

Run from the project root:
    python src\\check_timestamps.py
    python src\\check_timestamps.py --folder "some\\other\\folder"    (for testing)
"""

import argparse
import csv
import sys
import time
from collections import Counter
from pathlib import Path

sys.dont_write_bytecode = True

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_FOLDER = PROJECT_ROOT / "data" / "raw" / "cicids2018"
TIMESTAMP_NAME = "timestamp"


def find_timestamp(header):
    """The position of the Timestamp column, or None."""
    for position, name in enumerate(header):
        if name.strip().lower() == TIMESTAMP_NAME:
            return position
    return None


def parse_fixed(text):
    """(year, month, day, hour, minute, second) for dd/mm/yyyy HH:MM:SS, or None.

    CICIDS2018 timestamps always have this fixed layout, so slicing is quicker
    than strptime over 16 million rows.
    """
    if (len(text) != 19 or text[2] != "/" or text[5] != "/" or text[10] != " "
            or text[13] != ":" or text[16] != ":"):
        return None
    try:
        day = int(text[0:2])
        month = int(text[3:5])
        year = int(text[6:10])
        hour = int(text[11:13])
        minute = int(text[14:16])
        second = int(text[17:19])
    except ValueError:
        return None
    if not (1 <= month <= 12 and 1 <= day <= 31
            and 0 <= hour <= 23 and 0 <= minute <= 59 and 0 <= second <= 59):
        return None
    return (year, month, day, hour, minute, second)


def fmt_key(key):
    year, month, day, hour, minute, second = key
    return "{:02d}/{:02d}/{:04d} {:02d}:{:02d}:{:02d}".format(day, month, year, hour, minute, second)


def fmt_date(key):
    year, month, day = key
    return "{:02d}/{:02d}/{:04d}".format(day, month, year)


def scan_file(path):
    """Read every row of one file and return the counts."""
    result = {
        "error": "", "rows": 0, "header_copies": 0, "unreadable": 0,
        "blank": 0, "short": 0, "earliest": None, "latest": None,
        "dates": Counter(), "hours": Counter(),
    }
    try:
        with path.open("r", encoding="utf-8-sig", errors="replace", newline="") as handle:
            reader = csv.reader(handle)
            try:
                header = next(reader)
            except StopIteration:
                result["error"] = "the file is empty"
                return result
            position = find_timestamp(header)
            if position is None:
                result["error"] = "no Timestamp column"
                return result

            for record in reader:
                if not record:
                    result["blank"] += 1
                    continue
                if len(record) <= position:
                    result["short"] += 1
                    continue
                result["rows"] += 1
                cell = record[position].strip()
                if cell.lower() == TIMESTAMP_NAME:
                    result["header_copies"] += 1
                    continue
                key = parse_fixed(cell)
                if key is None:
                    result["unreadable"] += 1
                    continue
                if result["earliest"] is None or key < result["earliest"]:
                    result["earliest"] = key
                if result["latest"] is None or key > result["latest"]:
                    result["latest"] = key
                result["dates"][key[:3]] += 1
                result["hours"][key[3]] += 1
    except csv.Error as problem:
        result["error"] = "csv error after " + str(result["rows"]) + " rows: " + str(problem)[:200]
    return result


def print_result(path, result, seconds):
    size_mb = path.stat().st_size / (1024 * 1024)
    print(path.name + "  (" + format(size_mb, ",.0f") + " MB, " + format(seconds, ".0f") + " s)")
    if result["error"]:
        print("  ERROR: " + result["error"])
        print("")
        return

    print("  rows with a Timestamp cell: " + format(result["rows"], ",")
          + "   header copies: " + str(result["header_copies"])
          + "   unreadable timestamps: " + str(result["unreadable"])
          + "   blank lines: " + str(result["blank"])
          + "   short lines: " + str(result["short"]))
    if result["earliest"] is None:
        print("  no readable timestamps")
        print("")
        return

    print("  earliest timestamp in file: " + fmt_key(result["earliest"]))
    print("  latest timestamp in file:   " + fmt_key(result["latest"]))
    print("  rows by date:")
    for key, count in sorted(result["dates"].items())[:15]:
        print("    " + fmt_date(key) + ": " + format(count, ","))
    print("  rows by hour of day:")
    for start in range(0, 24, 6):
        cells = ["{:02d}h {:>11,}".format(hour, result["hours"][hour])
                 for hour in range(start, start + 6)]
        print("    " + "   ".join(cells))
    print("")


def main():
    parser = argparse.ArgumentParser(
        description="Read-only: scan every row of each CICIDS2018 file for its timestamp range.")
    parser.add_argument("--folder", default=str(DEFAULT_FOLDER),
                        help="folder with the CICIDS2018 CSV files (default: data\\raw\\cicids2018)")
    args = parser.parse_args()

    folder = Path(args.folder)
    if not folder.is_dir():
        print("ERROR: folder not found: " + str(folder))
        sys.exit(1)

    files = sorted(folder.glob("*.csv"))
    print("Read-only scan of " + str(len(files)) + " file(s) in " + str(folder))
    print("Every row is read once. Nothing is written. This can take several minutes.")
    print("")
    started = time.time()
    for path in files:
        print("Scanning " + path.name + " ...", flush=True)
        file_started = time.time()
        result = scan_file(path)
        print_result(path, result, time.time() - file_started)
    print("Time taken: " + format((time.time() - started) / 60, ".1f") + " minutes")


if __name__ == "__main__":
    main()
