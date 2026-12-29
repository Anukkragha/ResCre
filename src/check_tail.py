"""
check_tail.py - read-only check of where each CICIDS2018 file starts and ends.

Why it exists: seven CICIDS2018 files have exactly 1,048,575 rows. If a file
was cut short, its last timestamp stops partway through the capture, while
complete files run on to the end of the capture window. This script prints the
first and last timestamps of every CICIDS2018 file so they can be compared.

It reads only the first and last 256 KB of each file, opened in binary read
mode. Nothing is written to the raw folder.

Run from the project root:
    python src\\check_tail.py
    python src\\check_tail.py --folder "some\\other\\folder"    (for testing)
"""

import argparse
import csv
import sys
from datetime import datetime
from pathlib import Path

sys.dont_write_bytecode = True

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_FOLDER = PROJECT_ROOT / "data" / "raw" / "cicids2018"
PIECE_BYTES = 256 * 1024
UTF8_BOM = b"\xef\xbb\xbf"
# CICIDS2018 timestamps look like 02/03/2018 09:30:01 (day/month/year).
TIME_FORMAT = "%d/%m/%Y %H:%M:%S"


def read_head(path):
    """The first PIECE_BYTES of the file, with any byte-order mark removed."""
    with path.open("rb") as handle:
        data = handle.read(PIECE_BYTES)
    if data.startswith(UTF8_BOM):
        data = data[len(UTF8_BOM):]
    return data


def read_tail(path):
    """The last PIECE_BYTES of the file. The first line is dropped, because it may be cut."""
    size = path.stat().st_size
    start = max(0, size - PIECE_BYTES)
    with path.open("rb") as handle:
        handle.seek(start)
        data = handle.read()
    if start > 0:
        newline = data.find(b"\n")
        data = data[newline + 1:] if newline >= 0 else b""
    return data


def parse_records(data):
    """Split bytes into csv records. Bad bytes are replaced, never dropped."""
    text = data.decode("utf-8", errors="replace")
    return list(csv.reader(text.splitlines()))


def parse_time(text):
    """A datetime, or None if the text is not a timestamp (for example a header copy)."""
    try:
        return datetime.strptime(text.strip(), TIME_FORMAT)
    except ValueError:
        return None


def check_file(path):
    """The lines to print for one file."""
    head = parse_records(read_head(path))
    if not head:
        return ["  the file is empty"]

    header = head[0]
    position = None
    for index, name in enumerate(header):
        if name.strip().lower() == "timestamp":
            position = index
            break
    if position is None:
        return ["  no Timestamp column found"]

    head_times = [parse_time(r[position]) for r in head[1:] if len(r) > position]
    first_time = next((t for t in head_times if t is not None), None)

    tail_records = parse_records(read_tail(path))
    if path.stat().st_size <= PIECE_BYTES:
        # The whole file is in the tail piece, so its first record is the header.
        tail_records = tail_records[1:]
    tail_cells = [r[position] for r in tail_records if len(r) > position]
    tail_times = [parse_time(cell) for cell in tail_cells]
    last_time = next((t for t in reversed(tail_times) if t is not None), None)
    header_copies = sum(1 for cell in tail_cells if cell.strip().lower() == "timestamp")

    def show(value):
        return value.strftime(TIME_FORMAT) if value else "not found"

    return [
        "  first timestamp:               " + show(first_time),
        "  last timestamp (file order):   " + show(last_time),
        "  last 3 Timestamp cells:        " + " | ".join(tail_cells[-3:]),
        "  header copies in last 256 KB:  " + str(header_copies),
    ]


def main():
    parser = argparse.ArgumentParser(
        description="Read-only: first and last timestamps of each CICIDS2018 file.")
    parser.add_argument("--folder", default=str(DEFAULT_FOLDER),
                        help="folder with the CICIDS2018 CSV files (default: data\\raw\\cicids2018)")
    args = parser.parse_args()

    folder = Path(args.folder)
    if not folder.is_dir():
        print("ERROR: folder not found: " + str(folder))
        sys.exit(1)

    files = sorted(folder.glob("*.csv"))
    print("Read-only check of " + str(len(files)) + " file(s) in " + str(folder))
    print("Only the first and last 256 KB of each file are read.")
    print("")
    for path in files:
        size_mb = path.stat().st_size / (1024 * 1024)
        print(path.name + "  (" + format(size_mb, ".0f") + " MB)")
        for line in check_file(path):
            print(line)
        print("")


if __name__ == "__main__":
    main()
