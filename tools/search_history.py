#!/usr/bin/env python3
"""Read LO/NLO binary trajectories without recreating the large CSV files."""

import argparse
import csv
import json
from pathlib import Path
import struct

HEADER = struct.Struct("<8sIIII")
BLOCK = struct.Struct("<IIII")
RECORDS = {1: struct.Struct("<IfffB"), 2: struct.Struct("<IfffBIf")}


def iter_records(path):
    with Path(path).open("rb") as stream:
        data = stream.read(HEADER.size)
        if len(data) != HEADER.size:
            raise ValueError("truncated history header")
        magic, version, kind, trials, reserved = HEADER.unpack(data)
        if magic != b"NSTLOG2\0" or version != 2 or kind not in RECORDS or reserved:
            raise ValueError("unsupported history format")
        layout = RECORDS[kind]
        scope = None
        minimum = 0
        while data := stream.read(BLOCK.size):
            if len(data) != BLOCK.size:
                raise ValueError("truncated block header")
            run, component, first, count = BLOCK.unpack(data)
            if scope != (run, component):
                scope = (run, component)
                minimum = 0
            if not 1 <= count <= 256 or first < minimum:
                raise ValueError("invalid history block")
            data = stream.read(count * layout.size)
            if len(data) != count * layout.size:
                raise ValueError("truncated history block")
            for position, values in enumerate(layout.iter_unpack(data)):
                attempt, cost, weight, elapsed, accepted = values[:5]
                if (attempt < minimum or (minimum == 0 and attempt != 0) or
                        (position == 0 and attempt != first) or accepted not in (0, 1)):
                    raise ValueError("invalid attempt or acceptance flag")
                row = dict(attempt=attempt, step=attempt, cost_log10=cost, weight_log10=weight,
                           run=run, component=component, elapsed_s=elapsed,
                           accepted=accepted)
                if kind == 2:
                    window, other = values[5:]
                    row.update(window=window, other_cost_log10=other,
                               before_cost_log10=other if accepted else cost,
                               proposed_cost_log10=cost if accepted else other)
                minimum = attempt + 1
                yield row


def read_best(path):
    with Path(path).open(newline="") as stream:
        rows = list(csv.DictReader(stream, delimiter="\t"))
    if len(rows) != 1 or set(rows[0]) != {
            "run", "component", "best_attempt", "best_cost_log10", "best_weight_log10", "best_elapsed_s"}:
        raise ValueError("invalid best summary")
    return {key: (int(value) if key in ("run", "component", "best_attempt") else float(value))
            for key, value in rows[0].items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--csv", type=Path, help="explicitly export a CSV for compatibility")
    args = parser.parse_args()
    rows = iter_records(args.path)
    first = next(rows, None)
    if first is None:
        raise ValueError("empty history")
    if args.csv:
        with args.csv.open("x", newline="") as stream:
            writer = csv.DictWriter(stream, first.keys())
            writer.writeheader()
            writer.writerow(first)
            writer.writerows(rows)
    else:
        count, last = 1, first
        for last in rows:
            count += 1
        summary = {"records": count, "first": first, "last": last}
        best_path = args.path.with_suffix(".best.tsv")
        if best_path.exists():
            summary["best"] = read_best(best_path)
        print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
