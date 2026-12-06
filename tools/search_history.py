#!/usr/bin/env python3
"""Read LO/NLO/SA binary trajectories without recreating CSV files."""

import argparse
import csv
import json
from pathlib import Path
import struct

HEADER = struct.Struct("<8sIIII")
BLOCK = struct.Struct("<IIII")
SA_BLOCK64 = struct.Struct("<IIQI")
SA_RECORD64 = struct.Struct("<QfffBfBBB")
RECORDS = {1: struct.Struct("<IfffB"), 2: struct.Struct("<IfffBIf"), 3: struct.Struct("<IfffBfBBB")}
SA_PHASES = ("none", "warm", "cool", "hold")
SA_EVENTS = ("start", "update", "exact", "best", "terminal")


def iter_records(path):
    with Path(path).open("rb") as stream:
        data = stream.read(HEADER.size)
        if len(data) != HEADER.size:
            raise ValueError("truncated history header")
        magic, version, kind, trials, reserved = HEADER.unpack(data)
        wide = magic == b"NSTLOG3\0" and version == 3 and kind == 3
        legacy = magic == b"NSTLOG2\0" and version == 2 and kind in RECORDS
        if not (wide or legacy) or reserved:
            raise ValueError("unsupported history format")
        layout = SA_RECORD64 if wide else RECORDS[kind]
        block = SA_BLOCK64 if wide else BLOCK
        scope = None
        minimum = 0
        first_record = True
        previous_steps = last_attempt = 0
        while data := stream.read(block.size):
            if len(data) != block.size:
                raise ValueError("truncated block header")
            run, component, first, count = block.unpack(data)
            if scope != (run, component):
                previous_steps = previous_steps + last_attempt if scope and scope[0] == run else 0
                scope = (run, component)
                minimum = 0
                first_record = True
            if not 1 <= count <= 256 or first < minimum:
                raise ValueError("invalid history block")
            data = stream.read(count * layout.size)
            if len(data) != count * layout.size:
                raise ValueError("truncated history block")
            for position, values in enumerate(layout.iter_unpack(data)):
                attempt, cost, weight, elapsed, accepted = values[:5]
                if (attempt < minimum or (first_record and attempt != 0) or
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
                if kind == 3:
                    temperature, proposed, phase, event = values[5:]
                    if proposed not in (0, 1) or phase >= len(SA_PHASES) or event >= len(SA_EVENTS):
                        raise ValueError("invalid SA flags")
                    row.update(temperature=temperature, proposed=proposed, phase=SA_PHASES[phase],
                               event=SA_EVENTS[event], total_steps=previous_steps + attempt)
                minimum = attempt + (0 if kind == 3 else 1)
                first_record = False
                last_attempt = attempt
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
