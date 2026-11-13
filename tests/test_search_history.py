#!/usr/bin/env python3
"""Focused format, migration safety, and runner sampling checks."""

import argparse
import csv
import importlib.util
from pathlib import Path
import struct
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("history", ROOT / "tools/search_history.py")
history = importlib.util.module_from_spec(spec)
spec.loader.exec_module(history)
LO_HEADER = "step,cost_log10,weight_log10,run,component,elapsed_s,best_cost_log10,best_weight_log10,best_step,accepted"
NLO_HEADER = ("step,window,trial,accepted,before_cost_log10,proposed_cost_log10,cost_log10,weight_log10,run,"
              "before_acceptance_cost_log10,proposed_acceptance_cost_log10,component,elapsed_s,best_cost_log10,best_weight_log10,best_step")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--build", type=Path, required=True)
    args = parser.parse_args()
    build = args.build.resolve()

    def command(*args, ok=True):
        result = subprocess.run([str(arg) for arg in args], capture_output=True, text=True, timeout=60)
        assert (result.returncode == 0) == ok, result.stdout + result.stderr
        return result

    with tempfile.TemporaryDirectory(prefix="nestopt-history-") as directory:
        work = Path(directory)
        for method in ("lo", "nlo"):
            source, binary = work / f"{method}.csv", work / f"{method}.bin"
            costs = [10., 9., 9., 8.99999999, 8.99999999]
            best_steps = [0, 1, 1, 3, 3]
            weights = [6., 5., 5., 4., 4.]
            with source.open("w", newline="") as stream:
                writer = csv.writer(stream, lineterminator="\n")
                writer.writerow((LO_HEADER if method == "lo" else NLO_HEADER).split(","))
                for step, cost in enumerate(costs):
                    best = best_steps[step]
                    accepted = int(step in (1, 3))
                    if method == "lo":
                        row = [step, cost, weights[step], 0, 0, step / 10,
                               costs[best], weights[best], best, accepted]
                    else:
                        before = costs[max(0, step - 1)]
                        proposal = cost if accepted or step == 0 else cost + 1
                        row = [step, [0, 1, 1, 2, 3][step], [0, 1, 2, 1, 1][step], accepted,
                               before, proposal, cost, weights[step], 0, before, proposal, 0,
                               step / 10, costs[best], weights[best], best]
                    writer.writerow(row)
            original = source.read_bytes()
            command(build / "search_history.out", "convert", source, binary, "--trials", 5,
                    "--expected-attempt", 4)
            assert source.read_bytes() == original
            decoded = list(history.iter_records(binary))
            assert [r["attempt"] for r in decoded] == list(range(5))
            assert not any(key.startswith("best") for r in decoded for key in r)
            assert decoded[1]["cost_log10"] == decoded[3]["cost_log10"]
            best = history.read_best(binary.with_suffix(".best.tsv"))
            assert best["best_attempt"] == 3 and best["best_elapsed_s"] == 0.3
            assert best["best_cost_log10"] == costs[3] and best["best_weight_log10"] == 4.
            assert binary.stat().st_size == 24 + 16 + 5 * (17 if method == "lo" else 25)
            if method == "nlo":
                assert decoded[1]["before_cost_log10"] == 10.
                assert decoded[2]["proposed_cost_log10"] == 10.
            command(build / "search_history.out", "convert", source, binary, "--delete-source", ok=False)
            assert source.exists()
            raw = binary.read_bytes()
            binary.write_bytes(raw[:-1])
            command(build / "search_history.out", "verify", source, binary, "--delete-source", ok=False)
            assert source.exists()
            binary.write_bytes(raw)
            command(build / "search_history.out", "verify", source, binary, "--delete-source",
                    "--expected-attempt", 99, ok=False)
            assert source.exists()
            command(build / "search_history.out", "verify", source, binary, "--delete-source")
            assert not source.exists()
            source.write_bytes(original[:-5])
            broken = work / f"broken_{method}.bin"
            command(build / "search_history.out", "convert", source, broken, "--delete-source", ok=False)
            assert source.exists() and not broken.exists()

        # A sparse record's attempt can approach uint32's limit; it is never its row number.
        sparse = work / "sparse.bin"
        sparse.write_bytes(struct.pack("<8sIIII", b"NSTLOG2\0", 2, 1, 0, 0) +
                           struct.pack("<IIII", 0, 0, 0, 2) +
                           struct.pack("<IfffB", 0, 10., 5., 0., 0) +
                           struct.pack("<IfffB", 4294967295, 9., 4., 100., 1))
        assert [r["attempt"] for r in history.iter_records(sparse)] == [0, 4294967295]
        command(build / "search_history.out", "dump", sparse, work / "sparse.csv")

        for method, executable, steps, settings in (
                ("lo", "one_level.out", 47, "size_0 i 6\nstep_0 i 47\n"),
                ("nlo", "two_level.out", 13, "size_0 i 4\nstep_0 i 20\nsize_1 i 20\nstep_1 i 13\n")):
            runs = {}
            for stride in (1, 5):
                prefix = work / f"{method}_{stride}"
                option = prefix.with_suffix(".option")
                option.write_text(f"mode a new\ntensor_file a {ROOT / 'tn/peps12_12.txt'}\n"
                                  f"output_prefix a {prefix}\npreprocess a none\nseed i 7\n"
                                  f"randomness d 0.5\nlog_interval_steps i {stride}\nsave_interval_steps i 10\n" + settings)
                command(build / executable, option)
                rows = list(history.iter_records(prefix.with_suffix(".bin")))
                assert [r["attempt"] for r in rows] == sorted(set(range(0, steps + 1, stride)) | {steps})
                best = history.read_best(prefix.with_suffix(".best.tsv"))
                assert best["best_attempt"] <= steps
                assert not prefix.with_suffix(".best.tree").exists()
                assert len(list(prefix.with_suffix(".checkpoints").glob("run*"))) == (steps // 10 + int(steps % 10 != 0))
                runs[stride] = (prefix, rows, best)
            assert runs[1][0].with_suffix(".tree").read_bytes() == runs[5][0].with_suffix(".tree").read_bytes()
            assert {k: v for k, v in runs[1][2].items() if k != "best_elapsed_s"} == {
                k: v for k, v in runs[5][2].items() if k != "best_elapsed_s"}
            for row in runs[5][1]:
                dense = runs[1][1][row["attempt"]]
                assert {k: v for k, v in row.items() if k != "elapsed_s"} == {
                    k: v for k, v in dense.items() if k != "elapsed_s"}
            point = runs[1][1][runs[1][2]["best_attempt"]]
            assert struct.unpack("<f", struct.pack("<f", runs[1][2]["best_elapsed_s"]))[0] == point["elapsed_s"]
        assert not list(work.glob("*.partial.*"))
    print("PASS: LO/NLO conversion, safe deletion, best metadata, uint32 sparse attempts, native sampling and unchanged trees")


if __name__ == "__main__":
    main()
