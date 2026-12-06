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

        # Both legacy SA records and new multi-billion-attempt records remain readable.
        for wide in (False, True):
            last = 14_720_000_000 if wide else 4_294_967_295
            version = 3 if wide else 2
            layout = history.SA_RECORD64 if wide else history.RECORDS[3]
            block = history.SA_BLOCK64 if wide else history.BLOCK
            path = work / f"sa_sparse_{version}.bin"
            path.write_bytes(history.HEADER.pack(f"NSTLOG{version}\0".encode(), version, 3, 0, 0) +
                             block.pack(0, 0, 0, 1) + layout.pack(0, 10., 5., 0., 0, 1., 0, 1, 0) +
                             block.pack(0, 0, last, 1) + layout.pack(last, 9., 4., 5000., 1, .05, 1, 3, 3))
            assert [r["attempt"] for r in history.iter_records(path)] == [0, last]
            command(build / "search_history.out", "dump", path, path.with_suffix(".csv"))
            with path.with_suffix(".csv").open() as stream:
                assert [int(r["step"]) for r in csv.DictReader(stream)] == [0, last]

        # SA's selected final state can share an attempt number with the live endpoint.
        sa_paths = []
        for stride in (1, 16):
            prefix = work / f"sa_{stride}"
            option = prefix.with_suffix(".option")
            option.write_text(f"mode a new\ntensor_file a {ROOT / 'tn/peps12_12.txt'}\n"
                              f"output_prefix a {prefix}\nseed i 7\nsa_energy a local\n"
                              "sa_initial_temperature d 0.8\nsa_final_temperature d 0.05\n"
                              "sa_warmup_steps i 21\nsa_hold_steps i 37\nsa_total_steps i 139\n"
                              f"log_interval_steps i {stride}\n")
            command(build / "simulated_annealing.out", option)
            assert not prefix.with_suffix(".csv").exists()
            rows = list(history.iter_records(prefix.with_suffix(".bin")))
            expected, offset = [0], 0
            for steps in (21, 81, 37):
                expected.extend(offset + step for step in range(stride, steps, stride))
                offset += steps
                expected.append(offset)
            assert [row["attempt"] for row in rows] == expected + [139]
            assert rows[-1]["event"] == "best" and rows[-1]["phase"] == "hold"
            assert all(row["total_steps"] == row["attempt"] for row in rows)
            assert not any(key.startswith("best") for row in rows for key in row)
            assert prefix.with_suffix(".bin").stat().st_size == 24 + len(rows) * (20 + 28)
            with prefix.with_suffix(".annealing.tsv").open() as stream:
                summary, = csv.DictReader(stream, delimiter="\t")
            assert 102 <= int(summary["best_step"]) <= 139
            assert rows[-1]["cost_log10"] == struct.unpack("<f", struct.pack("<f", float(summary["best_cost_log10"])))[0]
            command(build / "search_history.out", "dump", prefix.with_suffix(".bin"), prefix.with_suffix(".csv"))
            with prefix.with_suffix(".csv").open() as stream:
                decoded = list(csv.DictReader(stream))
            assert [(int(r["step"]), r["event"], r["phase"], float(r["cost_log10"])) for r in decoded] == [
                (r["step"], r["event"], r["phase"], r["cost_log10"]) for r in rows]
            broken = work / f"sa_truncated_{stride}.bin"
            broken.write_bytes(prefix.with_suffix(".bin").read_bytes()[:-1])
            command(build / "search_history.out", "dump", broken, broken.with_suffix(".csv"), ok=False)
            try:
                list(history.iter_records(broken))
            except ValueError:
                pass
            else:
                raise AssertionError("truncated SA record accepted")
            sa_paths.append(prefix)
        for suffix in (".tree", ".run0.component0.warm.tree", ".run0.component0.cool.tree",
                       ".run0.component0.terminal.tree"):
            assert Path(str(sa_paths[0]) + suffix).read_bytes() == Path(str(sa_paths[1]) + suffix).read_bytes()

        # Parse the longest production schedule without executing billions of rotations.
        prefix = work / "sa_long_limit"
        option = prefix.with_suffix(".option")
        option.write_text(f"tensor_file a {ROOT / 'tn/peps12_12.txt'}\noutput_prefix a {prefix}\n"
                          "sa_energy a local\nsa_warmup_steps q 1280000000\n"
                          "sa_total_steps q 14720000000\nsa_hold_steps q 640000000\n"
                          "sa_initial_temperature d 1\nsa_final_temperature d 0.05\n"
                          "time_limit_s d 0.02\nlog_interval_steps i 1000\n")
        command(build / "simulated_annealing.out", option)
        rows = list(history.iter_records(prefix.with_suffix(".bin")))
        assert rows[-1]["attempt"] < 14_720_000_000 and rows[-1]["event"] == "terminal"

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
    print("PASS: LO/NLO conversion, safe deletion, SA binary stages, sparse sampling and unchanged trees")


if __name__ == "__main__":
    main()
