import itertools
import json
import math
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory


def run(args, ok=True):
    p = subprocess.run(list(map(str, args)), text=True, capture_output=True, timeout=45)
    assert (p.returncode == 0) == ok, (args, p.stdout, p.stderr)
    return p


def coords(shape):
    return itertools.product(*(range(d) for d in shape))


def values(i, indices):
    return 1 + (i + sum((j + 1) * x for j, x in enumerate(indices))) % 5


def permute(x, p):
    shape, data = x
    strides = [math.prod(shape[i + 1:]) for i in range(len(shape))]
    return [data[sum(v * strides[a] for v, a in zip(idx, p))]
            for idx in coords([shape[a] for a in p])]


def execute(plan):
    dims, raw = plan["dimensions"], plan["raw_legs"]
    cuts = plan["slice_bonds"]
    resident = plan["input_mode"] == "resident"
    backing = sum(math.prod(shape) for shape in plan["raw_shapes"]) if resident else 0
    outputs = plan["output_axes"] + plan["output_slice_bonds"]
    result = {}
    for sector in coords([dims[e] for e in cuts]):
        fixed = dict(zip(cuts, sector))
        live, storage = {}, {}
        used = peak = backing
        copied = products = 0
        for op in plan["steps"]:
            kind = op["op"]
            if kind == "load":
                v = op["tensor"]
                assert v not in live
                axes = plan["leaf_axes"][v]
                shape = [dims[e] for e in axes]
                def get(idx):
                    indices = {**fixed, **dict(zip(axes, idx))}
                    return values(v, [indices[e] for e in raw[v]])
                live[v] = shape, [get(idx) for idx in coords(shape)]
                storage[v] = 0 if resident else math.prod(shape)
                used += storage[v]
                peak = max(peak, used)
            elif kind == "permute":
                v, order = op["tensor"], op["order"]
                shape, data = live[v]
                assert sorted(order) == list(range(len(shape)))
                live[v] = [shape[i] for i in order], permute((shape, data), order)
                if op["copy"]:
                    size = len(data)
                    peak = max(peak, used + size)
                    used += size - storage[v]
                    storage[v] = size
                    copied += size
                else:
                    assert order != sorted(order)
            else:
                assert kind == "contract"
                a, b, v = op["left"], op["right"], op["out"]
                m, k, n, shape = op["m"], op["k"], op["n"], op["out_shape"]
                _, left = live.pop(a)
                _, right = live.pop(b)
                assert len(left) == m*k and len(right) == k*n and math.prod(shape) == m*n
                live[v] = shape, [sum(left[i*k+l] * right[l*n+j] for l in range(k))
                                  for i in range(m) for j in range(n)]
                products += m*k*n
                storage[v] = m*n
                peak = max(peak, used + storage[v])
                used += storage[v] - storage.pop(a) - storage.pop(b)
        assert peak == plan["peak_elements"] and copied == plan["copied_elements_per_slice"]
        assert products * plan["sectors"] == plan["multiplications"]
        (shape, data), = live.values()
        for idx, value in zip(coords(shape), data):
            key = idx + tuple(fixed[e] for e in plan["output_slice_bonds"])
            result[key] = result.get(key, 0) + value
    direct = {}
    for all_idx in coords(dims):
        key = tuple(all_idx[e] for e in outputs)
        value = math.prod(values(i, [all_idx[e] for e in es]) for i, es in enumerate(raw))
        direct[key] = direct.get(key, 0) + value
    assert result == direct, (plan["input_mode"], outputs)


def main(slicer, planner, tmp):
    def plan(network, tree, mode=None):
        flags = ["--input-mode", mode] if mode else []
        result = json.loads(run([planner, *flags, network, tree]).stdout)
        assert result["schema"] == "fixed-tree-gemm-v3"
        assert result["input_mode"] == (mode or "on_demand")
        assert list(result)[-1] == "steps" and {"free_pack", "schedule", "task_order"}.isdisjoint(result)
        return result

    def filename(k):
        return f"in_slice{k:02d}.tree"

    net, tree = tmp / "net.txt", tmp / "in.tree"
    # Mixed dimensions, two open legs, and an input-layout permutation.
    net.write_text("linear scale\n6\n2 3 2 2 2 2\n4\n3 0 1 2\n3 1 3 5\n2 2 4\n2 3 4\n")
    tree.write_text("3\n0 3\n2 1\n2 0\n0\n")
    plain, refined = tmp / "base", tmp / "refined"
    flags = ["--attempts", 2, "--inner-steps", 3, "--screen-steps", 2]
    original = plan(net, tree)
    assert original == plan(net, tree, "on_demand")
    for args in (["--input-mode"], ["--input-mode", "both"],
                 ["--input-mode=resident", "--input-mode", "on_demand"]):
        bad = run([planner, net, tree, *args], False)
        assert "--input-mode" in bad.stderr and not bad.stdout
    for dest, opts in ((plain, []), (refined, ["-refine", 2])):
        p = run([slicer, net, tree, 3, dest, *flags, *opts])
        assert sorted(f.name for f in dest.iterdir()) == [filename(k) for k in range(4)]
        assert "cuts=3 round=0" in p.stderr
        if opts:
            assert "round=1" in p.stderr.split("cuts=3 round=0")[1]
        for k in range(4):
            result = plan(net, dest / filename(k))
            assert len(result["slice_bonds"]) == k
            resident = plan(net, dest / filename(k), "resident")
            for planned in (result, resident):
                execute(planned)
            if dest == plain:
                if k == 0:
                    assert result["steps"] == original["steps"]
                else:
                    assert result["slice_bonds"][:-1] == last_cuts
                last_cuts = result["slice_bonds"]
            else:
                assert result["multiplications"] <= plan(net, plain / filename(k))["multiplications"]
    run([slicer, net, tree, 2, plain, *flags], False)
    run([slicer, net, tree, 7, tmp / "invalid", *flags], False)
    # New counts keep the full stem of the input for this invocation.
    src, resumed = plain / filename(2), tmp / "resumed"
    original_cuts = plan(net, src)["slice_bonds"]
    run([slicer, net, src, 4, resumed, *flags])
    assert sorted(f.name for f in resumed.iterdir()) == [
        "in_slice02.tree", "in_slice02_slice03.tree", "in_slice02_slice04.tree"]
    assert (resumed / filename(2)).read_bytes() == src.read_bytes()
    assert plan(net, resumed / "in_slice02_slice04.tree")["slice_bonds"][:2] == original_cuts
    again = tmp / "resumed_again"
    run([slicer, net, resumed / "in_slice02_slice03.tree", 4, again, *flags, "-refine", 1])
    assert sorted(f.name for f in again.iterdir()) == ["in_slice02_slice03.tree", "in_slice02_slice03_slice04.tree"]
    run([slicer, net, src, 1, tmp / "below_start", *flags], False)
    # External tree: both a summed internal slice and an output-block slice.
    tree.write_text("3\n0 3\n2 1\n2 0\n2\n1 0.47712125472\n0 0.30102999566\n")
    external = tmp / "external"
    run([slicer, net, tree, 2, external, *flags])
    assert [f.name for f in external.iterdir()] == [filename(2)]
    dest = tmp / "plan.json"
    run([planner, net, tree, dest, "--input-mode=resident"])
    result = json.loads(dest.read_text())
    assert result == plan(net, tree, "resident")
    assert result["sum_slice_bonds"] == [1] and result["output_slice_bonds"] == [0]
    execute(result)
    run([planner, net, tree, dest], False)
    tree.write_text("3\n0 3\n3 1\n2 0\n0\n")
    run([planner, net, tree], False)
    # Interleaved shared axes force a copy. Open and contracted unit axes
    # must survive in the public operand permutations without changing GEMM cost.
    net.write_text("linear scale\n8\n2 2 2 2 1 1 2 3\n3\n6 2 0 3 1 4 5\n4 3 5 2 6\n2 7 6\n")
    tree.write_text("2\n0 1\n0 2\n0\n")
    unit = plan(net, tree)
    assert unit["copied_elements_per_slice"] > 0 and 4 in unit["output_axes"]
    execute(unit)
    execute(plan(net, tree, "resident"))
    # Single tensor and a dimension-one open index round trip.
    net.write_text("log scale\n2\n0 0.30102999566\n1\n2 0 1\n")
    tree.write_text("0\n0\n")
    single = plan(net, tree)
    assert single["output_axes"] == [0, 1] and single["steps"] == [{"op": "load", "tensor": 0}]
    execute(single)

    # Slicing an interior axis forces both strided operands to be packed.
    # These counters exceed 128 bits; never allocate the tensors in this test.
    d = 2_000_000_000
    net.write_text("linear scale\n8\n" + " ".join([str(d)] * 8)
                   + "\n2\n8 0 1 2 3 4 5 6 7\n8 0 1 2 3 4 5 6 7\n")
    tree.write_text(f"1\n0 1\n1\n3 {math.log10(d)}\n")
    huge = plan(net, tree)
    size = d**7
    op = huge["steps"][-1]
    assert op["op"] == "contract" and (op["m"], op["k"], op["n"]) == (1, size, 1)
    packs = [s for s in huge["steps"] if s["op"] == "permute"]
    assert len(packs) == 2 and all(s["copy"] and s["order"] == list(range(7)) for s in packs)
    assert huge["sectors"] == d
    assert huge["multiplications"] == d**8 and huge["copied_elements_per_slice"] == 2 * size
    assert huge["peak_elements"] == 3 * size
    assert plan(net, tree, "resident")["peak_elements"] == 2 * d**8 + 2 * size + 1
    net.write_text("log scale\n1\n0.1\n1\n1 0\n")
    tree.write_text("0\n")
    run([planner, net, tree], False)


if __name__ == "__main__":
    with TemporaryDirectory() as folder:
        main(sys.argv[1], sys.argv[2], Path(folder))
