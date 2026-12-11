# NestOpt

[![Version v1.2](docs/badges/version.svg)](https://github.com/IAI-USTC-Quantum/NestOpt/tree/v1.2) [![C++23](docs/badges/cpp.svg)](#quick-start) [![Dataset: 38 tensor networks](docs/badges/dataset.svg)](tn/README.md#available-networks)

[English](README.md) | [简体中文](README.zh-CN.md)

NestOpt searches for tensor-network contraction orders that require fewer scalar multiplications. Its core algorithm, **nested local optimization (NLO)**, randomly selects a large subtree of the current contraction tree and optimizes it as follows:

1. Build a new contraction order for the selected subtree at random.
2. Optionally apply simulated annealing (SA) to the rebuilt subtree.
3. Refine the candidate with local optimization (subtree reconfiguration) on smaller windows.

By accepting or rejecting the resulting candidate as a whole, NLO can replace a large subtree in a single update without solving it exactly.

We compare the solvers end to end on four tensor networks. The first two are projected entangled-pair states (PEPS): a 24 × 24 square lattice with bond dimension 4 and a 10 × 10 × 10 cubic lattice with bond dimension 2. The other two come from a 53-qubit Sycamore circuit with 16 cycles and an 83-qubit Zuchongzhi circuit with 32 cycles.

On each network, we give NestOpt v1.0 and v1.2, Cotengra HyperOptimizer (with and without SA), and TNCO the same search budgets on one CPU core. Each point shows the percentage of 96 runs that return a tree meeting the panel's contraction-cost target within budget. NestOpt v1.2 reaches the target more often than v1.0 at 19 of the 20 network-budget combinations; the two versions tie at 95/96 on the square PEPS at 200 s.

![Success rate versus single-core search budget on square and cubic PEPS, Sycamore-53, and Zuchongzhi-83. Green circles show NestOpt v1.0, blue plus signs show NestOpt v1.2, and the other four curves show the Cotengra and TNCO baselines.](docs/figures/solver_success_rates.png)

## Quick Start

Clone the repository and enter its root directory:

```sh
git clone https://github.com/IAI-USTC-Quantum/NestOpt.git
cd NestOpt
```

Run all remaining Quick Start commands from this `NestOpt/` directory. Building requires CMake 3.22 or later, Make, and a C++23 compiler. The C++ dependencies are included.

```sh
cmake --preset profile
cmake --build --preset profile --target nestopt nestopt-slice nestopt-plan
./build-profile/nestopt tn/peps12_12.txt 5 > peps12.tree
```

This gives NestOpt five seconds to find a contraction order for the supplied 12×12 PEPS with bond dimension 4. The order goes to `peps12.tree` ([tree file format](docs/usage.md#network-and-tree-formats)); the terminal reports `final_log10_F`, the base-10 logarithm of the scalar multiplication count for that order.

To run your own network, replace `tn/peps12_12.txt` with your [network file](tn/README.md#file-format) and `5` with a budget of at least one second. For a small input you can check by hand, see the [three-matrix example](examples/matrix_chain.txt). Run `./build-profile/nestopt --help` for the optional seed and output path.

### Slicing with `nestopt-slice`

When a contraction needs too much memory, slicing can break it into smaller, independent tasks. For an internal bond of dimension *d*, fix its index to each of its *d* values in turn. The resulting contractions can run in parallel, and their sum gives the original result.

Starting from `peps12.tree`, this command selects two bonds one at a time and reoptimizes the tree with NLO after each cut. It saves a tree for each cut count (0, 1, and 2) in `cuts/`.

```sh
./build-profile/nestopt-slice tn/peps12_12.txt peps12.tree 2 cuts --attempts 5 --inner-steps 100
```

### Execution plans with `nestopt-plan`

A contraction tree specifies which tensors to contract together. An execution plan also specifies how to arrange their indices, which tensor is the left or right operand of each matrix product, and when to perform the copies and multiplications.

`nestopt-plan` takes the original network and a tree and writes one [JSON execution plan](docs/plan_format.md): network and cost information first, then the `load`, `permute`, and `contract` steps in execution order. The default, `--input-mode on_demand`, assumes input slices are loaded as needed. The example below uses `resident` because all original inputs are kept in memory. The same plan applies to every subtask; to plan the unsliced contraction, use `peps12.tree` instead.

```sh
./build-profile/nestopt-plan --input-mode resident tn/peps12_12.txt cuts/peps12_slice02.tree peps12.plan.json
```

## How NestOpt Chooses a Search

NestOpt first absorbs eligible neighboring tensors. The number of tensors left determines which search it runs:

| Tensors after reduction, n | Search sequence |
| --- | --- |
| n < 20 | Exact tree search |
| 20 ≤ n < 60 | Greedy → SA-fast → LO(16) |
| 60 ≤ n < 120 | Greedy → SA-fast → NLO(50,6) |
| 120 ≤ n < 240 | Greedy → SA-fast → NLO(100,SA+6) |
| 240 ≤ n < 360 | Greedy → SA-fast → NLO(200,SA+6+8) |
| 360 ≤ n < 480 | Greedy → SA-fast → NLO(100,SA+6) → NLO(300,SA+6+8) |
| n ≥ 480 | Greedy → SA-fast → NLO(100,SA+6) → NLO(400,SA+6+8) |

Greedy is the randomized initial-tree builder. SA-fast is simulated annealing with fast cooling; LO and NLO are local and nested local optimization. For example, NLO(200,SA+6+8) rebuilds a window of up to 200 tensors and refines it with SA followed by converged LO(6) and ceiling-gated LO(8). Later stages run only if time remains.

## Documentation

- [User guide](docs/usage.md): installation, individual optimizers, configuration, and resuming runs.
- [Slicing and execution plans](docs/usage.md#slicing-and-execution-plans) with `nestopt-slice` and `nestopt-plan`.
- [Algorithm guide](docs/algorithms.md): tree construction, optimization, preprocessing, and slicing.
- [C++ API](docs/reference.md) and [CMake integration example](docs/usage.md#using-the-c-library).
- [Network format and sample networks](tn/README.md) and [search-history format](docs/output_format.md).

## License

[GNU General Public License, version 3 or later](LICENSE).
