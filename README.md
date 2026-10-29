# NestOpt

[English](README.md) | [简体中文](README.zh-CN.md)

**A Nested Optimizer for Tensor-Network Contraction Trees.**

NestOpt is a C++23 library for finding and optimizing tensor-network contraction orders. It takes a network's connectivity and bond dimensions, builds a contraction tree, and searches for an order with lower contraction cost.

The library plans contractions; it does not store tensor entries or perform the numerical tensor contractions.

## Features

- Initial-tree builders, including random, path, exact, random cluster coarsening, and recursive partitioning.
- Exact optimization of small windows and ordered optimization with a fixed leaf order.
- Composable window selection, rebuilding, backup, and restoration for local and nested optimization.
- Preprocessing, bond slicing, cost and tensor-size estimates.
- Contraction-order export and full-tree saving/loading for continued optimization.

The repository includes runnable one-level and two-level optimizers and example networks for PEPS, Sycamore, and Zuchongzhi.

## Quick Start

Requirements: CMake 3.22 or later, a C++23 compiler, and Make for the supplied presets. Dependency headers are bundled; no separate dependency checkout is needed.

Run these commands from the repository root:

```sh
cmake --preset profile
cmake --build --preset profile -j2
ctest --preset profile

./build-profile/one_level.out examples/one_level.option
```

This example optimizes the supplied 12-by-12 PEPS network and writes results under `output/one_level`.

The default internal cost domain is `LINEAR`. To use logarithmic arithmetic instead, configure, build, and test with the `profile-log` preset; its executables are in `build-profile-log/`. Input files may use either supported scale regardless of the internal cost domain.

By default, GCC and Clang builds use `-Ofast -march=native`. To disable fast-math and host-specific instructions, add `-DNESTOPT_ENABLE_NATIVE_FAST_MATH=OFF` to the configure command. In particular, disable this option when building a binary for a different CPU.

## Running the Optimizers

### One-Level Optimization

`one_level.out` repeatedly selects a small window and optimizes it with the exact solver. A new run uses the selected initial builder and keeps the best of `build_trials` candidates.

The supplied configuration uses LO(16): a target window size of 16 and 10,000 optimization steps.

```sh
./build-profile/one_level.out examples/one_level.option
```

### Two-Level Optimization

`two_level.out` selects a larger outer window and optimizes it through many small inner-window updates. Each outer trial starts from a random rebuild of that window; the result is accepted or the previous tree is restored.

The supplied configuration uses NLO(100,6): 1,000 outer steps with target window size 100, and 25,000 inner LO(6) steps per trial, with up to 5 trials per outer window.

```sh
./build-profile/two_level.out examples/two_level.option
```

Both examples use aggressive preprocessing by default for new runs and optimize the preprocessed window, keeping its fixed contractions intact. The load and resume configurations use the same optimization parameters; loading a contraction order does not restore preprocessing groups, whereas resuming a full snapshot preserves them. These are optimization runs rather than short smoke tests. Reduce the step count or set `time_limit_s` for a quick check.

### Configuration

Each option line has the format `name type value`. Types are `a` for strings, `i` for integers, `d` for doubles, and `l` for booleans (`0` or `1`). Comments begin with `#`. Paths are relative to the directory where the program is run.

For example:

```text
mode                 a new
tensor_file          a tn/peps12_12.txt
output_prefix        a output/my_run
seed                 i 4
size_0               i 16
step_0               i 10000
randomness           d 0.01
exact_connected      l 1
preprocess           a aggressive
```

Shared options:

| Option | Meaning | Default |
| --- | --- | --- |
| `mode` | `new`: start from a new tree; `load`: read a contraction order; `resume`: continue from a full-tree snapshot | `new` |
| `tensor_file` | Network input for `new` and `load` | `tn/peps12_12.txt` |
| `tree_input` | Contraction-order file for `load` | `result.tree` |
| `snapshot_input` | Full-tree file for `resume` | `result.snapshot` |
| `output_prefix` | Common prefix for output files | `result` |
| `seed` | Random seed | 4 |
| `builder` | Initial-tree builder: `random` or `rcc` | `random` |
| `build_trials` | Number of initial trees to build; retain the lowest-cost tree | 1 |
| `max_cluster_size` | RCC cluster growth limit; later singleton merging may exceed it | 4 |
| `cluster_beta` | RCC preference for nodes strongly connected to the current cluster | 6 |
| `seed_beta` | RCC seed preference; 0 samples seeds uniformly | 0.5 |
| `singleton_merge_beta` | RCC preference when merging singleton clusters | 100 |
| `size_0` | Exact window size, at least 3 | 16 for one-level; 6 for two-level |
| `step_0` | One-level steps, or inner steps per two-level trial | 10000 for one-level; 25000 for two-level |
| `randomness` | Randomness used by the exact solver | 0.01 |
| `exact_connected` | Require connected contractions in the exact solver | 1 |
| `preprocess` | Preprocessing mode for a new run: `none`, `bounded`, or `aggressive` | `aggressive` |
| `time_limit_s` | Optimization time limit in seconds; 0 means no time limit | 0 |

`none` leaves the input network unchanged. `aggressive` is the historical tensor-size reduction heuristic. `bounded` only contracts a tensor with exactly two distinct tensor neighbors. If the bond products to the target and other neighbor are $p$ and $q$, and the tensor's dangling-leg product is $o$, the contraction is allowed when $q o \le p$, up to a small floating-point tolerance. In the dense-FLOP model, each such fixed contraction bounds the possible increase of the globally optimal total cost by that contraction's own cost; it does not preserve the unconstrained optimum.

For example, `builder a rcc` and `build_trials i 8` build eight RCC candidates after one preprocessing pass. The four RCC parameters are unused with `builder=random`. These options affect only initialization in `mode=new`, not `load`, `resume`, inner random rebuilds, or `optimizer_trial`. Both programs share parameter parsing, common validation, tree initialization/loading, and result-file output in [run_common.hpp](source/run_common.hpp). Their optimizer-specific parameters, optimization loops, and curve formats remain in their respective `.cpp` files.

Additional options:

| Option | Applies to | Meaning | Default |
| --- | --- | --- | --- |
| `log_interval_s` | One-level | Seconds between curve records | 0.1 |
| `size_1` | Two-level | Outer window size, at least `size_0` | 100 |
| `step_1` | Two-level | Number of outer steps | 1000 |
| `optimizer_trial` | Two-level | Maximum trials per outer window | 5 |
| `accept_randomness` | Two-level | Randomness used by outer linear acceptance | 0.01 |

The one-level example records the initial state, then the first completed step in each `log_interval_s` period, and always the final step. Missed periods are not replayed. The time limit is checked after each complete one-level step or two-level outer step, so a run may exceed it by one update. Exact-solver cost grows rapidly with window size; increasing `size_0` can substantially increase runtime.

### Results and Continued Runs

Each run writes five files:

| File | Contents |
| --- | --- |
| `<output_prefix>.tree` | Final contraction order and any sliced bonds |
| `<output_prefix>.snapshot` | Full tree and network state, including preprocessing groups and slicing records |
| `<output_prefix>.csv` | Optimization curve and elapsed time; costs and tensor sizes are in log10 units |
| `<output_prefix>.option` | Effective configuration, including defaults |
| `<output_prefix>.preprocess.tsv` | Preprocessing contraction count, total preprocessing cost, final cost, and their log10 ratio |

Use a different output prefix to retain an earlier run's files.

To continue optimization from a snapshot, use `mode a resume` and set `snapshot_input`. The network file is not needed. To load a contraction order together with its original network, use `mode a load`, `tensor_file`, and `tree_input`. A contraction-order file does not store preprocessing groups.

Ready-to-run examples, following the corresponding new run:

```sh
./build-profile/one_level.out examples/one_level_resume.option
./build-profile/two_level.out examples/two_level_resume.option
```

Load examples are provided in [one_level_load.option](examples/one_level_load.option) and [two_level_load.option](examples/two_level_load.option).

On a resumed run, the step count specifies additional steps, the CSV starts at step 0, and the random generator starts from the configured seed. A snapshot does not preserve the generator state and must be loaded with the same internal cost domain.

## Using the C++ Library

Add the repository as a CMake subdirectory and link the header-only target:

```cmake
set(NESTOPT_BUILD_EXAMPLES OFF CACHE BOOL "")
set(NESTOPT_BUILD_TESTS OFF CACHE BOOL "")
add_subdirectory(path/to/nestopt nestopt-build)

add_executable(my_app main.cpp)
target_link_libraries(my_app PRIVATE nestopt::core)
```

The main objects are:

- `TensorNetwork`: bond dimensions and each tensor's bond IDs.
- `Tree`: the network, contraction tree, and slicing records.
- `TreeWindow`: a root and a set of descendant nodes that serve as the window's leaves, together with its internal nodes.
- `Agent`: builds and modifies a Tree, and runs optimizers on windows.

This minimal example builds and exports an initial contraction tree:

```cpp
#include "nestopt/agent.hpp"
#include "nestopt/builders/random.hpp"
#include "nestopt/preprocess/preprocess.hpp"
#include <iostream>
#include <random>

namespace ct = nestopt;

int main() {
    ct::TensorNetwork network;
    network.bond_dimensions = {2, 3, 4};
    network.node_indices = {{0}, {0, 1}, {1, 2}, {2}};

    ct::Tree tree(network);
    ct::Agent agent;
    std::default_random_engine rand(4);
    agent.work_on(tree);
    agent.build_tree(ct::NonPreprocess{}, ct::RandomBuilder{}, rand);

    std::cout << agent.compact_tree();
}
```

`agent.build_tree(preprocessor, builder, rand, build_trials)` accepts an optional positive trial count, defaulting to 1. Preprocessing runs once. Trials share the input subtrees, and only the winning candidate's new internal nodes are retained; ties keep the earlier tree. If any trial fails, the Tree remains unbuilt and retains the completed preprocessing for a retry.

For complete optimization loops, see [run_one_level.cpp](source/run_one_level.cpp) and [run_two_level.cpp](source/run_two_level.cpp). A custom optimizer runs through `agent.optimize(window, optimizer, cost, rand)` and can select and optimize subwindows through the same Agent.

Normally, obtain the main optimization window with `tree.preprocessed_window()`. `tree.global_window()` instead uses the original tensors as leaves. Without preprocessing, these windows have the same scope.

The low-level operations deliberately leave some data maintenance to the caller. In particular, exact and ordered write-back do not repair aggregate contraction-cost and memory caches or ancestors automatically. Before querying or saving those values, the enclosing optimizer must repair the relevant caches. `Agent` does not own its Tree; windows and backups must not outlive the Tree. See the [API Reference](docs/reference.md) for the complete contracts.

## Network and Tree Formats

A network contains bond dimensions and the bond IDs attached to each tensor, not the tensor entries. Node and bond IDs start at 0. Each bond may belong to one tensor (a dangling index) or two distinct tensors (a contracted index); hyperedges are not supported. A network must contain at least one tensor.

Network files begin with `linear scale` for integer dimensions or `log scale` for log10 dimensions, followed by dimensions and node indices. The full format and example datasets are described in [Tensor Networks](tn/README.md).

The exported `CompactTree` contains an ordered list of pairs. A pair `(a, b)` contracts tensor b into tensor a, retaining ID a for the result. For N original tensors, there are N-1 pairs. Optional slicing records give each sliced bond's original ID and log10 dimension. The `.tree` file stores this representation; `.snapshot` stores the full state needed to resume with preprocessing groups intact.

`agent.tree_cost()` reads the cached cost in the selected LINEAR/LOG domain. `agent.tree_memory()` reads the cached maximum tensor size and returns its actual element count, not bytes or total live memory. After slicing, tree cost refers to one slice; total work also includes the product of the sliced bond dimensions.

## License

This library and the bundled `net` and `utilities` sources are licensed under the GNU General Public License, version 3 or (at your option) any later version (`GPL-3.0-or-later`). See [LICENSE](LICENSE).
