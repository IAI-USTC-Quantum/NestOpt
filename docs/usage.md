# NestOpt User Guide

[English](usage.md) | [简体中文](usage.zh-CN.md) | [Quick Start](../README.md)

Run the examples below from the repository root. Use `nestopt` to find a tree, `nestopt-slice` to cut bonds and reoptimize that tree, and `nestopt-plan` to turn a selected tree into an execution plan.

## Build and Install

To build and install the three public commands without building the research programs:

```sh
cmake --preset profile
cmake --build --preset profile --target nestopt nestopt-slice nestopt-plan
cmake --install build-profile --prefix "$HOME/.local"
"$HOME/.local/bin/nestopt" --help
```

Add `$HOME/.local/bin` to `PATH` to run `nestopt` from any directory. To also build the individual programs described below and run the tests:

```sh
cmake --build --preset profile -j2
ctest --preset profile
```

## Inputs and Results

The syntax is `nestopt NETWORK SECONDS [SEED [OUTPUT.tree]]`; the default seed is 1. With no output file, the contraction order goes to stdout. Diagnostics always go to stderr. The legacy name `solver.out` is still built with the examples and runs the same solver.

```sh
./build-profile/nestopt examples/matrix_chain.txt 1 1 chain.tree
```

The [input](../examples/matrix_chain.txt) describes three matrices of shapes 2×3, 3×4, and 4×5. Multiplying the first two before the third takes `2×3×4 + 2×4×5 = 64` scalar multiplications, so `final_log10_F` is about 1.80618. The tree file begins with the number of contractions, followed by pairs `(a,b)` of active tensors to contract. Each result keeps ID `a`; the final `0` means no bonds were sliced.

## Slicing and Execution Plans

Starting with `chain.tree` from the preceding example:

```sh
./build-profile/nestopt-slice examples/matrix_chain.txt chain.tree 2 cuts -refine 2
./build-profile/nestopt-plan examples/matrix_chain.txt cuts/chain_slice02.tree chain.plan.json
```

`nestopt-slice NETWORK INPUT.tree MAX_CUTS OUTPUT_DIR` writes one tree per total slice count to a new or empty directory. In the example, the files are `chain_slice00.tree`, `chain_slice01.tree`, and `chain_slice02.tree`. After each greedy bond choice it runs NLO(100,6), keeps the best tree found, and uses that tree to choose the next bond. The defaults are 600 NLO attempts per searchable component and 25,000 inner LO(6) steps; use `--attempts` and `--inner-steps` to change them.

To continue from an already sliced tree, pass the **original network** and that tree. The starting count comes from the tree's bond list, not its filename. For example, starting from `peps_slice03.tree` with `MAX_CUTS=5` writes `peps_slice03.tree`, `peps_slice03_slice04.tree`, and `peps_slice03_slice05.tree` to the new directory. Each new count is appended to the input stem for that run. The sequential sweep retains the three existing cuts; `-refine` may later replace them while keeping the count fixed at each level.

With `-refine`, the **entire sequential sweep finishes first**. Each round adjusts the bonds independently at each fixed count: undo one cut, rank replacement bonds by total contraction cost, screen the best ten with LO(12), and run NLO on the winner. Keep only improvements and repeat the fixed-count sweep until none is accepted. Each adjusted tree then offers a candidate to each adjacent count by adding or removing one bond and reoptimizing. At each count the lowest **total** cost (cost per slice times the number of slices) wins. These winners start the next round. There are two rounds by default; use `-refine 3` for three. Only improved files are replaced; no first-pass or per-round copies are kept. `--screen-steps` sets the LO screening budget (default 10,000), and `--seed` sets the random seed (default 1).

`nestopt-plan [--input-mode on_demand|resident] [--batch-layout outermost|strided] NETWORK INPUT.tree [OUTPUT.json]` keeps the tree and sliced bonds fixed and chooses input permutations, left/right operands, and the order of (batched) matrix products and required copies. It writes a single schedule to stdout or to a new JSON file; it does not allocate or contract the tensors. Ordinary networks emit `fixed-tree-gemm-v3`; networks with hyperedges or open output hyperedges emit `fixed-tree-gemm-v4` with batch sizes `b` and `--batch-layout` (`outermost` by default, or `strided` for strided-batch zero-copy views). See the [execution-plan format](plan_format.md) for a complete worked example.

- `raw_legs`, `raw_shapes`, and `dimensions` describe the original row-major inputs. For each slice assignment, fix the listed `slice_bonds` on those inputs; `leaf_axes` gives the remaining index order. The same plan applies to all `sectors` assignments. Sum over `sum_slice_bonds` (internal indices); assemble separate output blocks for `output_slice_bonds` (open indices).
- Use `--input-mode on_demand` (default) when input slices are loaded as needed, or `--input-mode resident` when all original inputs stay in memory. The header reports the chosen mode, total scalar multiplications, copied elements per sector, and peak live elements per sector. The peak includes permutation copies but excludes backend workspace and buffers for combining sectors.
- Execute `steps`, the last field, from first to last. A `load` accesses an input. A `permute` gives the tensor ID, axis order, and whether to copy or just take a view. A `contract` multiplies the prepared operands using the specified matrix sizes and writes the result under a new ID.

## Solver Budget

The minimum budget is **1 second**, including bounded reduction, one randomized Greedy build and search.
Below 20 remaining tensors the solver uses deterministic exact search; on timeout it returns the incumbent and reports `exact=time_limit`.
Otherwise it times 1,000 rotations at (T=1) and continues from that tree. SA-fast can spend up to half the remaining
time cooling to 0.05 and keeping the best of a final 10,000 cold attempts. The full cooling cap is `round(n^3/5)`;
there is no quarter-length minimum. LO or NLO uses the time left. After full-tree SA, reduced components of
240–359 tensors go directly to a 200-leaf window. Components of 360–479 or at least 480 tensors first use
NLO(100,SA+6) for up to 5 or 10 seconds, respectively; if time remains, they continue from the best tree with
a 300- or 400-leaf window. In NLO(100,SA+6), each candidate runs 50,000 rotations at `T=1`, 50,000 cooling
to `T=0.05`, and 2,000 LO(6) attempts followed by 2,000-attempt chunks until the window `log10(F)` drop is below
`0.01` (capped at 48,000 attempts). In each large window of target size `N = 200`, `300`, or `400`, a candidate
undergoes `5000*N` rotations at `T=1` and another `5000*N` cooling to `T=0.05`, then 8,000 LO(6) attempts
followed by 2,000-attempt chunks until `log10(F)` drops by less than `0.01` (capped at 48,000). If the window
cost is within `+1.0` in `log10(F)` of the outer acceptance ceiling, it then runs LO(8) in 1,000-attempt chunks
until the drop is below `0.01` (capped at 24,000). Size tiers and the C++ entry point are in
[solver.hpp](../include/nestopt/solver.hpp). The program reports rotation counts, attempts, time and best cost per refinement stage on stderr;
without an output path the full contraction order is written to stdout. It does not restart.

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

The supplied configuration uses NLO(100,6): 1,000 candidate attempts with target window size 100, and 25,000 inner LO(6) steps per attempt, with up to 5 attempts per outer window. Accepted and rejected candidates both count as one step. The budget can end partway through a window's trials.

```sh
./build-profile/two_level.out examples/two_level.option
```

Both examples use unbounded preprocessing by default for new runs and optimize the preprocessed window, keeping its fixed contractions intact. The load and resume configurations use the same optimization parameters; loading a contraction order does not restore preprocessing groups, whereas resuming a full snapshot preserves them. These are optimization runs rather than short smoke tests. Reduce the step count or set `time_limit_s` for a quick check.

### FLOPs and transfer pilot

`transfer.out` refines a supplied connected tree using LO or NLO. It scores each
merge `A,B -> C` by its scalar multiplication count plus
`alpha * (3*size(A) + 3*size(B) + size(C))`, with sizes in elements.
This assumes both inputs are copied before multiplication; it is not a measured
GPU traffic count. The output tree is the best by this score, including step
zero. Set `alpha=0` for the FLOP-only control. The next two arguments are the
random seed and the time budget in seconds.

```sh
./build-profile/transfer.out network.txt start.tree lo.tree 152.78 1 100 lo 16
./build-profile/transfer.out network.txt start.tree nlo.tree 152.78 1 100 nlo 100 6 25000
./build-profile/transfer.out network.txt nlo.tree continued.tree 152.78 1 100 nlo-sa 200 10 1000000 4000
```

In the third command, each candidate runs one million constant-temperature (`T=1`) rotations scored by local FLOPs, then 4,000 LO(10) updates from the terminal SA state. LO and the outer NLO search use the joint objective.

### Simulated Annealing

`simulated_annealing.out` uses uniform internal-edge NNI proposals and Metropolis acceptance. Each proposal exchanges one of an internal node's two children with its sibling. The complete rotation window is rooted at their parent (`upper`), which is checked by the common root filter below. With `sa_connected=1`, both old and new local contractions must share indices; invalid attempts are rejected without resampling. Fixed outer products elsewhere in the tree are allowed.

```sh
./build-profile/simulated_annealing.out examples/simulated_annealing.option
```

Individual rotations remain direct kernel calls. `AnnealingOptimizer` in `reference_optimizer/annealing.hpp` runs one temperature segment, configured by its initial/final temperatures and per-attempt `cooling_factor`. Equal endpoints give a fixed-temperature run. The program composes three calls: hot warmup, cooling, and a final-temperature hold, continuing the same live tree and RNG across stages. New SA runs default to `preprocess=none`. The same `mode=load` and `mode=resume` options allow comparisons from a saved initial tree.

| Option | Meaning | Default |
| --- | --- | --- |
| `sa_initial_temperature` | Temperature on the first attempt, in log10-cost energy units | 0.1 |
| `sa_final_temperature` | Final-temperature floor; `0 < final <= initial`, or both endpoints zero | 0.0001 |
| `sa_total_steps` | Total rotation attempts per run, including rejected and invalid moves | 100000 |
| `sa_warmup_steps` | Initial attempts held at the highest temperature, included in the total | 0 |
| `sa_hold_steps` | Attempts held at the final temperature after cooling, included in the total | 0 |
| `sa_energy` | Metropolis score: log10 of global (active-region) FLOPs or of the two changed merge FLOPs (`local`) | global |
| `sa_return_state` | `best`: track and restore the best only in the final-temperature hold; `terminal`: no best tracking or backups | best |
| `sa_output` | Enable progress output | 1 |
| `log_interval_steps` | If positive, sample every N attempts within each stage instead of by elapsed time; endpoints are also recorded | 100000 |
| `sa_save_interval_s` | Periodically overwrite the live `.checkpoint.tree`; 0 disables periodic saves | 0 |
| `sa_save_phase_trees` | Save cooling boundaries as `.warm.tree` and `.cool.tree`, plus `.hold.tree` and `.terminal.tree` at completion, before best restoration | 1 |
| `time_limit_s` | Optional time limit in seconds; zero lets the schedule finish | 0 |
| `sa_connected` | Require shared indices in both new local contractions | 1 |

Cooling receives `sa_total_steps - sa_warmup_steps - sa_hold_steps` attempts. With no warmup it includes both temperature endpoints; a single cooling attempt uses the initial temperature. With warmup it starts one cooling increment below the initial temperature. The last stage keeps running at the final temperature. Zero-length stages are skipped. A time limit may interrupt any stage without rescaling it. Attempts in each stage are allocated separately among iterative components using the usual size-squared weighting and uniform floor; exact or trivial components need none. Warmup and cooling never track or restore best. With `sa_return_state=best`, the hold tracks best from its entry state onward and restores it at the end; if no hold runs, the current terminal state is returned and reported as `terminal`. With local energy, untracked stages defer aggregate-cache repair until output, saving or return. Phase saves use the live states, including the input as `.warm.tree` when warmup is zero.

Resuming starts a new schedule from the saved tree. The binary `.bin` records the start, periodic samples, phase boundaries and the selected `best` or `terminal` state; each sample is flushed immediately. Attempts use uint32; current log10 cost, weight, elapsed time and temperature use float32. Phase/event and proposal/acceptance flags are also retained, without repeated best values. The reader reconstructs `total_steps` across components; see [the format and readers](output_format.md). The `.annealing.tsv` summary retains full-precision initial/best/final costs, rotation statistics, best step, search time, time-to-best and selected-state policy; untracked best costs are `nan`. Output and saving are independent; disabling progress does not disable final result files. The defaults are examples, not tuned benchmark settings.

### Disconnected Networks

With `require_connected_output l 1` (default), all four programs prepare the input as a **component-separated contraction tree** before optimizing its connected components separately using the same Agent. Internal outer products are removed so that each component occupies a complete subtree containing only connected contractions; unavoidable cross-component outer products remain at the top. Preparation is deterministic and does not consume optimizer random numbers. Window sizes are capped by the current component's working-frontier size.

`require_connected_output l 0` retains a whole-tree search without component allocation or mandatory output repair. Each optimizer's `connected` option is checked against its current window tag, not this output policy. A connected optimizer requires a true tag; an unrestricted optimizer may leave a false tag. With the output requirement enabled, the outermost call repairs its window before returning. Nested calls may temporarily contain outer products.

Before the initial cost and search snapshot are recorded, filtered mode joins component outputs smallest-first by tensor element count, including dangling indices: merge the two smallest outputs, then reinsert their product. Already component-separated interiors are unchanged; the top is then fixed during search. Components of size 3 through 16 use one whole-component exact update with zero randomness instead of LO, NLO, SA, or Forest iterations; larger components retain the selected search. The exact update repairs component and ancestor cost caches before reporting. `TIMER::BudgetTimer` splits `time_limit_s` between components using `rho/K + (1-rho)*size_i^2/sum(size_j^2)`, where `rho=component_floor_fraction` defaults to 0.1. Here size is the number of working-frontier tensors, not output elements; components of size 1 or 2 need no search and receive no budget. Each timer starts when its component begins. Existing iteration caps remain active; zero steps or an already exhausted budget skip the update, and time limits do not interrupt an exact solve. `.components.tsv` records the selected method, allocations and actual elapsed times; CSV rows include `component`, with full-tree costs and elapsed time from the start of the current run.

With root filtering enabled, NLO acceptance and SA's `log10(cost)` energy use the largest connected ancestor of the selected root within the active window. Under a whole-tree view, this is the component cost, including frozen preprocessing. With filtering disabled, they use the active whole-tree cost. Logs, final results and restart selection always use full-tree cost; NLO's `before_acceptance_cost_log10` and `proposed_acceptance_cost_log10` additionally show the acceptance objective for local trials. Library loading itself preserves the input order; programs call `prepare_connected_search` afterwards, including on resume. Library callers should also prepare the tree after slicing if its components change. Frozen frontier subtrees are not unfolded: an outer product hidden inside one is reported as an error. Keep the optimizer's default `connected=true` to preserve connected component interiors during search.

### Shared Restart Policy

All four programs support `restarts`, independently of the optimizer. It counts **additional complete searches**: `restarts i 0` runs once, and `restarts i 2` runs three times. Initialization happens once. Each restart restores that same input tree, preserves preprocessing and slicing, and continues the seeded random stream without reseeding. It does not rerun the builder or continue from the previous result. The program exports the lowest-cost result across the complete searches, retaining the first on a tie.

Each restart repeats all component searches from the same prepared tree. Each restart receives a fresh step budget. `time_limit_s` is the total time allocation per restart. Zero disables the time limit for LO, NLO and SA; Forest requires a positive budget. `.restarts.tsv` records full-tree initial/final/best costs and per-run/cumulative elapsed time, excluding initialization. The exported tree is the best complete run, not necessarily the last one.

### Forest Reconfiguration

`nestopt/reference_optimizer/` provides `LocalOptimizer`, `NestedOptimizer`, `AnnealingOptimizer`, and `ForestOptimizer<Optimizer>`. Each owns `stop.max_steps` and `stop.time_limit_s`; counters and clocks restart on each call, and either configured limit can stop it. Forest treats each child optimizer call as atomic, without dividing time or changing the child's stop condition.

```cpp
#include "nestopt/reference_optimizer/forest.hpp"
#include "nestopt/reference_optimizer/local.hpp"

nestopt::LocalOptimizer local;
local.size = 6;
local.stop.max_steps = 100;
nestopt::ForestOptimizer forest(local);
forest.options.num_trees = 8;
forest.stop = {{}, 60.};
agent.optimize(window, forest, window.window_cost(), rand);
const auto& result = forest.result;
```

Every candidate owns its Tree, Agent, optimizer state and random stream. Forest ranks returned trees and writes the best back into the original window. Its `stop.max_steps` counts child calls; completed generations are reported separately. Child optimizers and forest each have independent `callbacks.output`, `callbacks.save`, and `*_interval_s`. Callbacks receive progress, the actual Agent and an `OptimizerIdentifier`: empty for standalone calls, or a zero-based `{generation, tree}` path in a forest, with another entry for nested forests. Use the supplied Agent rather than capturing the original tree, and do not mutate it. See the [reference](reference.md#generic-serial-forest).

```sh
./build-profile/forest.out examples/forest.option
```

`forest.out` constructs an ordinary `LocalOptimizer` and passes it to `ForestOptimizer` in `source/run_forest.cpp`. Every candidate uses `RandomRootChooser`, `RandomExpander` and fixed `randomness=0.01`, without window caching, root reactivation or per-candidate strategy switching. Library users can still pass other strategies at construction, for example `LocalOptimizer local(FlopsRootChooser{}, BFSExpander{});`. Time-based stopping need not reproduce the update count with a fixed seed.

| Option | Meaning | Default |
| --- | --- | --- |
| `forest_num_trees` | Candidate searches per generation | 8 |
| `forest_keep_fraction` | Retain `max(1, floor(num_trees * fraction))` parents | 0.5 |
| `forest_subtree_size` | Target effective-leaf count | 10 |
| `forest_subtree_maxiter` | Maximum local window updates per candidate and generation | 100 |
| `forest_connected` | Restrict local solves to connected contractions | 1 |

The former `forest_subtree_search`, `forest_subtree_weight` and `forest_subtree_weight_pwr` options have been removed. Strategies are fixed when constructing Local; omit these options from existing input files.

New runs default to `preprocess=none`; `new`, `load`, `resume`, and shared `restarts` work as in the other programs. Forest checks its own deadline between child calls. Each child runs independently up to `forest_subtree_maxiter` local updates. An expired deadline prevents the next child call, without completing the final generation; completed candidates still participate in best selection. An in-flight child is not interrupted, so actual runtime can exceed the configured limit. The CLI has no `forest_generations` input.

`.forest.tsv` reports local window updates, solved windows, completed candidate batches/generations, best step and time-to-best. Only full generations are counted; a partial final generation contributes to the batch count. CSV `step` counts updates within a candidate batch; `total_steps` sums them over the current search. Best and time-to-best are measured over returned candidate states. `run`, `generation`, `tree` and `parent_rank` are zero-based.

The population structure follows [Cotengra's forest reconfiguration](https://cotengra.readthedocs.io/en/latest/trees.html#subtree-reconfiguration), checked against the locally pinned 0.8.3 source. This is our implementation, not a call to Cotengra. Our stopping rule uses time rather than a preset generation count; population generations are distinct from the shared `restarts`. Candidate updates now use random LO rather than Cotengra's subtree reconfiguration; implementation differences also include the C++ exact kernel, RNG and serial execution. The objective is FLOPs. Defaults are runnable examples; tuning and performance/equivalence comparisons against the official implementation remain separate work.

### Cotengra-Rule Comparisons

The existing LO, NLO, SA and Forest-LO remain in `reference_optimizer/`. Only the new Cotengra-rule implementations live in `comparison_optimizer/`: `CotengraSubtreeOptimizer`, `CotengraForestOptimizer`, and `CotengraAnnealingOptimizer`. They are C++ ports of the FLOP-search rules checked against Cotengra 0.8.3, not calls to the official Python/Rust package.

```sh
./build-profile/cotengra.out examples/cotengra_forest.option
./build-profile/cotengra.out examples/cotengra_sa.option
```

Use `algorithm a forest` or `algorithm a sa`. Forest restores weighted root selection, frontier caching with root exclusion on a hit and full candidate-list restoration after an exact solve, per-candidate strategy sampling, and a fixed generation count. SA uses BFS sweeps, local two-contraction log2-FLOP energy and geometric cooling; it returns its final state. The existing Forest-LO and SA search policies are unchanged.

Both examples use no preprocessing and finish their configured counts (`time_limit_s=0`). For paired comparisons, use `mode a load` with the same saved `tree_input`. `.comparison.tsv` separates initial, returned and historical-best costs, time-to-best, elapsed search time and work count. `.tree` saves the returned state; `.best.tree` saves the historical best separately. The forest example sets `secondary_weight=0` for pure FLOPs; the default `0.001` matches Cotengra's secondary size/write score. See [comparison details and supported scope](reference.md#cotengra-rule-comparison-optimizers).

The 2026-11-04 alignment fixes the audited SSA-cache and greedy candidate differences. Subtree caches now use logical SSA node IDs, inherited by copied trees and refreshed for rebuilt intermediates. Greedy follows cotengrust 0.2.1's initial per-bond candidates and subsequent distinct-neighbor updates, ignoring dimension-one bonds for search. The repeated official-rule checks include cache invalidation, greedy sampling, SA moves/energy/cooling and Forest population selection. This is a native rule-level implementation, not an identical seeded-path or timing reproduction of the official package; see the [audit scope](reference.md#rule-audit-2026-11-04).

All five CLI entry points now initialize their RNG through the shared `seed_seq` helper in `run_common.hpp`, avoiding correlated first draws from consecutive user seeds. Seed numbers and optimizer APIs are unchanged, but trajectories for an old seed change. Historical results are not overwritten. Paired comparisons must load the same saved starting tree, rather than rely on matching seed numbers alone.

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
preprocess           a unbounded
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
| `restarts` | Additional complete searches from the same initial tree | 0 |
| `builder` | Initial-tree builder: `random`, `greedy`, or `rcc` | `random` |
| `build_trials` | Number of initial trees to build; retain the lowest-cost tree | 1 |
| `greedy_costmod` | Greedy relative weight of removed tensor sizes; finite and positive | 1 |
| `greedy_temperature` | Greedy Gumbel perturbation strength; 0 is deterministic | 0 |
| `max_cluster_size` | RCC cluster growth limit; later singleton merging may exceed it | 4 |
| `cluster_beta` | RCC preference for nodes strongly connected to the current cluster | 6 |
| `seed_beta` | RCC seed preference; 0 samples seeds uniformly | 0.5 |
| `singleton_merge_beta` | RCC preference when merging singleton clusters | 100 |
| `size_0` | Exact window size, at least 3 | 16 for one-level; 6 for two-level |
| `step_0` | One-level steps, or inner steps per two-level trial | 10000 for one-level; 25000 for two-level |
| `randomness` | Randomness used by the exact solver | 0.01 |
| `exact_connected` | Require connected contractions in the exact solver | 1 |
| `require_connected_output` | Require a component-separated tree, prepare the top, then search components separately; 0 uses unrestricted whole-tree search | 1 |
| `preprocess` | Preprocessing mode for a new run: `none`, `bounded`, or `unbounded` | `unbounded` for LO/NLO; `none` for SA/Forest |
| `time_limit_s` | Total optimization time allocation per restart, in seconds; Forest requires a positive value; LO, NLO and SA use 0 for no time limit | 0 |
| `component_floor_fraction` | Fraction of time shared uniformly among searchable components; the rest is size-squared weighted | 0.1 |

`none` leaves the input network unchanged. `unbounded` is the historical tensor-size reduction heuristic. `bounded` contracts tensors with one or two distinct tensor neighbors. If the bond products to the target and other neighbor are $p$ and $q$, and the tensor's dangling-leg product is $o$, the contraction is allowed when $q o \le p$, up to a small floating-point tolerance. With only one neighbor, $q=1$, so the condition is $o\le p$; this includes initial-state tensors with no dangling legs. A dimension-one bond alone does not qualify as a connected absorption. In the dense-FLOP model, each such fixed contraction bounds the possible increase of the globally optimal total cost by that contraction's own cost; it does not preserve the unconstrained optimum.

For example, `builder a rcc` and `build_trials i 8` build eight RCC candidates after one preprocessing pass. The four RCC parameters are used only with `builder=rcc`. These options affect only initialization in `mode=new`, not `load`, `resume`, inner random rebuilds, or `optimizer_trial`. All five programs share parameter parsing, common validation, tree initialization/loading, the restart policy, and result-file output in [run_common.hpp](../source/run_common.hpp). Their optimizer-specific parameters, optimization loops, and curve formats remain in their respective `.cpp` files. `size_0`, `step_0`, `randomness`, and `exact_connected` apply only to LO/NLO; SA uses the per-attempt schedule above, and Forest uses its own local-solve settings.

`builder a greedy` uses the [Cotengra Greedy scoring convention](https://cotengra.readthedocs.io/en/latest/autoapi/cotengra/pathfinders/path_basic/index.html): `s = S_AB / greedy_costmod - greedy_costmod * (S_A + S_B)`, where `S` counts tensor elements, including dangling legs. At zero temperature it selects a minimum-score connected pair. At positive temperature it uses `sign(s) * ln(abs(s)) - greedy_temperature * Gumbel`, with the zero-score term defined as 0. Each candidate retains its perturbation until an endpoint is merged; this is not fresh softmax sampling over all pairs at every step. Following cotengrust 0.2.1, parallel bonds generate separate initial candidates, but a newly formed tensor adds one candidate per distinct neighbor. Dimension-one bonds do not connect search components; the source network and its cost accounting are preserved. Component outputs are joined smallest-first. No general preprocessing is performed inside the builder; use `simplify=False` in the official baseline.

The two Greedy parameters remain fixed across `build_trials`; this is not a hyperparameter tuner. Positive temperature gives different candidate trees, while zero temperature repeats the same deterministic build. The builder is a native implementation of the scoring rule, not a seeded-path reproduction of Cotengra. To build and save a tree without optimization:

```sh
./build-profile/one_level.out examples/greedy.option
```

For random-greedy, set `greedy_temperature d 0.5` and, for example, `build_trials i 8`. These are illustrative settings, not tuned defaults.

Additional options:

| Option | Applies to | Meaning | Default |
| --- | --- | --- | --- |
| `log_interval_s` | LO, NLO, SA and Forest | Minimum seconds between curve records | 0 for LO/NLO; 0.1 otherwise |
| `log_interval_steps` | LO and NLO | Sample every N candidate attempts; best tracking still runs on every update | 1 |
| `size_1` | Two-level | Outer window size, at least `size_0` | 100 |
| `step_1` | Two-level | Total candidate attempts, including rejected candidates | 1000 |
| `optimizer_trial` | Two-level | Maximum trials per outer window | 5 |
| `accept_randomness` | Two-level | Randomness used by outer linear acceptance | 0.01 |

LO and NLO record every candidate attempt by default, including rejections. Initial and final states are always recorded, even with sampling enabled. Binary records contain the explicit attempt number, current cost, weight, elapsed time and acceptance; NLO also records the window number and the previous cost if accepted or proposed cost if rejected. Best values are not repeated in the trajectory: a separate `.best.tsv` stores the latest full-precision best, its `best_attempt` and encounter time, without additional tree saves. See [the binary format](output_format.md) for readers and sampling options. NLO checks its step and time limits before each candidate, without interrupting the inner optimizer. A time limit can therefore be exceeded by one in-flight candidate. Exact-solver cost grows rapidly with window size; increasing `size_0` can substantially increase runtime.

### Results and Continued Runs

Each run writes the following files; SA also writes `.annealing.tsv`, and Forest writes `.forest.tsv`, as described above:

| File | Contents |
| --- | --- |
| `<output_prefix>.tree` | Final contraction order and any sliced bonds |
| `<output_prefix>.snapshot` | Full tree and network state, including preprocessing groups and slicing records |
| `<output_prefix>.bin` | LO/NLO/SA binary trajectory; explicit attempts, float32 log10 costs/weights and time; SA also records temperature and phase |
| `<output_prefix>.best.tsv` | LO/NLO latest best numbers and the attempt/time where that best was encountered |
| `<output_prefix>.csv` | Other drivers' optimization curves and elapsed time; costs and tensor sizes are in log10 units |
| `<output_prefix>.option` | Effective configuration, including defaults |
| `<output_prefix>.preprocess.tsv` | Preprocessing contraction count, total preprocessing cost, final cost, and their log10 ratio |
| `<output_prefix>.restarts.tsv` | Costs and elapsed times for every complete search, with the selected best run |

Use a different output prefix to retain an earlier run's files.

To continue optimization from a snapshot, use `mode a resume` and set `snapshot_input`. The network file is not needed. To load a contraction order together with its original network, use `mode a load`, `tensor_file`, and `tree_input`. A contraction-order file does not store preprocessing groups.

Ready-to-run examples, following the corresponding new run:

```sh
./build-profile/one_level.out examples/one_level_resume.option
./build-profile/two_level.out examples/two_level_resume.option
```

Load examples are provided in [one_level_load.option](../examples/one_level_load.option) and [two_level_load.option](../examples/two_level_load.option).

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

    std::cout << tree.compact_tree();
}
```

`agent.build_tree(preprocessor, builder, rand, build_trials)` accepts an optional positive trial count, defaulting to 1. Preprocessing runs once. Trials share the input subtrees, and only the winning candidate's new internal nodes are retained; ties keep the earlier tree. If any trial fails, the Tree remains unbuilt and retains the completed preprocessing for a retry.

For complete optimization loops, see [run_one_level.cpp](../source/run_one_level.cpp), [run_two_level.cpp](../source/run_two_level.cpp), and [run_simulated_annealing.cpp](../source/run_simulated_annealing.cpp). A custom optimizer runs through `agent.optimize(window, optimizer, cost, rand)` and can select and optimize subwindows through the same Agent.

For whole-tree optimization with connected window roots, use:

```cpp
#include "nestopt/component_search.hpp"

agent.work_on(tree);
agent.set_require_connected_output(true);
auto window = tree.preprocessed_window();
ct::prepare_connected_search(agent, window, rand);
agent.optimize(window, optimizer, window.window_cost(), rand);
```

`window.connected` means that every contraction above its opaque frontier is connected. Children inherit the parent's tag conservatively and can only degrade the direct parent on return; repair improves only the current window. Candidate roots are selected by size, without per-node connectivity caching or filtering. The programs use `tree.component_windows()` and `work_on(tree, component_root)` to search each component with its allocated timer.

Load through `Tree<>::read(input)` or `tree.load_tree(compact)`, then bind with `work_on(tree)`. `Agent::load_tree` has been removed. Snapshot reads preserve saved caches; `tree.fix_cost()` repairs cumulative costs and peak sizes before optimization.

The low-level operations deliberately leave some data maintenance to the caller. In particular, exact and ordered write-back do not repair aggregate contraction-cost and memory caches or ancestors automatically. Before querying or saving those values, the enclosing optimizer must repair the relevant caches. `Agent` does not own its Tree; windows and backups must not outlive the Tree. See the [API Reference](reference.md) for the complete contracts.

## Network and Tree Formats

A network contains bond dimensions and the bond IDs attached to each tensor, not the tensor entries. Node and bond IDs start at 0. Each bond may belong to one tensor (a dangling index) or two distinct tensors (a contracted index); hyperedges are not supported. A network must contain at least one tensor.

Network files begin with `linear scale` for integer dimensions or `log scale` for log10 dimensions, followed by dimensions and node indices. The full format and example datasets are described in [Tensor Networks](../tn/README.md).

The exported `.tree` file is a plain-text contraction order (`CompactTree`). Read it from top to bottom:

1. The first line is the number of contractions: `N-1` for `N` original input tensors.
2. The next `N-1` lines each contain two active tensor IDs, `a b`. IDs start at 0 in network-file order. Contract `a` and `b`, keep the result under ID `a`, and retire ID `b`. No other ID changes.
3. The next line is the number of sliced bonds (`0` for an unsliced tree). Each sliced bond has one further line containing its original bond ID and the base-10 logarithm of its dimension.

For the [three-matrix network](../examples/matrix_chain.txt), NestOpt writes:

```text
2
1 0
2 1
0
```

The first pair contracts tensors 1 and 0, so the second pair contracts tensor 2 with the result stored under ID 1. The final `0` means no bonds were sliced. For resuming a search with its preprocessing groups intact, use the full `.snapshot` rather than the exported `.tree`.

`agent.tree_cost()` reads the cached cost in the selected LINEAR/LOG domain. `agent.tree_memory()` reads the cached maximum tensor size and returns its actual element count, not bytes or total live memory. After slicing, tree cost refers to one slice; total work also includes the product of the sliced bond dimensions.
