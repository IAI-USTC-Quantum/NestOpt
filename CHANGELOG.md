# Changelog

All notable changes to NestOpt are documented in this file.

## [v1.1] - 2026-12-09

### Added
- **Native hyperedge and open output hyperedge support** across the entire optimization, slicing, and planning pipeline:
  - Relaxed the degree-2 bond restriction in `TensorNetwork` and added optional `output_indices` with backward-compatible text I/O (`outputs <count> <bond_id_0> ...`), preserving byte-for-byte compatibility with all existing binary-edge network files.
  - Extended the underlying `net` graph layer (`external/net`) with `Edge::open` / `Ind::is_open`, `add_hyperedge` / `add_hyperedge_node`, and generalized `absorb`, `break_edge`, `set_link`, `fmap`/`gfmap`, and `consistency`.
  - Generalized `FlatEdges` (`edge_degree`, `has_hyperedges`) and `NodeValue` (`flat_counts`, populated only when `has_hyperedges` is true) so non-hyperedge binary networks retain zero memory and runtime overhead on the fast path.
  - Added tree snapshot format v3 for hyperedge trees while continuing to emit v2 for binary networks and read v1, v2, and v3 snapshots.
- **Exact hyperedge contraction kernels and optimizers**:
  - Added `WindowWeights` and $O(n \cdot 2^n)$ additive log10 SOS DP for window-active hyperedges, yielding an $O(1)$ separable transition $F(A, B) = U[S]\cdot V[A]\cdot V[B]$ in `ExactOptimizer`, `Squeeze`, `AllPermuteCost`, and `ExactBuilder` (including `RandomClusterCoarsenBuilder` and `RandomPartitionBuilder`).
  - Added $O(n^2)$ 2D prefix/suffix precomputation for $O(n^3)$ exact hyperedge DP in `OrderedOptimizer`.
  - Added allocation-free 3-way sorted scanning in `attempt_rotation3` for exact hyperedge SA moves, hyperedge-aware `GreedyBuilder` scoring, exact `AllPermuteCost::score`, and exact `slice_sa::State::try_exchange`.
- **Hyperedge-exact preprocessing reductions**:
  - Updated `PreprocessMode::unbounded` to the exact hyperedge size-nonincreasing condition $q_{\text{new}} \le p_{\text{close}}$.
  - Updated `PreprocessMode::bounded` with the exact clique connectivity condition on $N(A)\setminus\{B\}$, automatically absorbing 1-leg hyperedge priors (e.g. qLDPC / #SAT factor-graph priors) while rejecting hyperedge bridges.
- **Batched GEMM execution plans in `nestopt-plan`**:
  - Extended `nestopt::planning::make_plan` and `nestopt-plan` to schedule 4-group Batched GEMM contractions `(B, F_a, K, F_b)` with exact `b * m * k * n` multiplication counts and hyperedge-aware `sum_slice_bonds` / `output_slice_bonds` classification.
  - Added `--batch-layout outermost|strided` (`outermost` default: zero-copy requires batch axes outermost; `strided`: also allows strided-batch `(F, B, K)` / `(K, B, F)` views while still copying when batch is innermost with `m > 1` and `k > 1`).
  - Preserved zero-breaking JSON output: binary networks continue emitting `fixed-tree-gemm-v3`; hyperedge networks emit `fixed-tree-gemm-v4` with `"batch_layout"` and per-contract `"b"`.
- **Regression tests and bilingual documentation**:
  - Added `tests/test_hyperedge.cpp` verifying exact DP, `OrderedOptimizer`, `Squeeze`, `Transfer`, SA, NLO, slicing, snapshot round-trips, `unbounded`/`bounded` reductions, and `make_plan` (`outermost` vs `strided`) against independent brute-force enumeration.
  - Extended `tests/test_workflow_cli.py` with end-to-end elementwise tensor execution verification for closed hyperedges, open output hyperedges, unit-dimension hyperedges, sliced hyperedges, and both `--batch-layout` modes.
  - Updated `docs/plan_format{,.zh-CN}.md`, `docs/usage{,.zh-CN}.md`, and `tn/README{,.zh-CN}.md`.

### Fixed
- Relaxed the final literal digit in `tests/test_solver_cli.cmake` (`1.8061799[78]`) to tolerate the $10^{-8}$ LUT rounding difference in `profile-log`.

## [v1.0] - 2026-12-08

- Released NestOpt 1.0 with single-core contraction-tree search (`nestopt`), sequential and refined bond slicing (`nestopt-slice`), and fixed-tree GEMM execution planning (`nestopt-plan`, `fixed-tree-gemm-v3`).
- Added transfer-aware optimization (`AllPermuteCost`), squeeze objectives, slice annealing, binary search history tools, and bilingual documentation.

## [v0.9] - 2026-10-26

- Initial public release of the header-only C++23 NestOpt contraction-tree optimization library (LO, NLO, SA, Exact/Ordered/Greedy/RCC builders, and the 38-network benchmark dataset).
