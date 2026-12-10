# Changelog

All notable changes to NestOpt are documented in this file.

## [v1.2] - 2026-12-10

### Added
- **Bitset-accelerated SA-3 rotation engine (`include/nestopt/kernels/sa_bitset.hpp`)**:
  - Evaluates local and global 3-subtree rotations on contiguous `uint64_t` bond bitsets inside `AnnealingOptimizer::run`, automatically stripping single-endpoint exterior legs and falling back seamlessly to the sparse vector kernel when active non-unit bonds exceed `max_bitset_bonds = 8192`.
  - Uses branchless `popcount` + power-table fast paths for uniform binary bonds, exact bitset identities for closed and open hyperedges without per-move `flat_counts` or `fake_contract`, and exact IEEE-754 exponent bounds to skip ~85% of uphill `std::log` calls with zero trajectory drift.
  - Achieves ~5.6× speedup on hyperedge local SA (`bb144_depol`) and ~1.6–1.85× speedup on binary local SA (`3dpeps10`, `zuchongzhi83_32`) while preserving numerical equivalence across `LINEAR` and `LOG` cost domains.
- **Converged `LO(6)` and outer-ceiling-gated `LO(8)` inner NLO optimization**:
  - Added `detail::acceptance_ceiling_log10` in `reference_optimizer/nested.hpp` (exact in both `LINEAR` and `LOG` domains) and an optional `set_acceptance_ceiling` hook that forwards the outer window's maximum acceptable cost to compatible inner optimizers (bypassed automatically under `squeeze` and `transfer` objectives, and cleared after each candidate).
  - Added optional `ConvergedLocalStage` and `GatedLocalStage` schedules to `AnnealingLocalOptimizer` (`reference_optimizer/annealing_local.hpp`), preserving full backward compatibility for existing fixed-step callers.
  - Added unit tests in `tests/test_solver.cpp` covering the updated refinement tiers, `5 s / 10 s` lead-in boundaries, dual-domain acceptance ceilings, converged `LO(6)` early stopping, ceiling-gated `LO(8)` triggering/skipping, and end-to-end `n = 144` `solver::solve()` execution.

### Changed
- **Upgraded default `solver::refinement_for(n)` NLO schedules (`include/nestopt/solver.hpp`)**:
  - **`120 ≤ n < 240` (`nlo100`)**: replaced pure `LO(6, 25000)` with `SA(50,000 warmup @ T=1 + 50,000 cooling 1 → 0.05)` followed by `2,000` initial `LO(6)` attempts and `2,000`-attempt convergence chunks stopping when window $\Delta\log_{10} F < 0.01$ (capped at `48,000` attempts; no `LO(8)`).
  - **`n ≥ 240` (`W = 200 / 300 / 400`)**: retained `SA(5000*W warmup + 5000*W cooling)` and replaced fixed `LO(8, 6000)` / `LO(10, 4000)` / `LO(12, 2000)` with `8,000` initial `LO(6)` attempts + `2,000`-attempt convergence chunks ($\Delta\log_{10} F < 0.01$, cap `48,000`), followed by `LO(8)` in `1,000`-attempt convergence chunks ($\Delta\log_{10} F < 0.01$, cap `24,000`) only when $\log_{10} F_{\text{win}} \le \log_{10} F_{\text{ceil}} + 1.0$.
  - **Reduced `nlo100_budget` warm-start caps** before switching to `W = 300` (`360 ≤ n < 480`) and `W = 400` (`n ≥ 480`) from `40 s / 80 s` to **`5 s / 10 s`**.
- **Exact DP and `LO` scheduling hot-path optimizations**:
  - Compacted `precompute_weight_rec_generic` to an L1-resident `2^size` reciprocal table (393 KB → 32 KB for `n = 12`), hoisted loop invariants in `run_breadth_first_cached_split_kernel`, and reused cached `this_weight` in `reduce_weight`.
  - Batched clock polling by window size in `LocalOptimizer` and marked `choose_sub_window` outputs with `trusted_parent_` to skip redundant release-mode boundary climbs.
- Updated `source/solver_report.hpp`, `README{,.zh-CN}.md`, and `docs/usage{,.zh-CN}.md` to reflect the new `NLO(100,SA+6)` / `NLO(W,SA+6+8)` tiers and `5 s / 10 s` lead-in budgets.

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
