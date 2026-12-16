# Changelog

All notable changes to NestOpt are documented in this file.

## [v1.3] - 2026-12-16

The exact contraction-tree solver now uses **automatic FLOP bounds** and **stronger pruning** to reduce the number of subproblems it solves on both ordinary tensor networks and hypergraphs.

### Highlights
- **Automatic cost caps**: Exact searches over `n ≥ 8` tensors can now prune expensive candidates even when the caller supplies no upper bound.
- **Fewer outer products**: Unrestricted searches skip unnecessary outer products while retaining those needed for an optimal contraction order.

### Solver & Algorithm Changes
- **Greedy upper bound**: Build a greedy tree, refine it with cost-reducing three-subtree rotations, and use its FLOP count as the initial cap.
- **Intermediate-size bound**: Producing an intermediate tensor `X` and consuming it in the next contraction each cost at least `|X|` scalar multiplications. The solver can therefore skip `X` when `2|X| > F_cap`.
- **Outer-product pruning**: Use connectivity and bond dimensions to rule out disconnected subsets on ordinary networks. For hypergraphs, bound the combined cost of forming an outer product and contracting it with the next tensor.

### Compatibility & Testing
- Explicit cost caps still take precedence. The new pruning rules apply only to the FLOP objective in both `LINEAR` and `LOG` modes.
- Verified optimal costs against exhaustive search on 120 random networks with 3–8 tensors, with and without outer products. Added regression tests for open indices, disconnected inputs and costs exactly at the cap.

## [v1.2] - 2026-12-10

Faster simulated annealing and much faster nested local optimization (NLO), delivering **3–4× faster convergence** on hard large networks with no API breakage.

### Highlights
- **Up to 5.6× faster SA**: New bitset-based SA engine speeds up hyperedge networks by ~5.6× and binary networks by ~1.6–1.85× with identical search trajectories.
- **3–4× faster NLO convergence**: Replaced expensive fixed `LO(10)/LO(12)` passes with early-stopping `LO(6)` and gated `LO(8)`, cutting per-candidate LO time by up to ~28× on `W = 400` windows while improving 32-seed success rates (`3dpeps10`: 20/32 → 30/32; `zuchongzhi83_32`: 29/32 → 32/32).
- **4× faster `W = 100` stage**: Added a brief SA warmup/cooling pass before early-stopping `LO(6)` in `NLO(100)`, reaching 32/32 exact convergence on `peps24_24` and shrinking the `W = 100` warm-start cap before `W = 300/400` from `40 s / 80 s` to `5 s / 10 s`.

### Solver & Algorithm Changes
- **`120 ≤ n < 240` (`NLO(100,SA+6)`)**: Each candidate runs `50k + 50k` SA rotations followed by `2,000` initial `LO(6)` attempts and `2,000`-attempt chunks until the window `log10(F)` drop falls below `0.01` (cap `48,000`; no `LO(8)`).
- **`n ≥ 240` (`W = 200 / 300 / 400`, `NLO(W,SA+6+8)`)**: Keeps `5000*W + 5000*W` SA rotations, then runs `8,000` initial `LO(6)` attempts + `2,000`-attempt convergence chunks (`Δlog10(F) < 0.01`, cap `48,000`). Only candidates within `+1.0` in `log10(F)` of the outer acceptance ceiling proceed to `LO(8)` (`1,000`-attempt chunks, `Δlog10(F) < 0.01`, cap `24,000`).
- **Shortened warm-start transition**: Reduced `nlo100_budget` from `40 s → 5 s` (`360 ≤ n < 480`) and `80 s → 10 s` (`n ≥ 480`).

### Engine Optimizations
- Added bitset-backed SA (`sa_bitset.hpp`) for both binary and hyperedge networks, with automatic fallback to the sparse kernel above 8,192 active bonds and exact exponent bounds to skip ~85% of `std::log` calls.
- Compacted exact DP weight tables to fit L1 cache (393 KB → 32 KB at `n = 12`) and reduced per-step clock/boundary overhead in `LocalOptimizer`.

### Compatibility & Testing
- Existing `AnnealingLocalOptimizer` and `NestedOptimizer` APIs remain 100% backward-compatible; outer acceptance ceilings work in both `LINEAR` and `LOG` cost domains and automatically bypass `squeeze` / `transfer` modes.
- Updated `solver_report.hpp`, unit tests (`test_solver.cpp`), and bilingual docs (`README{,.zh-CN}.md`, `docs/usage{,.zh-CN}.md`). All 38/38 tests pass across `profile`, `profile-checks`, and `profile-log`.

## [v1.1] - 2026-12-09

Full native support for hyperedges and open output hyperedges across optimization, preprocessing, slicing, and Batched GEMM execution plans, with zero overhead on ordinary binary-edge networks.

### Highlights
- **Native hyperedges & open outputs**: Supports arbitrary-degree hyperedges and explicit open output indices (optional `outputs` line in network files) while staying 100% compatible with existing binary-edge inputs and zero-overhead on the binary fast path.
- **Exact hyperedge optimization**: Updated exact DP (`ExactOptimizer`, `Squeeze`, `Transfer`), ordered DP (`OrderedOptimizer`), simulated annealing, greedy/exact builders, slicing, and preprocessing reductions to compute exact hyperedge contraction costs.
- **Batched GEMM execution plans (`nestopt-plan`)**: Schedules 4-group Batched GEMM contractions with `--batch-layout outermost|strided` and emits `fixed-tree-gemm-v4` for hyperedge networks (binary networks keep `fixed-tree-gemm-v3`).

### Key Changes
- **Network & tree I/O**: Relaxed the degree-2 bond limit in `TensorNetwork`, added optional `outputs <count> <bond_ids...>` syntax, and added snapshot format v3 for hyperedge trees (while keeping v2 for binary trees and reading v1/v2/v3).
- **Hyperedge-exact preprocessing**: Updated `unbounded` and `bounded` reductions for hyperedges (automatically absorbing 1-leg hyperedge priors such as qLDPC/factor-graph priors while preserving connectivity).
- **Testing & docs**: Added brute-force hyperedge verification (`test_hyperedge.cpp`), end-to-end tensor execution tests for both batch layouts (`test_workflow_cli.py`), and updated bilingual docs (`plan_format`, `usage`, `tn/README`).
- **Fix**: Tolerated a 1-ULP rounding difference in `test_solver_cli.cmake` under `profile-log`.

## [v1.0] - 2026-12-08

- Released NestOpt 1.0 with single-core contraction-tree search (`nestopt`), sequential and refined bond slicing (`nestopt-slice`), and fixed-tree GEMM execution planning (`nestopt-plan`, `fixed-tree-gemm-v3`).
- Added transfer-aware optimization (`AllPermuteCost`), squeeze objectives, slice annealing, binary search history tools, and bilingual documentation.

## [v0.9] - 2026-10-26

- Initial public release of the header-only C++23 NestOpt contraction-tree optimization library (LO, NLO, SA, Exact/Ordered/Greedy/RCC builders, and the 38-network benchmark dataset).
