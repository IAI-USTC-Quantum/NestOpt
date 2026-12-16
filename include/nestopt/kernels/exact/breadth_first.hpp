#ifndef NESTOPT_KERNELS_EXACT_BREADTH_FIRST_HPP
#define NESTOPT_KERNELS_EXACT_BREADTH_FIRST_HPP

#include "nestopt/numeric/cost_domain.hpp"
#include "nestopt/kernels/exact/weight_rec.hpp"
#include "nestopt/window/weight.hpp"
#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <limits>
#include <optional>
#include <random>
#include <tuple>
#include <type_traits>
#include <vector>

namespace nestopt {

using MergeRecord = std::tuple<int, int, double, double>;

inline void build_neighbor_masks(const std::vector<double>& weight, int size, int comb_size,
                                 std::vector<int>& neighbor) {
	const auto* weight_data = weight.data();
	auto* neighbor_data = neighbor.data();
	neighbor_data[0] = 0;
	for (int ord = 0; ord < size; ++ord)
		neighbor_data[1 << ord] = 1 << ord;
	for (int i = 0; i < size; ++i) {
		const int i_mask = 1 << i;
		for (int j = i + 1; j < size; ++j) {
			if (cost_domain::has_connection(weight_data[i * size + j])) {
				const int j_mask = 1 << j;
				neighbor_data[i_mask] |= j_mask;
				neighbor_data[j_mask] |= i_mask;
			}
		}
	}
	if (comb_size > 2)
		neighbor_data[3] = neighbor_data[1] | neighbor_data[2];
	if (comb_size > 4) {
		neighbor_data[5] = neighbor_data[1] | neighbor_data[4];
		neighbor_data[6] = neighbor_data[2] | neighbor_data[4];
		neighbor_data[7] = neighbor_data[3] | neighbor_data[4];
	}
	for (int base = 8; base < comb_size; base <<= 1) {
		const int base_neighbor = neighbor_data[base];
		for (int rest = 0; rest < base; ++rest)
			neighbor_data[base + rest] = neighbor_data[rest] | base_neighbor;
	}
}

inline void build_neighbor_masks(const WindowWeights& weights, int comb_size,
                                 std::vector<int>& neighbor) {
	const int size = weights.size;
	const auto* weight_data = weights.binary.data();
	auto* neighbor_data = neighbor.data();
	neighbor_data[0] = 0;
	for (int ord = 0; ord < size; ++ord)
		neighbor_data[1 << ord] = 1 << ord;
	for (int i = 0; i < size; ++i) {
		const int i_mask = 1 << i;
		for (int j = i + 1; j < size; ++j) {
			if (cost_domain::has_connection(weight_data[i * size + j])) {
				const int j_mask = 1 << j;
				neighbor_data[i_mask] |= j_mask;
				neighbor_data[j_mask] |= i_mask;
			}
		}
	}
	for (const auto& h : weights.hyperedges) {
		if (!cost_domain::has_connection(h.weight))
			continue;
		int m = h.mask;
		while (m) {
			const int bit = m & -m;
			neighbor_data[bit] |= h.mask;
			m ^= bit;
		}
	}
	if (comb_size > 2)
		neighbor_data[3] = neighbor_data[1] | neighbor_data[2];
	if (comb_size > 4) {
		neighbor_data[5] = neighbor_data[1] | neighbor_data[4];
		neighbor_data[6] = neighbor_data[2] | neighbor_data[4];
		neighbor_data[7] = neighbor_data[3] | neighbor_data[4];
	}
	for (int base = 8; base < comb_size; base <<= 1) {
		const int base_neighbor = neighbor_data[base];
		for (int rest = 0; rest < base; ++rest)
			neighbor_data[base + rest] = neighbor_data[rest] | base_neighbor;
	}
}

// Test whether the bitmask-induced subgraph is connected using prebuilt masks.
inline bool check_connected(int total, const int* neighbor) {

	int connected = total & -total;
	while (true) {
		const int next = neighbor[connected] & total;
		if (next == connected) {
			return connected == total;
		}
		connected = next;
	}
}

// Move to the next integer mask with the same popcount.
inline void next_same_popcount_mask(int& total) {

	int right1 = total & -total;
	total += right1;
	int right1_after = total & -total;
	total += right1_after / right1 / 2 - 1;
}

struct breadth_first_split_cache {
	std::vector<int> totals;
	std::vector<int> offsets;
	std::vector<std::uint16_t> values;
};

namespace detail {
using ExactDeadline = std::optional<std::chrono::steady_clock::time_point>;
struct ExactTimeLimit {};
inline void check_exact_deadline(const ExactDeadline& deadline) {
	if (deadline && std::chrono::steady_clock::now() >= *deadline)
		throw ExactTimeLimit{};
}
} // namespace detail

// Build and reuse all subset/split pairs for small sizes; indexed by size.
inline const breadth_first_split_cache& get_breadth_first_split_cache(int size, const detail::ExactDeadline& deadline = {}) {
	static thread_local std::array<bool, 17> cached_size_built = {};
	static thread_local std::array<breadth_first_split_cache, 17> cached_splits;
	if (cached_size_built[size])
		return cached_splits[size];

	int comb_size = 1 << size;
	auto& cache = cached_splits[size];
	cache.totals.clear();
	cache.offsets.assign(comb_size + 1, 0);
	cache.values.clear();
	cache.totals.reserve(comb_size);
	std::vector<std::vector<std::uint16_t>> split_groups(comb_size);
	std::vector<int> total_pos(size);

	int total, sub_choice, max_sub_choice, sub;
	for (int s = 4; s <= size; ++s) {
		total = (1 << s) - 1;
		while (total < comb_size) {
			if (deadline && (cache.totals.size() % 128 == 0 || s + 3 >= size))
				detail::check_exact_deadline(deadline);
			cache.totals.push_back(total);
			for (int digit = 0, eff_digits = 0; total >> digit; ++digit)
				if (total >> digit & 1)
					total_pos[eff_digits++] = digit;
			for (int s2 = 1; s2 <= s / 2; ++s2) {
				sub_choice = (1 << s2) - 1;
				if (s2 + s2 == s)
					max_sub_choice = 1 << (s - 1);
				else
					max_sub_choice = 1 << s;
				while (sub_choice < max_sub_choice) {
					sub = 0;
					for (int i = 0; i < s; ++i)
						sub += (sub_choice >> i & 1) << total_pos[i];
					split_groups[total].push_back(static_cast<std::uint16_t>(sub));
					next_same_popcount_mask(sub_choice);
				}
			}
			next_same_popcount_mask(total);
		}
	}
	int offset = 0;
	for (int mask = 0; mask < comb_size; ++mask) {
		cache.offsets[mask] = offset;
		offset += split_groups[mask].size();
	}
	cache.offsets[comb_size] = offset;
	cache.values.reserve(offset);
	for (auto& group : split_groups)
		cache.values.insert(cache.values.end(), group.begin(), group.end());
	cached_size_built[size] = true;
	return cache;
}

// Reusable scratch tables for breadth-first exact contraction on one thread.
struct breadth_first_workspace {
	detail::ExactDeadline deadline{};
	int comb_size = 0;
	int table_size = 0;
	bool has_hyperedges = false;
	std::vector<double> cost_total_rec;
	std::vector<double> weight_rec;
	std::vector<double> cost_u;
	std::vector<double> cost_v;
	std::vector<double> sos_c_log;
	std::vector<double> sos_t_log;
	std::vector<double> incident_sum;
	std::vector<unsigned char> calculated;
	std::vector<int> left_child;
	std::vector<int> right_child;
	std::vector<int> neighbor;
	// Only used for FLOP minimization with outer products on a connected input.
	enum class Pruning { none, binary, hypergraph };
	Pruning pruning = Pruning::none;
	int external_mask = 0;
	std::vector<double> subset_log_sum;
	double hyper_cap = -1.;
	double intermediate_weight_limit = std::numeric_limits<double>::max();

	// Resize tables for a problem size and clear only entries used this round.
	void reset(int size) {
		comb_size = 1 << size;
		table_size = size * comb_size;
		has_hyperedges = false;
		pruning = Pruning::none;
		intermediate_weight_limit = std::numeric_limits<double>::max();
		cost_total_rec.resize(comb_size);
		weight_rec.resize(comb_size);
		if (size <= 8)
			incident_sum.resize(0);
		else
			incident_sum.resize(comb_size);
		calculated.resize(comb_size);
		left_child.resize(comb_size);
		right_child.resize(comb_size);
		neighbor.resize(comb_size);
		std::fill(calculated.begin(), calculated.begin() + comb_size, 0);
		std::fill(neighbor.begin(), neighbor.begin() + comb_size, 0);
		for (int ord = 0; ord < size; ++ord) {
			const int singleton = 1 << ord;
			cost_total_rec[singleton] = cost_domain::additive_zero();
			calculated[singleton] = true;
			left_child[singleton] = -1;
			right_child[singleton] = -1;
		}
	}

	double hyper_flop(int total, int left, int right) const noexcept {
		if constexpr (cost_domain::is_linear)
			return cost_u[total] * cost_v[left] * cost_v[right];
		else
			return cost_u[total] + cost_v[left] + cost_v[right];
	}

	void prepare_outer_products(const std::vector<double>& binary, int size, double cap) {
		if (!check_connected(comb_size - 1, neighbor.data()))
			return;
		if (has_hyperedges) {
			if (cap < 0.) return;
			hyper_cap = cost_domain::cost_cap_slack_threshold(cap, 1e-5);
			pruning = Pruning::hypergraph;
			return;
		}

		// Diagonal = tensor size, off-diagonal = shared bond dimension.
		// Netcon's inequalities assume nontrivial dimensions are at least two.
		constexpr double min_log = 0.3010299956639812 - 1e-10;
		constexpr double zero_tol = 1e-10;
		external_mask = 0;
		subset_log_sum.resize(comb_size);
		subset_log_sum[0] = 0.;
		for (int i = 0; i < size; ++i) {
			const double volume = cost_domain::weight_score_to_log(binary[i * size + i]);
			double output = volume;
			for (int j = 0; j < size; ++j) {
				if (i == j) continue;
				const double edge = cost_domain::weight_score_to_log(
				    binary[std::min(i, j) * size + std::max(i, j)]);
				if (edge != 0. && edge < min_log) return;
				output -= edge;
			}
			if (std::abs(output) > zero_tol && output < min_log) return;
			if (output >= min_log) external_mask |= 1 << i;
			// Queries use either internal vertices only (volume) or external
			// vertices only (their output legs), so one sum table suffices.
			const double value = output >= min_log ? output : volume;
			const int bit = 1 << i;
			if (bit >= 4096) detail::check_exact_deadline(deadline);
			for (int rest = 0; rest < bit; ++rest)
				subset_log_sum[bit + rest] = subset_log_sum[rest] + value;
		}
		pruning = Pruning::binary;
	}

	// Producing X and using it in its parent each cost at least |X| FLOPs.
	// Both updates can discount the stored cost, on top of the usual cap slack.
	void set_intermediate_limit(int size, double cap, double randomness) {
		const double limit = cost_domain::cost_cap_slack_threshold(cap, (size + 2) * randomness + 1e-5);
		// weight_rec stores sqrt(|X|) in linear mode and log10(|X|) otherwise.
		if constexpr (cost_domain::is_linear)
			intermediate_weight_limit = std::sqrt(0.5 * limit);
		else
			intermediate_weight_limit = limit - std::log10(2.);
	}

	bool exceeds_intermediate_limit(int s) const {
		return weight_rec[s] > intermediate_weight_limit && s != comb_size - 1;
	}

	bool allow_subset(int s) const {
		if (pruning != Pruning::binary || check_connected(s, neighbor.data())) return true;
		if ((s & external_mask) || !check_connected((comb_size - 1) ^ s, neighbor.data()))
			return false;
		const int adjacent = neighbor[s] & ~s;
		if (std::has_single_bit(static_cast<unsigned>(adjacent))) return true;

		// Pfeifer et al., Fig. 5(c): a composite absorber needs a second
		// input entirely outside the closed neighborhood of s. Count each
		// bond incident to that region once to bound this input's size.
		const int remote = (comb_size - 1) & ~(neighbor[s] | external_mask);
		if (!remote) return false;
		const double upper = 0.5 * (subset_log_sum[remote] +
		                            cost_domain::weight_score_to_log(weight_rec[remote]));
		const double required = std::max(cost_domain::weight_score_to_log(weight_rec[s]),
		                                 subset_log_sum[adjacent & external_mask]);
		return upper > required;
	}

	// X = A x B costs |X|. If C contributes c new assignments, the following
	// merge costs |X|c. Let p(A) count assignments of A's private outputs.
	// BC then A costs at most |X|c/p(A) + |X|c, so c >= p(A) is necessary,
	// and symmetrically c >= p(B). Shared output hyperedges need not be summed.
	bool allow_hyper_outer(int s, int a, int b) const {
		const int full = comb_size - 1;
		if (pruning != Pruning::hypergraph || (neighbor[a] & b) || s == full)
			return true;

		// p(A) = f(A, complement) / |complement|, with u(S)v(S) = |S|.
		const auto private_size = [&](int x) {
			if constexpr (cost_domain::is_linear)
				return cost_u[full] * (cost_v[x] / cost_u[full ^ x]);
			else
				return cost_u[full] + cost_v[x] - cost_u[full ^ x];
		};
		double next = std::max(private_size(a), private_size(b));
		cost_domain::accumulate_cost_edge(next, weight_rec[s]);
		return cost_domain::combine_cost(hyper_flop(s, a, b), next) <= hyper_cap;
	}
};

// Precompute subset sizes (weight_rec) and O(1) separable FLOP tables (cost_u, cost_v)
// via O(n * 2^n) additive subset SOS DP over window-active hyperedges.
inline void precompute_hyperedge_tables(const WindowWeights& weights, breadth_first_workspace& workspace) {
	const int size = weights.size;
	const int comb_size = workspace.comb_size;
	precompute_weight_rec(weights.binary, size, comb_size, workspace.incident_sum, workspace.weight_rec);
	if (!weights.has_hyperedges()) {
		workspace.has_hyperedges = false;
		return;
	}
	workspace.has_hyperedges = true;
	workspace.cost_u.resize(comb_size);
	workspace.cost_v.resize(comb_size);
	workspace.sos_c_log.assign(comb_size, 0.);
	workspace.sos_t_log.assign(comb_size, 0.);
	auto* c_log = workspace.sos_c_log.data();
	auto* t_log = workspace.sos_t_log.data();
	double total_h_log = 0.;
	for (const auto& h : weights.hyperedges) {
		const double log_d = cost_domain::weight_score_to_log(h.weight);
		t_log[h.mask] += log_d;
		total_h_log += log_d;
		if (!h.external)
			c_log[h.mask] += log_d;
	}
	for (int bit = 0; bit < size; ++bit) {
		const int step = 1 << bit;
		for (int mask = 0; mask < comb_size; ++mask) {
			if (mask & step) {
				c_log[mask] += c_log[mask ^ step];
				t_log[mask] += t_log[mask ^ step];
			}
		}
	}
	const int full = comb_size - 1;
	auto* weight_rec = workspace.weight_rec.data();
	auto* cost_u = workspace.cost_u.data();
	auto* cost_v = workspace.cost_v.data();
	for (int s = 0; s < comb_size; ++s) {
		const double touch_log = std::max(0., total_h_log - t_log[full ^ s]);
		const double closed_log = c_log[s];
		const double open_log = std::max(0., touch_log - closed_log);
		const double w_bin = weight_rec[s];
		if constexpr (cost_domain::is_linear) {
			weight_rec[s] = w_bin * std::pow(10., 0.5 * open_log);
			cost_u[s] = w_bin * std::pow(10., touch_log);
			cost_v[s] = w_bin * std::pow(10., -closed_log);
		} else {
			weight_rec[s] = w_bin + open_log;
			cost_u[s] = 0.5 * w_bin + touch_log;
			cost_v[s] = 0.5 * w_bin - closed_log;
		}
	}
}

inline double exact_pair_weight(const std::vector<double>& weight) {
	if constexpr (cost_domain::is_linear)
		return weight[0] * weight[3] / (weight[1] * weight[1]);
	else
		return weight[0] + weight[3] - 2. * weight[1];
}

inline bool exact_pre_reject(double& cost_total, double pre_reject_cost, double cost0,
                             double cost1) {
	if constexpr (cost_domain::is_linear) {
		cost_total = cost_domain::combine_cost(cost0, cost1);
		return cost_total >= pre_reject_cost;
	} else {
		if (cost0 >= pre_reject_cost || cost1 >= pre_reject_cost)
			return true;
		cost_total = cost_domain::combine_cost(cost0, cost1);
		return false;
	}
}

inline bool exact_pre_reject(double& cost_total, double pre_reject_cost, double cost0, double cost1,
                             double cost2) {
	if constexpr (cost_domain::is_linear) {
		cost_total = cost_domain::combine_cost(cost0, cost1, cost2);
		return cost_total >= pre_reject_cost;
	} else {
		if (cost0 >= pre_reject_cost || cost1 >= pre_reject_cost || cost2 >= pre_reject_cost)
			return true;
		cost_total = cost_domain::combine_cost(cost0, cost1, cost2);
		return false;
	}
}

inline double exact_random_draw(std::default_random_engine& R, double random_scale) {
	return static_cast<double>(R() - R.min()) * random_scale;
}

inline double exact_randomized_total(double cost_total, double random_draw) {
	if constexpr (cost_domain::is_linear)
		return cost_total / cost_domain::pow10_small(random_draw);
	else
		return cost_total - random_draw;
}

template <bool HasCostCap, bool Connected, typename MaskMergeCost>
void run_breadth_first_pair_triple(int size, double cost_cap, double randomness,
                                   std::default_random_engine& R,
                                   breadth_first_workspace& workspace, const MaskMergeCost& merge_cost) {
	int comb_size = 1 << size;
	auto* cost_total_data = workspace.cost_total_rec.data();
	auto* calculated_data = workspace.calculated.data();
	auto* left_child_data = workspace.left_child.data();
	auto* right_child_data = workspace.right_child.data();
	auto* neighbor_data = workspace.neighbor.data();

	int total, sub;
	double this_cost, cost_total;
	// Keep numerical headroom even when randomness is zero.
	const double soft_cost_cap =
	    cost_domain::cost_cap_slack_threshold(cost_cap, randomness * size + 1e-5);
	const double initial_reject_cost =
	    cost_domain::random_upper_bound(soft_cost_cap, randomness);
	const double random_scale =
	    randomness / (static_cast<double>(R.max()) - static_cast<double>(R.min()) + 1.);
	for (int i = 0; i < size; ++i) {
		const int left = 1 << i;
		for (int j = i + 1; j < size; ++j) {
			const int right = 1 << j;
			const int pair = left | right;
			if (HasCostCap && workspace.exceeds_intermediate_limit(pair)) continue;
			if constexpr (Connected) {
				if ((neighbor_data[left] & right) == 0)
					continue;
			} else if (!workspace.allow_subset(pair)) {
				continue;
			}
			const double pair_cost = merge_cost(pair, left, right);
			if constexpr (HasCostCap) {
				if (pair_cost >= initial_reject_cost)
					continue;
			}
			if constexpr (!Connected) {
				if (!workspace.allow_hyper_outer(pair, left, right)) continue;
			}
			cost_total_data[pair] = pair_cost;
			left_child_data[pair] = left;
			right_child_data[pair] = right;
			calculated_data[pair] = true;

			int add_mask;
			if constexpr (Connected)
				add_mask = neighbor_data[pair] & ~pair;
			else
				add_mask = (comb_size - 1) & ~pair;
			while (add_mask) {
				sub = add_mask & -add_mask;
				add_mask ^= sub;
				total = pair | sub;
				if (HasCostCap && workspace.exceeds_intermediate_limit(total)) continue;
				if constexpr (!Connected) {
					if (!workspace.allow_subset(total) || !workspace.allow_hyper_outer(total, pair, sub))
						continue;
				}
				this_cost = merge_cost(total, sub, pair);
				const bool total_calculated = calculated_data[total];
				const double total_best = total_calculated
				                              ? cost_total_data[total]
				                              : cost_domain::additive_zero();
				if constexpr (HasCostCap) {
					const double accept_threshold = total_calculated ? total_best : soft_cost_cap;
					const double pre_reject_cost = cost_domain::random_upper_bound(
					    accept_threshold, randomness);
					if (exact_pre_reject(cost_total, pre_reject_cost, this_cost, pair_cost)) {
						continue;
					}
					const double randomized_cost =
					    exact_randomized_total(cost_total, exact_random_draw(R, random_scale));
					if (randomized_cost < accept_threshold) {
						cost_total_data[total] = randomized_cost;
						left_child_data[total] = sub;
						right_child_data[total] = pair;
						calculated_data[total] = true;
					}
				} else if (total_calculated) {
					const double accept_threshold = total_best;
					const double pre_reject_cost = cost_domain::random_upper_bound(
					    accept_threshold, randomness);
					if (exact_pre_reject(cost_total, pre_reject_cost, this_cost, pair_cost)) {
						continue;
					}
					const double randomized_cost =
					    exact_randomized_total(cost_total, exact_random_draw(R, random_scale));
					if (randomized_cost < accept_threshold) {
						cost_total_data[total] = randomized_cost;
						left_child_data[total] = sub;
						right_child_data[total] = pair;
						calculated_data[total] = true;
					}
				} else {
					cost_total = cost_domain::combine_cost(this_cost, pair_cost);
					cost_total_data[total] =
					    exact_randomized_total(cost_total, exact_random_draw(R, random_scale));
					left_child_data[total] = sub;
					right_child_data[total] = pair;
					calculated_data[total] = true;
				}
			}
		}
	}
}

template <bool HasCostCap, bool Connected, typename MaskMergeCost>
void run_breadth_first_cached_split_kernel(int size, double cost_cap, double randomness,
                                           std::default_random_engine& R,
                                           breadth_first_workspace& workspace, const MaskMergeCost& merge_cost) {
	auto* cost_total_data = workspace.cost_total_rec.data();
	auto* calculated_data = workspace.calculated.data();
	auto* left_child_data = workspace.left_child.data();
	auto* right_child_data = workspace.right_child.data();
	auto* neighbor = workspace.neighbor.data();

	const auto& splits = get_breadth_first_split_cache(size, workspace.deadline);
	const auto* const split_offsets = splits.offsets.data();
	const auto* const split_values = splits.values.data();
	const double soft_cost_cap =
	    cost_domain::cost_cap_slack_threshold(cost_cap, randomness * size + 1e-5);
	const double rand_upper_factor =
	    cost_domain::is_linear ? cost_domain::pow10_small(randomness) : randomness;
	const double soft_pre_reject =
	    cost_domain::is_linear ? soft_cost_cap * rand_upper_factor : soft_cost_cap + rand_upper_factor;
	const double random_scale =
	    randomness / (static_cast<double>(R.max()) - static_cast<double>(R.min()) + 1.);
	int total, sub, complement;
	double this_cost, cost_total;
	unsigned polled = 0;
	for (const int cached_total : splits.totals) {
		if (workspace.deadline && (++polled % 128 == 0))
			detail::check_exact_deadline(workspace.deadline);
		total = cached_total;
		if (HasCostCap && workspace.exceeds_intermediate_limit(total)) continue;
		if constexpr (Connected) {
			if (!check_connected(total, neighbor)) {
				continue;
			}
		} else if (!workspace.allow_subset(total)) {
			continue;
		}
		int best_sub = -1;
		double accept_threshold = soft_cost_cap;
		double pre_reject_cost = soft_pre_reject;
		const auto* split_ptr = split_values + split_offsets[total];
		const auto* const split_end = split_values + split_offsets[total + 1];
		for (; split_ptr != split_end; ++split_ptr) {
			sub = *split_ptr;
			complement = total ^ sub;
			if (!(calculated_data[sub] & calculated_data[complement])) {
				continue;
			}
			const double sub_total_cost = cost_total_data[sub];
			const double complement_total_cost = cost_total_data[complement];
			this_cost = merge_cost(total, sub, complement);
			if constexpr (HasCostCap) {
				if (exact_pre_reject(cost_total, pre_reject_cost, this_cost, sub_total_cost,
				                     complement_total_cost)) {
					continue;
				}
				const double randomized_cost =
				    exact_randomized_total(cost_total, exact_random_draw(R, random_scale));
				if (randomized_cost < accept_threshold) {
					best_sub = sub;
					accept_threshold = randomized_cost;
					pre_reject_cost = cost_domain::is_linear
					    ? randomized_cost * rand_upper_factor
					    : randomized_cost + rand_upper_factor;
				}
			} else if (best_sub >= 0) {
				if (exact_pre_reject(cost_total, pre_reject_cost, this_cost, sub_total_cost,
				                     complement_total_cost)) {
					continue;
				}
				const double randomized_cost =
				    exact_randomized_total(cost_total, exact_random_draw(R, random_scale));
				if (randomized_cost < accept_threshold) {
					best_sub = sub;
					accept_threshold = randomized_cost;
					pre_reject_cost = cost_domain::is_linear
					    ? randomized_cost * rand_upper_factor
					    : randomized_cost + rand_upper_factor;
				}
			} else {
				cost_total = cost_domain::combine_cost(this_cost, sub_total_cost,
				                                       complement_total_cost);
				const double randomized_cost =
				    exact_randomized_total(cost_total, exact_random_draw(R, random_scale));
				best_sub = sub;
				accept_threshold = randomized_cost;
				pre_reject_cost = cost_domain::is_linear
				    ? randomized_cost * rand_upper_factor
				    : randomized_cost + rand_upper_factor;
			}
		}
		if (best_sub >= 0) {
			if constexpr (!Connected) {
				if (!workspace.allow_hyper_outer(total, best_sub, total ^ best_sub)) continue;
			}
			cost_total_data[total] = accept_threshold;
			left_child_data[total] = best_sub;
			right_child_data[total] = total ^ best_sub;
			calculated_data[total] = true;
		}
	}
}

template <bool HasCostCap, bool Connected, typename MaskMergeCost>
void run_breadth_first_on_the_fly_split_kernel(int size, double cost_cap, double randomness,
                                               std::default_random_engine& R,
                                               breadth_first_workspace& workspace, const MaskMergeCost& merge_cost) {
	int comb_size = workspace.comb_size;
	auto* cost_total_data = workspace.cost_total_rec.data();
	auto* calculated_data = workspace.calculated.data();
	auto* left_child_data = workspace.left_child.data();
	auto* right_child_data = workspace.right_child.data();
	auto* neighbor_data = workspace.neighbor.data();
	std::vector<int> total_pos(size);
	auto* total_pos_data = total_pos.data();

	int total, sub_choice, max_sub_choice, sub, complement;
	double this_cost, cost_total;
	const double soft_cost_cap =
	    cost_domain::cost_cap_slack_threshold(cost_cap, randomness * size + 1e-5);
	const double random_scale =
	    randomness / (static_cast<double>(R.max()) - static_cast<double>(R.min()) + 1.);
	unsigned polled = 0;
	for (int s = 4; s <= size; ++s) {
		total = (1 << s) - 1;
		while (total < comb_size) {
			if (workspace.deadline && (++polled % 128 == 0 || s + 3 >= size))
				detail::check_exact_deadline(workspace.deadline);
			if (HasCostCap && workspace.exceeds_intermediate_limit(total)) {
				next_same_popcount_mask(total);
				continue;
			}
			if constexpr (Connected) {
				if (!check_connected(total, neighbor_data)) {
					next_same_popcount_mask(total);
					continue;
				}
			} else if (!workspace.allow_subset(total)) {
				next_same_popcount_mask(total);
				continue;
			}
			bool total_calculated = false;
			double total_best = cost_domain::additive_zero();

			for (int digit = 0, eff_digits = 0; total >> digit; ++digit)
				if (total >> digit & 1)
					total_pos_data[eff_digits++] = digit;
			for (int s2 = 1; s2 <= s / 2; ++s2) {
				sub_choice = (1 << s2) - 1;
				if (s2 + s2 == s)
					max_sub_choice = 1 << (s - 1);
				else
					max_sub_choice = 1 << s;
				while (sub_choice < max_sub_choice) {
					sub = 0;
					for (int i = 0; i < s; ++i)
						sub += (sub_choice >> i & 1) << total_pos_data[i];
					complement = total ^ sub;
					next_same_popcount_mask(sub_choice);
					if (!(calculated_data[sub] & calculated_data[complement])) {
						continue;
					}
					const double sub_total_cost = cost_total_data[sub];
					const double complement_total_cost = cost_total_data[complement];
					this_cost = merge_cost(total, sub, complement);
					if constexpr (HasCostCap) {
						const double accept_threshold =
						    total_calculated ? total_best : soft_cost_cap;
						const double pre_reject_cost =
						    cost_domain::random_upper_bound(accept_threshold,
						                                                    randomness);
						if (exact_pre_reject(cost_total, pre_reject_cost, this_cost, sub_total_cost,
						                     complement_total_cost)) {
							continue;
						}
						const double randomized_cost =
						    exact_randomized_total(cost_total, exact_random_draw(R, random_scale));
						if (randomized_cost < accept_threshold) {
							total_calculated = true;
							total_best = randomized_cost;
							cost_total_data[total] = randomized_cost;
							left_child_data[total] = sub;
							right_child_data[total] = complement;
						}
					} else if (total_calculated) {
						const double accept_threshold = total_best;
						const double pre_reject_cost =
						    cost_domain::random_upper_bound(accept_threshold,
						                                                    randomness);
						if (exact_pre_reject(cost_total, pre_reject_cost, this_cost, sub_total_cost,
						                     complement_total_cost)) {
							continue;
						}
						const double randomized_cost =
						    exact_randomized_total(cost_total, exact_random_draw(R, random_scale));
						if (randomized_cost < accept_threshold) {
							total_best = randomized_cost;
							cost_total_data[total] = randomized_cost;
							left_child_data[total] = sub;
							right_child_data[total] = complement;
						}
					} else {
						cost_total = cost_domain::combine_cost(
						    this_cost, sub_total_cost, complement_total_cost);
						const double randomized_cost =
						    exact_randomized_total(cost_total, exact_random_draw(R, random_scale));
						total_calculated = true;
						total_best = randomized_cost;
						cost_total_data[total] = randomized_cost;
						left_child_data[total] = sub;
						right_child_data[total] = complement;
					}
				}
			}
			if constexpr (!Connected) {
				if (total_calculated)
					total_calculated = workspace.allow_hyper_outer(
					    total, left_child_data[total], right_child_data[total]);
			}
			if (total_calculated)
				calculated_data[total] = true;

			next_same_popcount_mask(total);
		}
	}
}

template <bool HasCostCap, bool Connected, typename MaskMergeCost>
void run_breadth_first_dispatch(int size, double cost_cap, double randomness,
                                std::default_random_engine& R,
                                breadth_first_workspace& workspace, const MaskMergeCost& merge_cost) {
	run_breadth_first_pair_triple<HasCostCap, Connected>(size, cost_cap, randomness, R, workspace, merge_cost);
	if (size <= 16)
		run_breadth_first_cached_split_kernel<HasCostCap, Connected>(size, cost_cap, randomness, R,
		                                                             workspace, merge_cost);
	else
		run_breadth_first_on_the_fly_split_kernel<HasCostCap, Connected>(size, cost_cap, randomness,
		                                                                 R, workspace, merge_cost);
}

inline constexpr auto exact_flop_cost = [](double out, double left, double right) {
	return cost_domain::contraction_cost_from_weights(out, left, right);
};

template <class Cost>
inline constexpr bool is_exact_flop_cost =
    std::is_same_v<std::remove_cvref_t<Cost>, std::remove_cvref_t<decltype(exact_flop_cost)>>;

namespace detail {

// The temporary tree uses the same subset masks and merge costs as the DP.
// Neither its choices nor its rotations consume the caller's random stream.
template <typename MaskMergeCost>
double greedy_flop_cap(int size, bool connected, const breadth_first_workspace& workspace,
                       const MaskMergeCost& merge_cost) {
	struct Node {
		int mask, left, right, parent;
		double cost;
	};
	constexpr int capacity = std::numeric_limits<int>::digits;
	std::array<Node, 2 * capacity - 1> nodes;
	std::array<int, capacity> active;
	const auto& neighbor = workspace.neighbor;
	for (int i = 0; i < size; ++i) {
		active[i] = i;
		nodes[i].mask = 1 << i;
	}

	// Prefer adjacent pairs until only whole disconnected components remain.
	for (int count = size; count > 1; --count) {
		int left = -1, right = -1;
		double best = 0.;
		auto select = [&](bool adjacent_only) {
			for (int i = 0; i < count; ++i) {
				const int a = nodes[active[i]].mask;
				for (int j = i + 1; j < count; ++j) {
					const int b = nodes[active[j]].mask;
					if (adjacent_only && !(neighbor[a] & b)) continue;
					const double cost = merge_cost(a | b, a, b);
					if (left < 0 || cost < best) {
						left = i;
						right = j;
						best = cost;
					}
				}
			}
		};
		select(true);
		if (left < 0) {
			if (connected) return -1.;
			select(false);
		}
		const int a = active[left], b = active[right], p = 2 * size - count;
		nodes[p] = {nodes[a].mask | nodes[b].mask, a, b, -1, best};
		nodes[a].parent = nodes[b].parent = p;
		active[left] = p;
		active[right] = active[count - 1];
	}

	// For ((A,B),C), compare ((A,C),B) and ((B,C),A). The upper mask
	// stays fixed, so only the two local merge costs need updating.
	const int root = 2 * size - 2;
	bool changed;
	do {
		check_exact_deadline(workspace.deadline);
		changed = false;
		for (int i = size; i < root; ++i) {
			auto& lower = nodes[i];
			auto& upper = nodes[lower.parent];
			int& sibling = upper.left == i ? upper.right : upper.left;
			const int c = nodes[sibling].mask;
			double best = cost_domain::combine_cost(lower.cost, upper.cost);
			int* exchange = nullptr;
			double new_lower = 0., new_upper = 0.;
			auto consider = [&](int keep, int& other) {
				const int a = nodes[keep].mask, b = nodes[other].mask;
				if (connected && (!(neighbor[a] & c) || !(neighbor[a | c] & b))) return;
				const double first = merge_cost(a | c, a, c);
				const double second = merge_cost(upper.mask, a | c, b);
				const double total = cost_domain::combine_cost(first, second);
				if (cost_domain::cost_strict_less(total, best)) {
					best = total;
					exchange = &other;
					new_lower = first;
					new_upper = second;
				}
			};
			consider(lower.left, lower.right);
			consider(lower.right, lower.left);
			if (!exchange) continue;
			std::swap(*exchange, sibling);
			nodes[*exchange].parent = i;
			nodes[sibling].parent = lower.parent;
			lower.mask = nodes[lower.left].mask | nodes[lower.right].mask;
			lower.cost = new_lower;
			upper.cost = new_upper;
			changed = true;
		}
	} while (changed);

	double cap = cost_domain::additive_zero();
	for (int i = size; i <= root; ++i)
		cap = cost_domain::combine_cost(cap, nodes[i].cost);
	return cap;
}

inline constexpr int greedy_cap_min_size = 8;

template <bool FlopsOnly, typename MaskMergeCost>
void solve_prepared(const std::vector<double>& binary, int size, bool connected, double cap,
                    double randomness, std::default_random_engine& rng,
                    breadth_first_workspace& workspace, const MaskMergeCost& merge_cost) {
	if constexpr (FlopsOnly) {
		if (cap < 0. && size >= greedy_cap_min_size)
			cap = greedy_flop_cap(size, connected, workspace, merge_cost);
		if (cap >= 0.) workspace.set_intermediate_limit(size, cap, randomness);
		if (!connected && (!workspace.has_hyperedges || (cap >= 0. && randomness == 0.)))
			workspace.prepare_outer_products(binary, size, cap);
	}

	if (cap >= 0.) {
		if (connected)
			run_breadth_first_dispatch<true, true>(size, cap, randomness, rng, workspace, merge_cost);
		else
			run_breadth_first_dispatch<true, false>(size, cap, randomness, rng, workspace, merge_cost);
	} else {
		if (connected)
			run_breadth_first_dispatch<false, true>(size, cap, randomness, rng, workspace, merge_cost);
		else
			run_breadth_first_dispatch<false, false>(size, cap, randomness, rng, workspace, merge_cost);
	}
}

} // namespace detail

template <typename MergeCost = decltype(exact_flop_cost)>
inline void run_breadth_first(const std::vector<double>& weight, int size, bool connected,
                              double cost_cap, double randomness, std::default_random_engine& R,
                              breadth_first_workspace& workspace, const MergeCost& merge_cost = exact_flop_cost) {
	workspace.reset(size);
	precompute_weight_rec(weight, size, workspace.comb_size, workspace.incident_sum,
	                      workspace.weight_rec);
	if (connected || is_exact_flop_cost<MergeCost>)
		build_neighbor_masks(weight, size, workspace.comb_size, workspace.neighbor);
	const auto* w = workspace.weight_rec.data();
	auto mask_cost = [w, &merge_cost](int total, int left, int right) {
		return merge_cost(w[total], w[left], w[right]);
	};
	detail::solve_prepared<is_exact_flop_cost<MergeCost>>(weight, size, connected, cost_cap,
	                                                     randomness, R, workspace, mask_cost);
}

template <typename TransferCost = decltype(exact_flop_cost)>
inline void run_breadth_first(const WindowWeights& weights, bool connected,
                              double cost_cap, double randomness, std::default_random_engine& R,
                              breadth_first_workspace& workspace,
                              const TransferCost& transfer = exact_flop_cost) {
	const int size = weights.size;
	if (!weights.has_hyperedges()) {
		run_breadth_first(weights.binary, size, connected, cost_cap, randomness, R, workspace, transfer);
		return;
	}
	workspace.reset(size);
	precompute_hyperedge_tables(weights, workspace);
	constexpr bool flops_only = is_exact_flop_cost<TransferCost>;
	const bool need_greedy = cost_cap < 0. && size >= detail::greedy_cap_min_size;
	if (connected || (flops_only && (need_greedy || (cost_cap >= 0. && randomness == 0.))))
		build_neighbor_masks(weights, workspace.comb_size, workspace.neighbor);
	auto mask_cost = [&](int total, int left, int right) {
		const double flops = workspace.hyper_flop(total, left, right);
		if constexpr (flops_only) {
			return flops;
		} else {
			const auto& w = workspace.weight_rec;
			return transfer.combine(flops, transfer.transfer(w[total], w[left], w[right]));
		}
	};
	detail::solve_prepared<flops_only>(weights.binary, size, connected, cost_cap, randomness,
	                                   R, workspace, mask_cost);
}

// Emit the search tree as postorder merge records instead of allocating tree nodes.
inline int emit_merge_records(std::vector<MergeRecord>& result,
                              const std::vector<double>& weight_rec,
                              const std::vector<int>& left_child,
                              const std::vector<int>& right_child, int pos) {
	if (left_child[pos] != -1 && right_child[pos] != -1) {
		const int left = left_child[pos];
		const int right = right_child[pos];
		const int left_min = emit_merge_records(result, weight_rec, left_child, right_child, left);
		const int right_min =
		    emit_merge_records(result, weight_rec, left_child, right_child, right);
		const int this_min = std::min(left_min, right_min);
		const double this_cost = cost_domain::contraction_cost_from_weights(
		    weight_rec[pos], weight_rec[left], weight_rec[right]);
		result.push_back({left_min, right_min, weight_rec[pos], this_cost});
		return this_min;
	}
	return __builtin_ctz(static_cast<unsigned>(pos));
}

inline int emit_merge_records(std::vector<MergeRecord>& result,
                              const breadth_first_workspace& workspace, int pos) {
	if (!workspace.has_hyperedges)
		return emit_merge_records(result, workspace.weight_rec, workspace.left_child,
		                          workspace.right_child, pos);
	if (workspace.left_child[pos] != -1 && workspace.right_child[pos] != -1) {
		const int left = workspace.left_child[pos];
		const int right = workspace.right_child[pos];
		const int left_min = emit_merge_records(result, workspace, left);
		const int right_min = emit_merge_records(result, workspace, right);
		const int this_min = std::min(left_min, right_min);
		const double this_cost = workspace.hyper_flop(pos, left, right);
		result.push_back({left_min, right_min, workspace.weight_rec[pos], this_cost});
		return this_min;
	}
	return __builtin_ctz(static_cast<unsigned>(pos));
}

} // namespace nestopt

#endif
