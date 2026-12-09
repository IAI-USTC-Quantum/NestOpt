#ifndef NESTOPT_KERNELS_EXACT_BREADTH_FIRST_HPP
#define NESTOPT_KERNELS_EXACT_BREADTH_FIRST_HPP

#include "nestopt/numeric/cost_domain.hpp"
#include "nestopt/kernels/exact/weight_rec.hpp"
#include "nestopt/window/weight.hpp"
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <optional>
#include <random>
#include <tuple>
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
inline bool check_connected(int total, int* neighbor) {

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

	// Resize tables for a problem size and clear only entries used this round.
	void reset(int size) {
		comb_size = 1 << size;
		table_size = size * comb_size;
		has_hyperedges = false;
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
			if constexpr (Connected) {
				if ((neighbor_data[left] & right) == 0)
					continue;
			}
			const double pair_cost = merge_cost(pair, left, right);
			if constexpr (HasCostCap) {
				if (pair_cost >= initial_reject_cost)
					continue;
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
		if constexpr (Connected) {
			if (!check_connected(total, neighbor)) {
				continue;
			}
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
			if constexpr (Connected) {
				if (!check_connected(total, neighbor_data)) {
					next_same_popcount_mask(total);
					continue;
				}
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

template <bool HasCostCap, bool Connected, typename MergeCost>
void run_breadth_first_inner(const std::vector<double>& weight, int size, double cost_cap,
                             double randomness, std::default_random_engine& R,
                             breadth_first_workspace& workspace, const MergeCost& merge_cost) {
	workspace.reset(size);
	precompute_weight_rec(weight, size, workspace.comb_size, workspace.incident_sum,
	                      workspace.weight_rec);
	if constexpr (Connected)
		build_neighbor_masks(weight, size, workspace.comb_size, workspace.neighbor);
	const auto* w = workspace.weight_rec.data();
	auto mask_cost = [w, &merge_cost](int total, int left, int right) {
		return merge_cost(w[total], w[left], w[right]);
	};
	run_breadth_first_dispatch<HasCostCap, Connected>(size, cost_cap, randomness, R, workspace, mask_cost);
}

// Keep the FLOP-only merge arithmetic branch-free when no transfer objective is used.
inline constexpr auto exact_flop_cost = [](double out, double left, double right) {
	return cost_domain::contraction_cost_from_weights(out, left, right);
};

template <typename MergeCost = decltype(exact_flop_cost)>
inline void run_breadth_first(const std::vector<double>& weight, int size, bool connected,
                              double cost_cap, double randomness, std::default_random_engine& R,
                              breadth_first_workspace& workspace, const MergeCost& merge_cost = exact_flop_cost) {
	if (cost_cap >= 0.) {
		if (connected)
			run_breadth_first_inner<true, true>(weight, size, cost_cap, randomness, R, workspace, merge_cost);
		else
			run_breadth_first_inner<true, false>(weight, size, cost_cap, randomness, R, workspace, merge_cost);
	} else {
		if (connected)
			run_breadth_first_inner<false, true>(weight, size, cost_cap, randomness, R, workspace, merge_cost);
		else
			run_breadth_first_inner<false, false>(weight, size, cost_cap, randomness, R, workspace, merge_cost);
	}
}

template <bool HasCostCap, bool Connected, typename TransferCost>
void run_breadth_first_window_inner(const WindowWeights& weights, double cost_cap,
                                    double randomness, std::default_random_engine& R,
                                    breadth_first_workspace& workspace, const TransferCost& transfer) {
	const int size = weights.size;
	workspace.reset(size);
	precompute_hyperedge_tables(weights, workspace);
	if constexpr (Connected)
		build_neighbor_masks(weights, workspace.comb_size, workspace.neighbor);
	if (!workspace.has_hyperedges) {
		const auto* w = workspace.weight_rec.data();
		if constexpr (std::is_same_v<std::remove_cvref_t<TransferCost>,
		                             std::remove_cvref_t<decltype(exact_flop_cost)>>) {
			auto mask_cost = [w](int total, int left, int right) {
				return cost_domain::contraction_cost_from_weights(w[total], w[left], w[right]);
			};
			run_breadth_first_dispatch<HasCostCap, Connected>(size, cost_cap, randomness, R, workspace, mask_cost);
		} else {
			auto mask_cost = [w, &transfer](int total, int left, int right) {
				return transfer(w[total], w[left], w[right]);
			};
			run_breadth_first_dispatch<HasCostCap, Connected>(size, cost_cap, randomness, R, workspace, mask_cost);
		}
	} else {
		const auto* u = workspace.cost_u.data();
		const auto* v = workspace.cost_v.data();
		if constexpr (std::is_same_v<std::remove_cvref_t<TransferCost>,
		                             std::remove_cvref_t<decltype(exact_flop_cost)>>) {
			auto mask_cost = [u, v](int total, int left, int right) {
				if constexpr (cost_domain::is_linear)
					return u[total] * v[left] * v[right];
				else
					return u[total] + v[left] + v[right];
			};
			run_breadth_first_dispatch<HasCostCap, Connected>(size, cost_cap, randomness, R, workspace, mask_cost);
		} else {
			const auto* w = workspace.weight_rec.data();
			auto mask_cost = [u, v, w, &transfer](int total, int left, int right) {
				const double flops = cost_domain::is_linear ? (u[total] * v[left] * v[right])
				                                            : (u[total] + v[left] + v[right]);
				return transfer.combine(flops, transfer.transfer(w[total], w[left], w[right]));
			};
			run_breadth_first_dispatch<HasCostCap, Connected>(size, cost_cap, randomness, R, workspace, mask_cost);
		}
	}
}

template <typename TransferCost = decltype(exact_flop_cost)>
inline void run_breadth_first(const WindowWeights& weights, bool connected,
                              double cost_cap, double randomness, std::default_random_engine& R,
                              breadth_first_workspace& workspace,
                              const TransferCost& transfer = exact_flop_cost) {
	if (cost_cap >= 0.) {
		if (connected)
			run_breadth_first_window_inner<true, true>(weights, cost_cap, randomness, R, workspace, transfer);
		else
			run_breadth_first_window_inner<true, false>(weights, cost_cap, randomness, R, workspace, transfer);
	} else {
		if (connected)
			run_breadth_first_window_inner<false, true>(weights, cost_cap, randomness, R, workspace, transfer);
		else
			run_breadth_first_window_inner<false, false>(weights, cost_cap, randomness, R, workspace, transfer);
	}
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
