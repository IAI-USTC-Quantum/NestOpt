#pragma once

#include "nestopt/slice/annealing_state.hpp"

#include <functional>
#include <limits>

namespace nestopt {

struct SliceAnnealingRound {
	std::size_t round;
	double temperature;
	Rotation3Stats rotations;
	slice_sa::CutExchange exchange;
	double current_log10, best_log10;
	std::size_t best_attempt;
};

struct SliceAnnealingResult {
	std::vector<int> initial_cuts;
	Rotation3Stats rotations;
	std::size_t swap_attempts = 0, swap_accepted = 0, best_attempt = 0;
	double initial_log10 = 0., final_log10 = 0., best_log10 = 0.;
	CompactTree final_tree, best_tree;
};

// A cut changes the cost of contractions throughout the tree. This optimizer
// takes the whole topology, not an Agent window or an existing cut assignment.
struct SliceAnnealingOptimizer {
	std::size_t num_slices = 1, rounds = 100, rotations_per_round = 1000;
	double initial_temperature = 1., final_temperature = 0.05;
	std::function<void(const SliceAnnealingRound&)> on_round;

	template <typename Engine>
	SliceAnnealingResult run(const TensorNetwork& network, const std::vector<std::pair<int, int>>& order,
	                         Engine& rng) const {
		if (!rounds || !num_slices || rotations_per_round >= std::numeric_limits<std::size_t>::max() / rounds)
			throw std::invalid_argument("slice SA requires positive slice/round counts and a representable attempt count");
		if (!std::isfinite(initial_temperature) || !std::isfinite(final_temperature) ||
		    final_temperature < 0. || initial_temperature < final_temperature ||
		    (initial_temperature > 0. && final_temperature == 0.))
			throw std::invalid_argument("slice SA requires 0 < final temperature <= initial temperature, or both zero");
		network.validate();
		if (network.node_count() < 2) throw std::invalid_argument("slice SA needs at least one binary contraction");
		std::vector<int> uncut;
		for (int e = 0; e < static_cast<int>(network.bond_count()); ++e) {
			const bool eligible = network.type == TensorNetwork::Scale::linear ? network.bond_dimensions[e] > 1 :
			    cost_domain::weight_from_log(network.log_bond_dimensions[e]) > cost_domain::weight_identity();
			if (eligible) uncut.push_back(e);
		}
		if (num_slices >= uncut.size())
			throw std::invalid_argument("slice SA needs at least one uncut non-unit bond for a replacement");
		std::shuffle(uncut.begin(), uncut.end(), rng);
		SliceAnnealingResult result;
		result.initial_cuts.assign(uncut.end() - num_slices, uncut.end());
		uncut.resize(uncut.size() - num_slices);
		slice_sa::State state(network, CompactTree{order, {}}, result.initial_cuts);
		result.best_log10 = result.initial_log10 = state.log_total_cost();
		result.best_tree = state.snapshot();
		const auto consider_best = [&](std::size_t attempt) {
			const double cost = state.log_total_cost();
			if (cost < result.best_log10) {
				result.best_log10 = cost;
				result.best_attempt = attempt;
				result.best_tree = state.snapshot();
			}
		};

		std::uniform_int_distribution<std::size_t> cut_slot(0, num_slices - 1), uncut_slot(0, uncut.size() - 1);
		std::exponential_distribution<double> thermal(1.);
		for (std::size_t r = 0; r < rounds; ++r) {
			const double t = temperature(r);
			const auto offset = r * (rotations_per_round + 1);
			const auto rotations = slice_sa::rotate(state, rotations_per_round, t, rng,
			    [&](std::size_t step) { consider_best(offset + step); });
			result.rotations += rotations;
			const auto a = cut_slot(rng), b = uncut_slot(rng);
			const auto exchange = state.try_exchange(a, uncut[b], t == 0. ? 0. : t * thermal(rng));
			++result.swap_attempts;
			if (exchange.accepted) {
				uncut[b] = exchange.released;
				++result.swap_accepted;
				consider_best(offset + rotations_per_round + 1);
			}
			if (on_round) on_round({r + 1, t, rotations, exchange, state.log_total_cost(), result.best_log10,
			                        result.best_attempt});
		}
		result.final_log10 = state.log_total_cost();
		result.final_tree = state.snapshot();
		return result;
	}

  private:
	double temperature(std::size_t r) const {
		if (r == 0 || initial_temperature == final_temperature) return initial_temperature;
		if (r == rounds - 1) return final_temperature;
		return std::exp(std::lerp(std::log(initial_temperature), std::log(final_temperature),
		                          static_cast<double>(r) / static_cast<double>(rounds - 1)));
	}
};

} // namespace nestopt
