#ifndef NESTOPT_PREPROCESS_PREPROCESS_HPP
#define NESTOPT_PREPROCESS_PREPROCESS_HPP
#include <iterator>
#include <map>
#include <set>
#include <stdexcept>
#include <string_view>
#include <utility>

#include "nestopt/numeric/cost_domain.hpp"

namespace nestopt {

enum class PreprocessMode { none, bounded, aggressive };

inline constexpr std::string_view preprocess_mode_name(PreprocessMode mode) {
	switch (mode) {
	case PreprocessMode::none:
		return "none";
	case PreprocessMode::bounded:
		return "bounded";
	case PreprocessMode::aggressive:
		return "aggressive";
	}
	throw std::invalid_argument("invalid preprocessing mode");
}

inline PreprocessMode parse_preprocess_mode(std::string_view value) {
	if (value == "none")
		return PreprocessMode::none;
	if (value == "bounded")
		return PreprocessMode::bounded;
	if (value == "aggressive")
		return PreprocessMode::aggressive;
	throw std::invalid_argument("preprocess must be none, bounded or aggressive");
}

// No-op preprocessor.
class NonPreprocess {
  public:
	// Intentionally leave the network unchanged.
	template <typename NetType, typename contract_type, typename absorb_type>
	void run(NetType& lat, absorb_type&& absorb_fun, contract_type&& contract_fun) {}
};

// Preprocessor wrapper that can exclude selected nodes from the reductions.
template <typename NodeKey> class Preprocess {
  public:
	std::set<NodeKey> avoids;
	PreprocessMode mode = PreprocessMode::aggressive;

	// Preserve the original aggressive preprocessing as the API default.
	Preprocess() = default;
	explicit Preprocess(PreprocessMode selected_mode) : mode(selected_mode) {}
	// Keep avoid nodes out of the reducible set.
	explicit Preprocess(const std::set<NodeKey>& p,
	                    PreprocessMode selected_mode = PreprocessMode::aggressive)
	    : avoids(p), mode(selected_mode) {}

	// Run preprocessing on the allowed subnetwork.
	template <typename NetType, typename contract_type, typename absorb_type>
	void run(NetType& lat, absorb_type&& absorb_fun, contract_type&& contract_fun) {
		if (mode == PreprocessMode::none)
			return;
		typename NetType::NodeKeySetType includes;
		for (const auto [k, v] : lat)
			if (!avoids.contains(k))
				includes.insert(k);
		preprocess(lat, includes, absorb_fun, contract_fun, mode);
	}

  private:
	static bool weight_no_greater(double value, double bound) {
		constexpr double relative_tolerance = 1e-7;
		if constexpr (cost_domain::is_linear)
			return value <= bound * (1. + relative_tolerance);
		else
			return value <= bound + relative_tolerance;
	}

	static bool aggressive_absorb_allowed(double shared_weight, double this_weight) {
		const double removed_weight = cost_domain::is_linear ? shared_weight * shared_weight : 2. * shared_weight;
		// Equal-size contractions can differ by a few ulps after weight accumulation.
		return weight_no_greater(this_weight, removed_weight);
	}

	static double combine_weight(double first, double second) {
		if constexpr (cost_domain::is_linear)
			return first * second;
		else
			return first + second;
	}

	// The aggressive rule preserves the historical boundary-weight criterion.
	template <typename NetType>
	static std::pair<bool, typename NetType::IterNode> search_aggressive(
	    typename NetType::IterNode& it, const typename NetType::NodeKeySetType& part) {
		std::map<typename NetType::NodeKeyType, double, typename NetType::TraitType::nodekey_less> legs;
		auto this_weight = it->second.val->val.this_weight;
		for (auto& [k, e] : it->second.inds) {
			if (e.edge_size() == 2 && part.contains(e.nb_key())) {
				auto [leg_it, inserted] =
				    legs.emplace(e.nb_key(), cost_domain::weight_identity());
				cost_domain::accumulate_weight(leg_it->second, e.val);
				if (aggressive_absorb_allowed(leg_it->second, this_weight))
					return {true, e.nb_node()};
			}
		}
		return {false, it};
	}

	// A bounded candidate has one or two distinct tensor neighbors. Contracting
	// it into a side with bond product p is allowed only when the other bond and
	// dangling-leg product q*o does not exceed p (q=1 with only one neighbor).
	// In the dense-FLOP model this bounds the optimal-cost loss by the forced
	// contraction's own cost; it does
	// not preserve the unconstrained optimum.
	template <typename NetType>
	static std::pair<bool, typename NetType::IterNode> search_bounded(
	    NetType& lat, typename NetType::IterNode& it,
	    const typename NetType::NodeKeySetType& part) {
		using SideMap =
		    std::map<typename NetType::NodeKeyType, double, typename NetType::TraitType::nodekey_less>;
		SideMap sides;
		double dangling_weight = cost_domain::weight_identity();
		for (auto& [key, edge] : it->second.inds) {
			if (edge.edge_size() == 1) {
				cost_domain::accumulate_weight(dangling_weight, edge.val);
				continue;
			}
			if (edge.edge_size() != 2 || edge.nb_key() == it->first ||
			    !part.contains(edge.nb_key()))
				return {false, it};
			auto [side, inserted] =
			    sides.emplace(edge.nb_key(), cost_domain::weight_identity());
			cost_domain::accumulate_weight(side->second, edge.val);
		}
		if (sides.size() == 1) {
			const auto& [key, weight] = *sides.begin();
			auto target = lat.find(key);
			if (target != lat.end() && cost_domain::has_connection(weight) &&
			    weight_no_greater(dangling_weight, weight))
				return {true, target};
			return {false, it};
		}
		if (sides.size() != 2)
			return {false, it};
		auto first_side = sides.begin();
		auto second_side = std::next(first_side);
		auto first = lat.find(first_side->first);
		auto second = lat.find(second_side->first);
		if (first == lat.end() || second == lat.end())
			return {false, it};

		const double moved_to_first = combine_weight(second_side->second, dangling_weight);
		const double moved_to_second = combine_weight(first_side->second, dangling_weight);
		const bool first_allowed = weight_no_greater(moved_to_first, first_side->second);
		const bool second_allowed = weight_no_greater(moved_to_second, second_side->second);
		if (!first_allowed && !second_allowed)
			return {false, it};
		if (first_allowed && !second_allowed)
			return {true, first};
		if (second_allowed && !first_allowed)
			return {true, second};

		// Both directions preserve tensor size. Compare a monotone proxy for the
		// one-step FLOP cost and retain deterministic map order on a tie.
		const double first_cost = combine_weight(first->second.val->val.this_weight, moved_to_first);
		const double second_cost = combine_weight(second->second.val->val.this_weight, moved_to_second);
		return {true, second_cost < first_cost ? second : first};
	}

	// Repeatedly apply the selected contractions to a fixed allowed node set.
	template <typename contract_type, typename absorb_type, typename NetType>
	static void preprocess(NetType& lat, const typename NetType::NodeKeySetType& part,
	                       absorb_type&& absorb_fun, contract_type&& contract_fun,
	                       PreprocessMode mode) {

		bool perform = true;
		while (perform) {
			perform = false;
			for (auto& p : part) {
				auto site_it = lat.find(p);
				if (site_it != lat.end()) {
					auto [succ, nb_it] = mode == PreprocessMode::bounded ?
					                             search_bounded<NetType>(lat, site_it, part) :
					                             search_aggressive<NetType>(site_it, part);
					if (succ) {
						perform = true;
						if (mode == PreprocessMode::bounded)
							lat.absorb(nb_it, site_it, absorb_fun, contract_fun);
						else
							lat.absorb(site_it, nb_it, absorb_fun, contract_fun);
					}
				}
			}
		}
	}
};

} // namespace nestopt
#endif
