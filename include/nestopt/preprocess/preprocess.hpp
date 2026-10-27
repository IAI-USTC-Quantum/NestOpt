#ifndef NESTOPT_PREPROCESS_PREPROCESS_HPP
#define NESTOPT_PREPROCESS_PREPROCESS_HPP
#include <map>
#include <set>
#include <utility>

#include "nestopt/numeric/cost_domain.hpp"

namespace nestopt {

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

	// Preprocess all nodes by default.
	Preprocess() = default;
	// Keep avoid nodes out of the reducible set.
	Preprocess(const std::set<NodeKey>& p) : avoids(p) {};

	// Run preprocessing on the allowed subnetwork.
	template <typename NetType, typename contract_type, typename absorb_type>
	void run(NetType& lat, absorb_type&& absorb_fun, contract_type&& contract_fun) {
		typename NetType::NodeKeySetType includes;
		for (const auto [k, v] : lat)
			if (!avoids.contains(k))
				includes.insert(k);
		preprocess(lat, includes, absorb_fun, contract_fun);
	}

  private:
	static bool preprocess_absorb_allowed(double shared_weight, double this_weight) {
		constexpr double relative_tolerance = 1e-7;
		const double removed_weight = cost_domain::is_linear ? shared_weight * shared_weight : 2. * shared_weight;
		// Equal-size contractions can differ by a few ulps after weight accumulation.
		return removed_weight >= this_weight * (1. - relative_tolerance);
	}

	// Search whether the current node can be safely absorbed into a neighbor
	// because their shared edge removes at least the current boundary weight.
	template <typename NetType>
	static std::pair<bool, typename NetType::IterNode>
	search_preprocess(typename NetType::IterNode& it, const typename NetType::NodeKeySetType& part) {
		std::map<typename NetType::NodeKeyType, double, typename NetType::TraitType::nodekey_less> legs;
		auto this_weight = it->second.val->val.this_weight;
		for (auto& [k, e] : it->second.inds) {
			if (e.edge_size() == 2 && part.contains(e.nb_key())) {
				auto [leg_it, inserted] =
				    legs.emplace(e.nb_key(), cost_domain::weight_identity());
				cost_domain::accumulate_weight(leg_it->second, e.val);
				if (preprocess_absorb_allowed(leg_it->second, this_weight))
					return {true, e.nb_node()};
			}
		}
		return {false, it};
	}

	// Repeatedly apply guaranteed boundary-weight-reducing contractions.
	template <typename contract_type, typename absorb_type, typename NetType>
	static void preprocess(NetType& lat, const typename NetType::NodeKeySetType& part,
	                       absorb_type&& absorb_fun, contract_type&& contract_fun) {

		bool perform = true;
		while (perform) {
			perform = false;
			for (auto& p : part) {
				auto site_it = lat.find(p);
				if (site_it != lat.end()) {
					auto [succ, nb_it] = search_preprocess<NetType>(site_it, part);
					if (succ) {
						perform = true;
						lat.absorb(site_it, nb_it, absorb_fun, contract_fun);
					}
				}
			}
		}
	}
};

} // namespace nestopt
#endif
