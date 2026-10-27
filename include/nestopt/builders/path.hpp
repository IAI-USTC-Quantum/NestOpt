#ifndef NESTOPT_BUILDERS_PATH_HPP
#define NESTOPT_BUILDERS_PATH_HPP
#include <random>
#include <utility>
#include <vector>

namespace nestopt {

// Builder that contracts nodes in a prescribed linear path order.
template <typename NodeKey> class PathBuilder {
  public:
	std::vector<NodeKey> path;

	// Store the externally provided node order.
	PathBuilder(const std::vector<NodeKey>& p) : path(p) {};

	// Replay the path on the current network, skipping nodes already absent.
	template <typename NetType, typename contract_type, typename absorb_type>
	typename NetType::NodeValType run(NetType& lat, absorb_type&& absorb_fun,
	                                  contract_type&& contract_fun, std::default_random_engine&) {

		NodeKey site_0;
		bool found_0 = false;
		for (auto& site : path)
			if (!found_0) {
				found_0 = lat.contains(site);
				if (found_0)
					site_0 = site;
			} else {
				if (lat.contains(site))
					lat.absorb(site_0, site, absorb_fun, contract_fun);
			}

		return lat[site_0].val;
	}
};

// Builder that contracts a prescribed list of ordered node pairs.
template <typename NodeKey> class BiPathBuilder {
  public:
	std::vector<std::pair<NodeKey, NodeKey>> path;

	// Store the externally provided pair contraction path.
	BiPathBuilder(const std::vector<std::pair<NodeKey, NodeKey>>& p) : path(p) {};

	// Replay all pair contractions exactly as given.
	template <typename NetType, typename contract_type, typename absorb_type>
	typename NetType::NodeValType run(NetType& lat, absorb_type&& absorb_fun,
	                                  contract_type&& contract_fun, std::default_random_engine&) {

		for (auto& [site1, site2] : path)
			lat.absorb(site1, site2, absorb_fun, contract_fun);

		return lat[path.back().first].val;
	}
};

} // namespace nestopt
#endif
