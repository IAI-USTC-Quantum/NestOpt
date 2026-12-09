#ifndef NESTOPT_BUILDERS_RANDOM_HPP
#define NESTOPT_BUILDERS_RANDOM_HPP

#include "nestopt/config.hpp"
#include "nestopt/builders/common.hpp"
#include <assert/assert.hpp>
#include <algorithm>
#include <iterator>
#include <random>
#include <utility>
#include <vector>

namespace nestopt {

class RandomBuilder {
  public:
	template <typename NetType, typename contract_type, typename absorb_type>
	typename NetType::NodeValType run(NetType& lat, absorb_type&& absorb_fun,
	                                  contract_type&& contract_fun,
	                                  std::default_random_engine& rand) {
		typename NetType::NodeKeySetType final;
		for (const auto& p : disconnect(lat))
			final.insert(contract_unbalanced_random(lat, p, rand, absorb_fun, contract_fun));
		return lat.contract(final, absorb_fun, contract_fun);
	}

  private:
	// Pick a uniformly random adjacent node inside left.
	template <typename NetType>
	static std::pair<typename NetType::NodeKeyType, bool>
	find_rand_neighbor(NetType& lat, const typename NetType::NodeKeyType& p,
	                   const typename NetType::NodeKeySetType& left, std::default_random_engine& R) {
		typename NetType::NodeKeySetType nbs;
		auto it1 = lat.find(p);
		for (auto& e : it1->second.inds) {
			if (e.second.edge_size() < 2 || !cost_domain::has_connection(e.second.val))
				continue;
			for (auto& ep : e.second.edge()) {
				const auto& nb_key = ep->second.node_itr->first;
				if (nb_key != p && left.contains(nb_key))
					nbs.insert(nb_key);
			}
		}
		if (nbs.size() > 0) {
			std::vector<typename NetType::NodeKeyType> nb;
			std::sample(nbs.begin(), nbs.end(), std::back_inserter(nb), 1, R);
			return {nb[0], true};
		} else
			return {p, false};
	}

	template <typename KeySetType>
	static typename KeySetType::key_type find_rand_site(KeySetType& part, std::default_random_engine& R) {
		std::vector<typename KeySetType::key_type> root;
		std::sample(part.begin(), part.end(), std::back_inserter(root), 1, R);
		return root[0];
	}

	// Repeatedly absorb a random neighbor into a random site.
	template <typename contract_type, typename absorb_type, typename NetType>
	static typename NetType::NodeKeyType
	contract_unbalanced_random(NetType& lat, const typename NetType::NodeKeySetType& part,
	                           std::default_random_engine& rand, absorb_type&& absorb_fun,
	                           contract_type&& contract_fun) {
		if (part.size() == 1)
			return *(part.begin());
		auto left = part;
		while (left.size() > 1) {
			auto p = find_rand_site(left, rand);
			auto [nb, succ] = find_rand_neighbor(lat, p, left, rand);
			UTIL_ASSERT("ctree", TN_CHECK_LEVEL >= 0, succ, "tn is not connected!")
			lat.absorb(p, nb, absorb_fun, contract_fun);
			left.erase(nb);
		}
		return *(left.begin());
	}
};

} // namespace nestopt

#endif
