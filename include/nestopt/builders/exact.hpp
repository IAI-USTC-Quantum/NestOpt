#ifndef NESTOPT_BUILDERS_EXACT_HPP
#define NESTOPT_BUILDERS_EXACT_HPP
#include "nestopt/config.hpp"
#include "nestopt/kernels/exact/breadth_first.hpp"
#include "nestopt/builders/common.hpp"
#include <assert/assert.hpp>
#include <random>
#include <utility>
#include <vector>

namespace nestopt {

// Preserve left-then-right traversal and the left survivor used by lat.absorb.
inline int emit_builder_contractions(std::vector<std::pair<int, int>>& result,
                                     const breadth_first_workspace& workspace, int total) {
	if (workspace.left_child[total] == -1)
		return __builtin_ctz(static_cast<unsigned>(total));
	const int left = emit_builder_contractions(result, workspace, workspace.left_child[total]);
	const int right = emit_builder_contractions(result, workspace, workspace.right_child[total]);
	result.emplace_back(left, right);
	return left;
}

inline std::vector<std::pair<int, int>> exact_builder_contractions(const std::vector<double>& weight,
                                                                 int size, double cost_cap,
                                                                 std::default_random_engine& rand) {
	static thread_local breadth_first_workspace workspace;
	run_breadth_first(weight, size, false, cost_cap, 0.02, rand, workspace);
	const int full = (1 << size) - 1;
	UTIL_ASSERT("ctree", TN_CHECK_LEVEL >= 0, workspace.calculated[full], "exact builder failed!")
	// Keep the result independent of scratch before invoking user callbacks.
	std::vector<std::pair<int, int>> contractions;
	contractions.reserve(size - 1);
	emit_builder_contractions(contractions, workspace, full);
	return contractions;
}

// Contract a set of network nodes according to the exact breadth-first tree.
template <typename contract_type, typename absorb_type, typename NetType>
typename NetType::NodeKeyType
contract_breadth_first(NetType& lat, const typename NetType::NodeKeySetType& part,
                       std::default_random_engine& R, absorb_type&& absorb_fun,
                       contract_type&& contract_fun, double cost_cap = -1.) {

	int g_size = part.size();
	std::vector<double> weight(g_size * g_size, cost_domain::weight_identity());
	std::vector<typename NetType::NodeKeyType> names(g_size);
	int i = 0;
	for (auto& p : part) {
		lat[p].set_tag(i);
		names[i] = p;
		i++;
	}
	if (g_size == 1)
		return names[0];
	if (g_size == 2) {
		lat.absorb(names[0], names[1], absorb_fun, contract_fun);
		return names[0];
	}

	i = 0;
	for (auto& p : part) {
		lat[p].const_visit_ind([&](auto& ind, auto& temp) {
			cost_domain::accumulate_weight(weight[g_size * i + temp], ind.val);
			if (i != temp) // in this case, the index is not dangling
				cost_domain::accumulate_weight(weight[g_size * i + i], ind.val);
		});
		lat[p].set_tag(i);
		i++;
	}

	const auto contractions = exact_builder_contractions(weight, g_size, cost_cap, R);
	for (const auto& [left, right] : contractions)
		lat.absorb(names[left], names[right], absorb_fun, contract_fun);
	return names[contractions.back().first];
}

// Builder wrapper that exact-contracts each connected component, then combines.
class ExactBuilder {
  public:
	// Build and apply an exact contraction tree for the current network.
	template <typename NetType, typename contract_type, typename absorb_type>
	typename NetType::NodeValType run(NetType& lat, absorb_type&& absorb_fun,
	                                  contract_type&& contract_fun,
	                                  std::default_random_engine& rand) {

		auto parts = disconnect(lat);

		typename NetType::NodeKeySetType final;
		for (auto& p : parts) {
			final.insert(contract_breadth_first(lat, p, rand, absorb_fun, contract_fun));
		}
		return lat.at(lat.absorb(final, absorb_fun, contract_fun)).val;
	}
};

} // namespace nestopt
#endif
