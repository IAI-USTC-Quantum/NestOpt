#ifndef NESTOPT_BUILDERS_EXACT_HPP
#define NESTOPT_BUILDERS_EXACT_HPP
#include "nestopt/config.hpp"
#include "nestopt/kernels/exact/breadth_first.hpp"
#include "nestopt/builders/common.hpp"
#include <assert/assert.hpp>
#include <bit>
#include <random>
#include <unordered_map>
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

inline std::vector<std::pair<int, int>> exact_builder_contractions(const WindowWeights& weights,
                                                                 double cost_cap,
                                                                 std::default_random_engine& rand) {
	static thread_local breadth_first_workspace workspace;
	run_breadth_first(weights, false, cost_cap, 0.02, rand, workspace);
	const int full = (1 << weights.size) - 1;
	UTIL_ASSERT("ctree", TN_CHECK_LEVEL >= 0, workspace.calculated[full], "exact builder failed!")
	// Keep the result independent of scratch before invoking user callbacks.
	std::vector<std::pair<int, int>> contractions;
	contractions.reserve(weights.size - 1);
	emit_builder_contractions(contractions, workspace, full);
	return contractions;
}

// Contract a set of network nodes according to the exact breadth-first tree.
template <typename contract_type, typename absorb_type, typename NetType>
typename NetType::NodeKeyType
contract_breadth_first(NetType& lat, const typename NetType::NodeKeySetType& part,
                       std::default_random_engine& R, absorb_type&& absorb_fun,
                       contract_type&& contract_fun, double cost_cap = -1.) {

	const int g_size = static_cast<int>(part.size());
	std::vector<typename NetType::NodeKeyType> names;
	names.reserve(g_size);
	for (auto& p : part)
		names.push_back(p);
	if (g_size == 1)
		return names[0];
	if (g_size == 2) {
		lat.absorb(names[0], names[1], absorb_fun, contract_fun);
		return names[0];
	}

	WindowWeights weights;
	weights.size = g_size;
	weights.binary.assign(g_size * g_size, cost_domain::weight_identity());
	struct TouchedEdge {
		const typename NetType::EdgeType* edge;
		int mask;
		double val;
	};
	std::vector<TouchedEdge> touched;
	for (int i = 0; i < g_size; ++i)
		lat[names[i]].set_tag(-1);
	for (int i = 0; i < g_size; ++i) {
		const int bit = 1 << i;
		for (const auto& [k, ind] : lat[names[i]].inds) {
			auto& edge = *ind.edge_itr;
			if (edge.tag < 0) {
				edge.tag = static_cast<int>(touched.size());
				touched.push_back({&edge, bit, ind.val});
			} else {
				touched[edge.tag].mask |= bit;
			}
		}
	}
	for (const auto& entry : touched) {
		entry.edge->tag = 0;
		const int pop = std::popcount(static_cast<unsigned>(entry.mask));
		const bool external = entry.edge->open || static_cast<int>(entry.edge->size()) > pop;
		if (pop == 1) {
			const int i = std::countr_zero(static_cast<unsigned>(entry.mask));
			cost_domain::accumulate_weight(weights.binary[i * g_size + i], entry.val);
		} else if (pop == 2 && !external) {
			const int i = std::countr_zero(static_cast<unsigned>(entry.mask));
			const int j = std::countr_zero(static_cast<unsigned>(entry.mask ^ (1 << i)));
			cost_domain::accumulate_weight(weights.binary[i * g_size + i], entry.val);
			cost_domain::accumulate_weight(weights.binary[j * g_size + j], entry.val);
			cost_domain::accumulate_weight(weights.binary[i * g_size + j], entry.val);
		} else {
			weights.hyperedges.push_back({entry.mask, entry.val, external});
		}
	}

	const auto contractions = exact_builder_contractions(weights, cost_cap, R);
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
