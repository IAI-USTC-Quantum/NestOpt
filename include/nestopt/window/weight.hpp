#ifndef NESTOPT_WINDOW_WEIGHT_HPP
#define NESTOPT_WINDOW_WEIGHT_HPP

#include "nestopt/numeric/cost_domain.hpp"

#include <vector>

namespace nestopt {

// Only the diagonal and upper triangle are materialized. Consumers read i < j
// entries of the symmetric matrix; edge_tag is scratch.
template <typename TreeType, typename FlatEdgeContext>
void reduce_weight(const std::vector<TreeType*>& groups, std::vector<double>& red_weight,
                   FlatEdgeContext& flat_edges) {
	const int g_size = static_cast<int>(groups.size());
	red_weight.assign(g_size * g_size, cost_domain::weight_identity());
	auto* edge_tag = flat_edges.edge_tag.data();
	const auto* edge_weight = flat_edges.edge_weight.data();
	auto* red_weight_data = red_weight.data();

	for (int i = 0; i < g_size; ++i) {
		const auto& flat_inds = groups[i]->val.flat_inds;
		for (const int edge_id : flat_inds)
			edge_tag[edge_id] = i;
	}

	for (int i = 0; i < g_size; ++i) {
		auto* row = red_weight_data + g_size * i;
		const auto& flat_inds = groups[i]->val.flat_inds;
		double weight = cost_domain::weight_identity();
		for (const int edge_id : flat_inds) {
			const double this_weight = edge_weight[edge_id];
			const int tag = edge_tag[edge_id];
			cost_domain::accumulate_weight(weight, this_weight);
			if (i < tag)
				cost_domain::accumulate_weight(row[tag], this_weight);
		}
		row[i] = weight;
	}
}

} // namespace nestopt

#endif
