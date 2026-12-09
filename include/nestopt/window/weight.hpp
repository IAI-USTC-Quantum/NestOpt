#ifndef NESTOPT_WINDOW_WEIGHT_HPP
#define NESTOPT_WINDOW_WEIGHT_HPP

#include "nestopt/numeric/cost_domain.hpp"

#include <bit>
#include <vector>

namespace nestopt {

struct WindowHyperedge {
	int mask = 0;
	double weight = cost_domain::weight_identity();
	bool external = false;
};

struct WindowWeights {
	int size = 0;
	// Upper triangle + diagonal pairwise weights for binary and window-dangling edges.
	std::vector<double> binary;
	// Window-active hyperedges: popcount(mask) >= 3, or popcount(mask) == 2 && external.
	std::vector<WindowHyperedge> hyperedges;

	bool has_hyperedges() const noexcept { return !hyperedges.empty(); }
};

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

// Build window weights for exact DP, preserving the fast binary matrix when no
// window-active hyperedges are present.
template <typename TreeType, typename FlatEdgeContext>
void reduce_window_weights(const std::vector<TreeType*>& groups, WindowWeights& out,
                           FlatEdgeContext& flat_edges) {
	const int g_size = static_cast<int>(groups.size());
	out.size = g_size;
	out.hyperedges.clear();
	if (!flat_edges.has_hyperedges) {
		reduce_weight(groups, out.binary, flat_edges);
		return;
	}
	out.binary.assign(g_size * g_size, cost_domain::weight_identity());
	auto* edge_tag = flat_edges.edge_tag.data();
	const auto* edge_weight = flat_edges.edge_weight.data();
	const auto* edge_degree = flat_edges.edge_degree.data();

	struct TouchedEdge {
		int edge_id;
		int mask;
		int count;
	};
	std::vector<TouchedEdge> touched;
	for (int i = 0; i < g_size; ++i)
		for (const int edge_id : groups[i]->val.flat_inds)
			edge_tag[edge_id] = -1;
	for (int i = 0; i < g_size; ++i) {
		const auto& inds = groups[i]->val.flat_inds;
		const auto& counts = groups[i]->val.flat_counts;
		const int bit = 1 << i;
		for (std::size_t j = 0; j < inds.size(); ++j) {
			const int edge_id = inds[j];
			int slot = edge_tag[edge_id];
			if (slot < 0) {
				slot = static_cast<int>(touched.size());
				edge_tag[edge_id] = slot;
				touched.push_back({edge_id, bit, counts[j]});
			} else {
				touched[slot].mask |= bit;
				touched[slot].count += counts[j];
			}
		}
	}
	for (const auto& entry : touched) {
		edge_tag[entry.edge_id] = 0;
		const double w = edge_weight[entry.edge_id];
		const int pop = std::popcount(static_cast<unsigned>(entry.mask));
		const bool external = entry.count < edge_degree[entry.edge_id];
		if (pop == 1) {
			const int i = std::countr_zero(static_cast<unsigned>(entry.mask));
			cost_domain::accumulate_weight(out.binary[i * g_size + i], w);
		} else if (pop == 2 && !external) {
			const int i = std::countr_zero(static_cast<unsigned>(entry.mask));
			const int j = std::countr_zero(static_cast<unsigned>(entry.mask ^ (1 << i)));
			cost_domain::accumulate_weight(out.binary[i * g_size + i], w);
			cost_domain::accumulate_weight(out.binary[j * g_size + j], w);
			cost_domain::accumulate_weight(out.binary[i * g_size + j], w);
		} else {
			out.hyperedges.push_back({entry.mask, w, external});
		}
	}
}

} // namespace nestopt

#endif
