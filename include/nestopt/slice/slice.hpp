#ifndef NESTOPT_SLICE_SLICE_HPP
#define NESTOPT_SLICE_SLICE_HPP

#include "nestopt/tree/contract.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <vector>

namespace nestopt {

inline bool contains_edge(const TreeNode* node, int edge) {
	return std::binary_search(node->val.flat_inds.begin(), node->val.flat_inds.end(), edge);
}

// Parents precede children. Counts and cumulative cost caches are not needed.
inline std::vector<TreeNode*> slice_nodes(TreeNode* root) {
	std::vector<TreeNode*> nodes;
	if (root)
		nodes.push_back(root);
	for (std::size_t i = 0; i < nodes.size(); ++i) {
		auto* node = nodes[i];
		if (!node->is_leaf()) {
			nodes.push_back(node->left_child);
			nodes.push_back(node->right_child);
		}
	}
	return nodes;
}

// Compare D * C_after = affected_cost + D * unaffected_cost.
// Sum both parts directly: subtracting affected_cost from the total can lose
// the unaffected contractions when their costs differ by many orders of magnitude.
template <typename Visitor>
void visit_slice_scores(const std::vector<TreeNode*>& nodes, const FlatEdges& edges, Visitor visit) {
	std::vector<const TreeNode*> contractions;
	std::vector<bool> present(edges.edge_weight.size(), false);
	double max_cost = 0.;
	for (const auto* node : nodes) {
		if (node->is_leaf()) {
			for (int edge : node->val.flat_inds)
				present[edge] = true;
		} else {
			const double cost = cost_domain::to_log(node->val.this_cost);
			if (contractions.empty() || cost > max_cost)
				max_cost = cost;
			contractions.push_back(node);
		}
	}
	std::vector<long double> costs;
	costs.reserve(contractions.size());
	for (const auto* node : contractions)
		costs.push_back(std::pow(10.L, static_cast<long double>(cost_domain::to_log(node->val.this_cost)) - max_cost));

	for (std::size_t edge = 0; edge < edges.edge_weight.size(); ++edge) {
		if (!present[edge] || edges.edge_weight[edge] <= cost_domain::weight_identity())
			continue;
		long double affected = 0., unaffected = 0.;
		for (std::size_t i = 0; i < contractions.size(); ++i) {
			const auto* node = contractions[i];
			if (contains_edge(node->left_child, edge) || contains_edge(node->right_child, edge))
				affected += costs[i];
			else
				unaffected += costs[i];
		}
		const long double log_dimension = cost_domain::weight_score_to_log(edges.edge_weight[edge]);
		long double score = 0.;
		if (unaffected == 0.) {
			if (affected > 0.)
				score = std::log10(affected);
		} else if (affected == 0.) {
			score = std::log10(unaffected) + log_dimension;
		} else {
			const auto a = std::log10(affected);
			const auto b = std::log10(unaffected) + log_dimension;
			score = std::max(a, b) + std::log1p(std::pow(10.L, -std::abs(a - b))) / std::log(10.L);
		}
		visit(static_cast<int>(edge), score);
	}
}

inline int choose_slice(const std::vector<TreeNode*>& nodes, const FlatEdges& edges) {
	int best_edge = -1;
	long double best_score = 0.;
	visit_slice_scores(nodes, edges, [&](int edge, long double score) {
		if (best_edge == -1 || score < best_score) {
			best_edge = edge;
			best_score = score;
		}
	});
	if (best_edge == -1)
		throw std::runtime_error("no unsliced edge with dimension greater than one");
	return best_edge;
}

inline void apply_slice(const std::vector<TreeNode*>& nodes, FlatEdges& edges, int edge) {
	const double weight = edges.edge_weight[edge];
	// Read each child's old indices before visiting that child.
	for (auto* node : nodes) {
		if (!node->is_leaf() &&
		    (contains_edge(node->left_child, edge) || contains_edge(node->right_child, edge))) {
			if constexpr (cost_domain::is_linear)
				node->val.this_cost /= weight * weight;
			else
				node->val.this_cost -= weight;
		}
		auto& inds = node->val.flat_inds;
		const auto pos = std::lower_bound(inds.begin(), inds.end(), edge);
		if (pos != inds.end() && *pos == edge) {
			const auto idx = static_cast<std::size_t>(pos - inds.begin());
			inds.erase(pos);
			if (!node->val.flat_counts.empty())
				node->val.flat_counts.erase(node->val.flat_counts.begin() + idx);
			cost_domain::remove_weight(node->val.this_weight, weight);
		}
	}
	edges.edge_weight[edge] = cost_domain::weight_identity();
	for (auto it = nodes.rbegin(); it != nodes.rend(); ++it) {
		auto& value = (*it)->val;
		if ((*it)->is_leaf()) {
			value.contraction_cost = cost_domain::additive_zero();
			value.hist_max_weight = value.this_weight;
		} else {
			fix_node_cost(*it);
		}
	}
}

} // namespace nestopt

#endif
