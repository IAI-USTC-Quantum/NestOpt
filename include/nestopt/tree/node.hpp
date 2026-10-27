#ifndef NESTOPT_TREE_NODE_HPP
#define NESTOPT_TREE_NODE_HPP

#include "nestopt/numeric/cost_domain.hpp"
#include <tree/raw_tree.hpp>

#include <algorithm>
#include <cstddef>
#include <stdexcept>
#include <utility>
#include <vector>

namespace nestopt {

// Edge ids are positions in edge_weight. They remain stable while windows exist.
struct FlatEdges {
	std::vector<double> edge_weight;
	std::vector<int> edge_tag;

	FlatEdges() = default;

	// Weights use the configured cost domain, not the input file's log10 units.
	explicit FlatEdges(std::vector<double> weights)
	    : edge_weight(std::move(weights)), edge_tag(edge_weight.size(), 0) {}

	static FlatEdges from_log10(std::vector<double> weights) {
		for (auto& weight : weights)
			weight = cost_domain::weight_from_log(weight);
		return FlatEdges(std::move(weights));
	}

	void validate() const {
		if (edge_tag.size() != edge_weight.size())
			throw std::invalid_argument("flat edge weights and scratch tags have different sizes");
	}
};

struct NodeValue {
	// Nonnegative tensor ids belong to physical leaves; internal nodes use -1.
	int tensor_id = -1;
	// Scratch: this internal node is still free during solver writeback.
	bool exact_free = false;
	std::vector<int> flat_inds;
	double this_weight = cost_domain::weight_identity();
	double this_cost = cost_domain::additive_zero();
	double hist_max_weight = cost_domain::weight_identity();
	double contraction_cost = cost_domain::additive_zero();
	std::size_t children_num = 1;
	// Scratch count for the active CountedOptimizer layer; leaf solvers preserve it.
	std::size_t leaf_num = 0;
};

using TreeNode = tree::raw_tree<NodeValue>;

} // namespace nestopt

#endif
