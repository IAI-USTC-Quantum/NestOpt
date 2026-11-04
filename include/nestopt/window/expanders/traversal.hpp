#ifndef NESTOPT_WINDOW_EXPANDERS_TRAVERSAL_HPP
#define NESTOPT_WINDOW_EXPANDERS_TRAVERSAL_HPP

#include "nestopt/window/window.hpp"

namespace nestopt {

enum class TraversalOrder { bfs, dfs };

namespace detail {

template <TraversalOrder Order> struct TraversalExpander {
	std::shared_ptr<std::vector<TreeNode*>> leaves = std::make_shared<std::vector<TreeNode*>>();
	std::shared_ptr<std::vector<TreeNode*>> internal_nodes = std::make_shared<std::vector<TreeNode*>>();
	std::vector<TreeNode*> pending;

	template <typename Window, typename RandomEngine>
	WindowExpansion run(const Window&, TreeNode* root, std::size_t size, RandomEngine&) {
		// Do not overwrite lists retained by live windows or copied expanders.
		if (leaves.use_count() != 1)
			leaves = std::make_shared<std::vector<TreeNode*>>();
		if (internal_nodes.use_count() != 1)
			internal_nodes = std::make_shared<std::vector<TreeNode*>>();
		leaves->clear();
		internal_nodes->clear();
		pending.clear();
		leaves->reserve(size);
		internal_nodes->reserve(size);
		pending.reserve(size);
		pending.push_back(root);
		std::size_t first = 0;
		double contraction_cost = cost_domain::additive_zero();
		while (leaves->size() + pending.size() - first < size && first < pending.size()) {
			TreeNode* node;
			if constexpr (Order == TraversalOrder::dfs) {
				node = pending.back();
				pending.pop_back();
			} else {
				node = pending[first++];
			}
			// Counts are relative to the active view, including opaque frontier tensors.
			if (node->val.leaf_num == 1) {
				leaves->push_back(node);
				continue;
			}
			internal_nodes->push_back(node);
			contraction_cost = cost_domain::combine_cost(contraction_cost, node->val.this_cost);
			auto* left = node->left_child;
			auto* right = node->right_child;
			if (left->val.leaf_num < right->val.leaf_num)
				std::swap(left, right);
			// FIFO visits the smaller child first; LIFO descends into the larger child first.
			pending.push_back(right);
			pending.push_back(left);
		}
		leaves->insert(leaves->end(), pending.begin() + first, pending.end());
		return {leaves, internal_nodes, contraction_cost};
	}
};

} // namespace detail
} // namespace nestopt

#endif
