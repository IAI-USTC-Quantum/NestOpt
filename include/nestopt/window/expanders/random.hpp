#ifndef NESTOPT_WINDOW_EXPANDERS_RANDOM_HPP
#define NESTOPT_WINDOW_EXPANDERS_RANDOM_HPP

#include "nestopt/window/window.hpp"

#include <random>
#include <vector>

namespace nestopt {

struct RandomExpander {
	std::shared_ptr<std::vector<TreeNode*>> leaves = std::make_shared<std::vector<TreeNode*>>();
	std::shared_ptr<std::vector<TreeNode*>> internal_nodes = std::make_shared<std::vector<TreeNode*>>();
	std::vector<TreeNode*> expandable;

	template <typename Window, typename RandomEngine>
	WindowExpansion run(const Window&, TreeNode* root, std::size_t size,
	                    RandomEngine& rand) {
		// A live window still needs its lists; reuse only unshared storage.
		if (leaves.use_count() != 1)
			leaves = std::make_shared<std::vector<TreeNode*>>();
		if (internal_nodes.use_count() != 1)
			internal_nodes = std::make_shared<std::vector<TreeNode*>>();
		leaves->clear();
		internal_nodes->clear();
		expandable.clear();
		leaves->reserve(size);
		internal_nodes->reserve(size);
		expandable.reserve(size);
		double contraction_cost = cost_domain::additive_zero();
		// The calling optimizer has prepared counts relative to this view.
		if (root->val.leaf_num == 1)
			leaves->push_back(root);
		else
			expandable.push_back(root);
		while (leaves->size() + expandable.size() < size && !expandable.empty()) {
			const auto pos = std::uniform_int_distribution<std::size_t>(0, expandable.size() - 1)(rand);
			auto* node = expandable[pos];
			expandable[pos] = expandable.back();
			expandable.pop_back();
			internal_nodes->push_back(node);
			contraction_cost = cost_domain::combine_cost(contraction_cost, node->val.this_cost);
			for (auto* child : {node->left_child, node->right_child}) {
				if (child->val.leaf_num == 1)
					leaves->push_back(child);
				else
					expandable.push_back(child);
			}
		}
		leaves->insert(leaves->end(), expandable.begin(), expandable.end());
		return {leaves, internal_nodes, contraction_cost};
	}
};

} // namespace nestopt

#endif
