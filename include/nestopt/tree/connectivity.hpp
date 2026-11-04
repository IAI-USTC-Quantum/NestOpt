#ifndef NESTOPT_TREE_CONNECTIVITY_HPP
#define NESTOPT_TREE_CONNECTIVITY_HPP

#include "nestopt/tree/contract.hpp"

#include <unordered_map>

namespace nestopt {

// Used when an outer-product subtree may be reconnected by tensors above it.
// Dangling, dimension-one and sliced-away indices do not connect distinct tensors.
inline bool connected_tensor_subnetwork(const TreeNode* root, const FlatEdges& edges) {
	std::vector<const TreeNode*> pending{root};
	std::vector<std::size_t> parent;
	std::unordered_map<int, std::size_t> endpoints;
	std::size_t components = 0;
	const auto find = [&](std::size_t i) {
		while (parent[i] != i) {
			parent[i] = parent[parent[i]];
			i = parent[i];
		}
		return i;
	};
	while (!pending.empty()) {
		const auto* node = pending.back();
		pending.pop_back();
		if (!node->is_leaf()) {
			pending.push_back(node->left_child);
			pending.push_back(node->right_child);
			continue;
		}
		const auto index = parent.size();
		parent.push_back(index);
		++components;
		for (int edge : node->val.flat_inds) {
			if (!cost_domain::has_connection(edges.edge_weight[edge]))
				continue;
			const auto [it, inserted] = endpoints.emplace(edge, index);
			if (inserted)
				continue;
			const auto a = find(index), b = find(it->second);
			if (a != b) {
				parent[a] = b;
				--components;
			}
		}
	}
	return components == 1;
}

} // namespace nestopt

#endif
