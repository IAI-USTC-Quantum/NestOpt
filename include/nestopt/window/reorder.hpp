#ifndef NESTOPT_WINDOW_REORDER_HPP
#define NESTOPT_WINDOW_REORDER_HPP

#include "nestopt/window/window.hpp"

#include <cassert>
#include <functional>
#include <queue>
#include <tuple>
#include <unordered_map>

namespace nestopt::detail {

inline TreeNode* join_component_outputs(std::vector<TreeNode*> pieces, ReuseContract& merge) {
	// Use the actual boundary, not cancellation-prone weights from an exact solve.
	const auto size = [&](const TreeNode* node) {
		double weight = cost_domain::weight_identity();
		for (const int edge : node->val.flat_inds)
			cost_domain::accumulate_weight(weight, merge.flat_edges.edge_weight[edge]);
		return weight;
	};
	using Output = std::pair<double, std::size_t>;
	std::priority_queue<Output, std::vector<Output>, std::greater<Output>> outputs;
	for (std::size_t i = 0; i < pieces.size(); ++i)
		outputs.emplace(size(pieces[i]), i);
	while (outputs.size() > 1) {
		auto a = outputs.top().second;
		outputs.pop();
		auto b = outputs.top().second;
		outputs.pop();
		if (b < a) std::swap(a, b);
		pieces[a] = merge(pieces[a], pieces[b], 0);
		outputs.emplace(size(pieces[a]), a);
	}
	return pieces.at(outputs.top().second);
}

// Delay disconnected pieces until they can join through a genuine bond. Keep
// the original traversal separate from the node pool, which is reused in place.
template <typename LatType>
bool separate_components(TreeWindow<LatType>& window) {
	// Even a physical-leaf window must preserve the Tree's frozen preprocessing.
	std::unordered_set<TreeNode*> boundary(window.leaves->begin(), window.leaves->end());
	for (const auto& [key, node] : window.owner().working_lat)
		boundary.insert(node.val);
	std::vector<TreeNode*> frontier, traversal{window.root};
	while (!traversal.empty()) {
		auto* node = traversal.back();
		traversal.pop_back();
		if (boundary.contains(node)) {
			frontier.push_back(node);
		} else {
			traversal.push_back(node->right_child);
			traversal.push_back(node->left_child);
		}
	}
	// Only extra preprocessing subtrees are hidden from a physical-leaf window.
	// The caller's frontier is opaque, even when its subtrees contain outer products.
#ifndef NDEBUG
	for (auto* leaf : frontier) {
		if (window.is_leaf(leaf))
			continue;
		std::vector<TreeNode*> pending{leaf};
		while (!pending.empty()) {
			auto* node = pending.back();
			pending.pop_back();
			if (node->is_leaf())
				continue;
			if (!share_index(node->left_child->val, node->right_child->val, window.flat_edges))
				throw std::invalid_argument("cannot remove an outer product inside a frozen frontier subtree");
			pending.push_back(node->left_child);
			pending.push_back(node->right_child);
		}
	}
#endif
	std::vector<TreeNode*> nodes;
	std::vector<std::tuple<TreeNode*, TreeNode*, TreeNode*>> order;
	visit_window_internal_nodes(window.root, frontier, [&](auto* node) {
		nodes.push_back(node);
		order.emplace_back(node, node->left_child, node->right_child);
	});
	if (nodes.empty())
		return true;
	auto root_indices = std::move(window.root->val.flat_inds);
	ReuseContract merge{window.flat_edges, nodes};
	std::unordered_map<TreeNode*, std::vector<TreeNode*>> pending;
	for (auto* leaf : frontier)
		pending.emplace(leaf, std::vector<TreeNode*>{leaf});
	NodeValue proposal;
	for (const auto& [node, left, right] : order) {
		auto pieces = std::move(pending.at(left));
		const auto& other = pending.at(right);
		pieces.insert(pieces.end(), other.begin(), other.end());
		pending.erase(left);
		pending.erase(right);
		while (pieces.size() > 1) {
			std::size_t a = pieces.size(), b = pieces.size();
			double best = 0.;
			for (std::size_t i = 0; i < pieces.size(); ++i)
				for (std::size_t j = i + 1; j < pieces.size(); ++j) {
					if (!share_index(pieces[i]->val, pieces[j]->val, window.flat_edges))
						continue;
					contract_value(proposal, pieces[i]->val, pieces[j]->val, window.flat_edges);
					if (a == pieces.size() || proposal.this_cost < best) {
						a = i;
						b = j;
						best = proposal.this_cost;
					}
				}
			if (a == pieces.size())
				break;
			pieces[a] = merge(pieces[a], pieces[b], 0);
			pieces.erase(pieces.begin() + b);
		}
		pending.emplace(node, std::move(pieces));
	}
	// Only complete components remain. Reinsert each product into the size queue.
	auto& pieces = pending.at(window.root);
	const bool connected = pieces.size() == 1;
	auto* result = join_component_outputs(std::move(pieces), merge);
	if (merge.used != nodes.size() || result != window.root)
		throw std::logic_error("component repair did not preserve the window root and node pool");
	assert(root_indices == window.root->val.flat_inds);
	window.root->val.flat_inds = std::move(root_indices);
	return connected;
}

} // namespace nestopt::detail

#endif

