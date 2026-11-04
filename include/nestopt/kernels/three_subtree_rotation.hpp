#ifndef NESTOPT_KERNELS_THREE_SUBTREE_ROTATION_HPP
#define NESTOPT_KERNELS_THREE_SUBTREE_ROTATION_HPP

#include "nestopt/tree/contract.hpp"

#include <cassert>

namespace nestopt {

// Scratch space for one NNI proposal; no tree is changed until apply is called.
struct ThreeSubtreeRotation {
	TreeNode* lower = nullptr;
	TreeNode* upper = nullptr;
	TreeNode* exchanged_child = nullptr;
	TreeNode* sibling = nullptr;
	bool exchange_left = false;
	bool lower_is_left = false;
	NodeValue lower_value;
	NodeValue upper_value;
};

// Exchange one child of lower with lower's sibling. The same edge and child
// side undo the move, so uniform edge/side sampling gives symmetric proposals.
inline bool propose_three_subtree_rotation(TreeNode* lower, bool exchange_left,
                                           const FlatEdges& edges, bool connected,
                                           ThreeSubtreeRotation& proposal) {
	assert(lower && lower->parent && lower->left_child && lower->right_child);
	proposal.lower = nullptr;
	auto* upper = lower->parent;
	const bool lower_is_left = upper->left_child == lower;
	auto* sibling = lower_is_left ? upper->right_child : upper->left_child;
	auto* exchanged = exchange_left ? lower->left_child : lower->right_child;
	auto* kept = exchange_left ? lower->right_child : lower->left_child;
	if (connected && !share_index(sibling->val, kept->val, edges))
		return false;
	if (exchange_left)
		contract_value(proposal.lower_value, sibling->val, kept->val, edges);
	else
		contract_value(proposal.lower_value, kept->val, sibling->val, edges);
	if (connected && !share_index(proposal.lower_value, exchanged->val, edges))
		return false;
	if (lower_is_left)
		contract_value(proposal.upper_value, proposal.lower_value, exchanged->val, edges);
	else
		contract_value(proposal.upper_value, exchanged->val, proposal.lower_value, edges);
	assert(proposal.upper_value.flat_inds == upper->val.flat_inds);
	proposal.lower = lower;
	proposal.upper = upper;
	proposal.exchanged_child = exchanged;
	proposal.sibling = sibling;
	proposal.exchange_left = exchange_left;
	proposal.lower_is_left = lower_is_left;
	return true;
}

// Evaluate the affected ancestor path without changing any cached values.
// root must contain the proposal; all input aggregate caches must be current.
inline double rotation_cost(const ThreeSubtreeRotation& proposal, const TreeNode* root) {
	assert(proposal.lower);
	double cost = proposal.upper_value.contraction_cost;
	for (auto* node = proposal.upper; node != root; node = node->parent) {
		const auto* parent = node->parent;
		assert(parent);
		cost = parent->left_child == node ?
		           cost_domain::combine_cost(cost, parent->right_child->val.contraction_cost, parent->val.this_cost) :
		           cost_domain::combine_cost(parent->left_child->val.contraction_cost, cost, parent->val.this_cost);
	}
	return cost;
}

// Preserve root/frontier addresses and the internal-node pool. Ancestors above
// root are deliberately left to the enclosing optimizer. Consumes the proposal.
inline void apply_three_subtree_rotation(ThreeSubtreeRotation& proposal, TreeNode* root) {
	assert(proposal.lower);
	auto* lower = proposal.lower;
	auto* upper = proposal.upper;
	std::swap(lower->val, proposal.lower_value);
	std::swap(upper->val, proposal.upper_value);
	if (proposal.exchange_left)
		lower->set_left_child(proposal.sibling);
	else
		lower->set_right_child(proposal.sibling);
	if (proposal.lower_is_left)
		upper->set_right_child(proposal.exchanged_child);
	else
		upper->set_left_child(proposal.exchanged_child);
	for (auto* node = upper; node != root;) {
		node = node->parent;
		assert(node);
		fix_node_cost(node);
	}
	proposal.lower = nullptr;
}

} // namespace nestopt

#endif
