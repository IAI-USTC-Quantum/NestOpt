#ifndef NESTOPT_WINDOW_HPP
#define NESTOPT_WINDOW_HPP

#include "nestopt/tree/tree.hpp"

#include <algorithm>
#include <memory>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace nestopt {

// Read-only traversal shared by window construction and Agent operations.
// Valid topology/frontier required; structural checks belong to Agent::validate().
template <typename Action>
void visit_window_internal_nodes(TreeNode* root, const std::vector<TreeNode*>& frontier, Action&& action) {
	const std::unordered_set<TreeNode*> leaf_set(frontier.begin(), frontier.end());
	std::vector<std::pair<TreeNode*, bool>> pending{{root, false}};
	while (!pending.empty()) {
		const auto [node, expanded] = pending.back();
		pending.pop_back();
		if (expanded) {
			action(node);
			continue;
		}
		if (leaf_set.contains(node))
			continue;
		pending.emplace_back(node, true);
		pending.emplace_back(node->right_child, false);
		pending.emplace_back(node->left_child, false);
	}
}

struct WindowExpansion {
	std::shared_ptr<std::vector<TreeNode*>> leaves;
	// Every split node, including root; no traversal order is required.
	std::shared_ptr<std::vector<TreeNode*>> internal_nodes;
	// Sum of split-node this_cost values, excluding frontier subtree costs.
	double contraction_cost = cost_domain::additive_zero();
};

// Non-owning view. Leaves are opaque subtrees; their descendants are not part
// of internal_nodes. Agent implements operations; optimizers manage the count layer.
template <typename LatType = TensorNetwork> struct TreeWindow {
	friend class Agent<LatType>;
	class Backup {
		friend class Agent<LatType>;

		Tree<LatType>* owner_;
		TreeNode* root_;
		bool connected_;
		std::vector<std::pair<TreeNode*, TreeNode>> nodes_;
		Backup() = default;

	  public:
		Backup(const Backup&) = default;
		Backup(Backup&&) = default;
		Backup& operator=(const Backup&) = default;
		Backup& operator=(Backup&&) = default;
	};

	TreeNode* root;
	std::shared_ptr<std::vector<TreeNode*>> leaves;
	// Reusable node pool; nested edits may change its traversal order.
	std::shared_ptr<std::vector<TreeNode*>> internal_nodes;
	FlatEdges& flat_edges;
	// Every contraction above this window's opaque frontier is connected.
	bool connected = true;
	// Active caller only; restored when Agent::optimize returns.
	TreeWindow* parent = nullptr;

  private:
	// Set only by Agent::choose_sub_window so Agent::optimize can skip redundant
	// boundary walks in release builds for freshly chosen sub-windows.
	const TreeWindow* trusted_parent_ = nullptr;

  public:

	TreeWindow(Tree<LatType>& tree, TreeNode* root, std::vector<TreeNode*> leaves)
	    : root(root), leaves(std::make_shared<std::vector<TreeNode*>>(std::move(leaves))),
	      internal_nodes(std::make_shared<std::vector<TreeNode*>>()),
	      flat_edges(tree.flat_edges), owner_(tree) {
		visit_window_internal_nodes(root, *this->leaves, [&](auto* node) {
			internal_nodes->push_back(node);
			connected = connected && share_index(node->left_child->val, node->right_child->val, flat_edges);
		});
	}

	// The whole tree down to the original tensor nodes.
	explicit TreeWindow(Tree<LatType>& tree)
	    : TreeWindow(tree, tree.tree, tree.leaves) {}

	// Copies copy the view's lists, never the nodes or edge table.
	TreeWindow(const TreeWindow& other)
	    : root(other.root), leaves(std::make_shared<std::vector<TreeNode*>>(*other.leaves)),
	      internal_nodes(std::make_shared<std::vector<TreeNode*>>(*other.internal_nodes)),
	      flat_edges(other.flat_edges), connected(other.connected), owner_(other.owner_),
	      last_sub_window_size_(other.last_sub_window_size_), available_nodes_(other.available_nodes_),
	      available_index_(other.available_index_), minimum_sub_window_size_(other.minimum_sub_window_size_) {}
	TreeWindow(TreeWindow&& other) noexcept
	    : root(other.root), leaves(std::move(other.leaves)), internal_nodes(std::move(other.internal_nodes)),
	      flat_edges(other.flat_edges), connected(other.connected), owner_(other.owner_),
	      last_sub_window_size_(std::exchange(other.last_sub_window_size_, 0)),
	      available_nodes_(std::move(other.available_nodes_)), available_index_(std::move(other.available_index_)),
	      minimum_sub_window_size_(other.minimum_sub_window_size_) {}
	TreeWindow& operator=(const TreeWindow&) = delete;
	TreeWindow& operator=(TreeWindow&&) = delete;

	Tree<LatType>& owner() const noexcept {
		return owner_;
	}

	// Sum only this window's contractions, without reading or repairing subtree caches.
	double window_cost() const {
		double cost = cost_domain::additive_zero();
		for (const auto* node : *internal_nodes)
			cost = cost_domain::combine_cost(cost, node->val.this_cost);
		return cost;
	}

	// Membership in this view, independent of the active layer's scratch counts.
	bool is_leaf(TreeNode* node) const {
		return std::find(leaves->begin(), leaves->end(), node) != leaves->end();
	}

	// Read-only access for choosers. Agent prepares the list for the requested size.
	const std::vector<TreeNode*>& available_nodes() const {
		return available_nodes_;
	}

	// Requested target size for the prepared candidate list; zero if not prepared.
	std::size_t sub_window_size() const noexcept {
		return last_sub_window_size_;
	}

  private:
	// The expander supplies a complete window; do not traverse it again here.
	TreeWindow(Tree<LatType>& tree, WindowExpansion expansion, TreeNode* root, bool connected)
	    : root(root), leaves(std::move(expansion.leaves)),
	      internal_nodes(std::move(expansion.internal_nodes)),
	      flat_edges(tree.flat_edges), connected(connected), owner_(tree) {}

	Tree<LatType>& owner_;
	std::size_t last_sub_window_size_ = 0;
	std::vector<TreeNode*> available_nodes_;
	std::unordered_map<TreeNode*, std::size_t> available_index_;
	std::size_t minimum_sub_window_size_ = 0;
};

} // namespace nestopt

#endif
