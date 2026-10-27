#ifndef NESTOPT_WINDOW_MERGE_WRITER_HPP
#define NESTOPT_WINDOW_MERGE_WRITER_HPP

#include "nestopt/tree/contract.hpp"
#include "nestopt/window/window.hpp"

#include <algorithm>
#include <vector>

namespace nestopt {

// Apply postorder merge records using the existing node pool and caller's count layer.
// Each result occupies min(left, right) in the supplied leaf order.
class MergeWriter {
  public:
	template <typename LatType, typename Records>
	void apply(TreeWindow<LatType>& window, const std::vector<TreeNode*>& leaves,
	           const Records& merges) {
		const auto& internal_nodes = *window.internal_nodes;
		slots_.clear();
		slots_.reserve(leaves.size());
		for (auto* leaf : leaves)
			slots_.push_back({leaf, true});
		for (auto* node : internal_nodes)
			node->val.exact_free = true;
		window.root->val.exact_free = false;
		std::size_t next = 0;

		// Active merge results are not free; frontier nodes are outside the node pool.
		// Merge records contain true local costs, not randomized search scores.
		for (std::size_t i = 0; i < merges.size(); ++i) {
			const auto& [left, right, weight, cost] = merges[i];
			const auto a = slots_[left];
			const auto b = slots_[right];
			auto* same_parent = a.same && b.same && a.node->parent == b.node->parent
			                        ? a.node->parent : nullptr;
			const bool same = same_parent &&
			                  (same_parent == window.root || same_parent->val.exact_free);
			if (same) {
				same_parent->val.exact_free = false;
				slots_[std::min(left, right)] = {same_parent, true};
				continue;
			}
			TreeNode* node;
			if (i + 1 == merges.size()) {
				node = window.root;
			} else {
				while (!internal_nodes[next]->val.exact_free)
					++next;
				node = internal_nodes[next++];
			}
			node->val.exact_free = false;
			auto& value = node->val;
			value.this_weight = weight;
			value.this_cost = cost;
			value.children_num = a.node->val.children_num + b.node->val.children_num;
			value.leaf_num = a.node->val.leaf_num + b.node->val.leaf_num;
			// The window root keeps its unchanged indices buffer.
			if (node != window.root)
				fake_contract(a.node->val.flat_inds, b.node->val.flat_inds, value.flat_inds);
			node->set_children(a.node, b.node);
			slots_[std::min(left, right)] = {node, false};
		}
	}

  private:
	struct Slot {
		TreeNode* node;
		bool same;
	};
	std::vector<Slot> slots_;
};

} // namespace nestopt

#endif
