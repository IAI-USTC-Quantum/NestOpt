#ifndef NESTOPT_WINDOW_ROOT_CHOOSERS_BALANCE_HPP
#define NESTOPT_WINDOW_ROOT_CHOOSERS_BALANCE_HPP

#include "nestopt/tree/node.hpp"

#include <cassert>
#include <cstddef>
#include <random>
#include <unordered_map>
#include <vector>

namespace nestopt {

struct BalanceRootChooser {
	// Local mode counts visible nodes within target_size / 2 levels of each child.
	// Full mode counts all current-window leaves below each child.
	bool local_counts = true;
	double weight_floor = 0.;

	// Agent supplies nonempty candidates and valid counts in the current window.
	// weight_floor must be nonnegative. Recompute weights after any topology change.
	template <typename Window, typename RandomEngine>
	TreeNode* run(const Window& window, RandomEngine& rand) {
		const auto& roots = window.available_nodes();
		assert(!roots.empty() && weight_floor >= 0.);
		weights_.resize(roots.size());
		if (local_counts) {
			const auto depth = window.sub_window_size() / 2;
			assert(depth > 0);
			positions_.clear();
			positions_.reserve(roots.size());
			for (std::size_t i = 0; i < roots.size(); ++i)
				positions_.emplace(roots[i], i);
			local_counts_.clear();
			local_counts_.reserve((window.leaves->size() + window.internal_nodes->size()) * depth);
			collect_local_counts(window.root, depth);
		} else {
			for (std::size_t i = 0; i < roots.size(); ++i) {
				const auto* node = roots[i];
				weights_[i] = balance(node->left_child->val.leaf_num, node->right_child->val.leaf_num);
			}
		}
		if (weight_floor > 0.)
			for (auto& weight : weights_)
				weight += weight_floor;
		return roots[std::discrete_distribution<std::size_t>(weights_.begin(), weights_.end())(rand)];
	}

  private:
	std::vector<double> weights_;
	std::vector<std::size_t> local_counts_;
	std::unordered_map<TreeNode*, std::size_t> positions_;

	static double balance(double left, double right) {
		const double total = left + right;
		return 4. * left * right / (total * total);
	}

	std::size_t collect_local_counts(TreeNode* node, std::size_t depth) {
		if (node->val.leaf_num == 1) {
			const auto offset = local_counts_.size();
			local_counts_.resize(offset + depth, 1);
			return offset;
		}
		const auto left = collect_local_counts(node->left_child, depth);
		const auto right = collect_local_counts(node->right_child, depth);
		const auto offset = local_counts_.size();
		local_counts_.resize(offset + depth);
		local_counts_[offset] = 1;
		for (std::size_t d = 1; d < depth; ++d)
			local_counts_[offset + d] = 1 + local_counts_[left + d - 1] + local_counts_[right + d - 1];
		if (const auto pos = positions_.find(node); pos != positions_.end())
			weights_[pos->second] = balance(local_counts_[left + depth - 1], local_counts_[right + depth - 1]);
		return offset;
	}
};

} // namespace nestopt

#endif
