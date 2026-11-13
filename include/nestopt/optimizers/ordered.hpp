#ifndef NESTOPT_OPTIMIZERS_ORDERED_HPP
#define NESTOPT_OPTIMIZERS_ORDERED_HPP

#include "nestopt/agent.hpp"
#include "nestopt/window/merge_writer.hpp"
#include "nestopt/window/weight.hpp"

#include <limits>
#include <tuple>
#include <unordered_set>

namespace nestopt {

class OrderedOptimizer {
  public:
	bool connected = true;

	// Like Exact, this solver preserves the caller's count layer.
	template <typename Agent> void init(Agent&) const noexcept {}
	template <typename Agent> void finish(Agent&, typename Agent::Window*) const noexcept {}

	// One random tree-compatible order, then optimal parenthesization of that order.
	// The protocol's cost input is unused: interval DP needs no cap.
	// Reuses the node pool and maintains local values/counts, not cumulative caches
	// or ancestors. False leaves the tree unchanged. Time O(n^3), space O(n^2).
	template <typename LatType, typename RandomEngine>
	bool run(Agent<LatType>& agent, double, RandomEngine& rand) {
		agent.validate_connected(connected);
		auto& window = *agent.view();
		const auto count = window.leaves->size();
		if (count != 0 && count > std::numeric_limits<int>::max() / count)
			throw std::invalid_argument("ordered window exceeds the kernel's table size");
#ifndef NDEBUG
		agent.validate();
#endif
		window.connected = window.connected && connected;
		if (count == 1)
			return true;

		frontier_.clear();
		frontier_.insert(window.leaves->begin(), window.leaves->end());
		order_.clear();
		order_.reserve(count);
		collect_order(window.root, rand);

		const int size = static_cast<int>(count);
		reduce_weight(order_, weight_, window.flat_edges);
		const auto intervals = optimize_intervals(weight_, size, connected);
		if (intervals[size - 1].split < 0)
			return false;
		merges_.clear();
		merges_.reserve(count - 1);
		emit_path(intervals, size, 0, size - 1, merges_);
		writer_.apply(window, order_, merges_);
		agent.clear_available_nodes();
		return true;
	}

  private:
	struct Interval {
		double weight = cost_domain::weight_identity();
		double cost = cost_domain::additive_zero();
		int split = -1;
		int connections = 0;
	};

	static std::vector<Interval> optimize_intervals(const std::vector<double>& weight, int size,
	                                               bool connected) {
		std::vector<Interval> intervals(static_cast<std::size_t>(size) * size);
		for (int right = 0; right < size; ++right) {
			auto& singleton = intervals[right * size + right];
			singleton.weight = weight[right * size + right];
			singleton.split = right;
			double shared_weight = cost_domain::weight_identity();
			int connections = 0;
			for (int left = right - 1; left >= 0; --left) {
				const double bond = weight[left * size + right];
				cost_domain::accumulate_weight(shared_weight, bond);
				connections += cost_domain::has_connection(bond);
				const auto& previous = intervals[left * size + right - 1];
				auto& interval = intervals[left * size + right];
				interval.weight = cost_domain::contracted_weight(previous.weight, singleton.weight, shared_weight);
				interval.connections = previous.connections + connections;
			}
		}

		for (int length = 2; length <= size; ++length) {
			for (int left = 0; left + length <= size; ++left) {
				const int right = left + length - 1;
				auto& total = intervals[left * size + right];
				for (int split = left; split < right; ++split) {
					const auto& a = intervals[left * size + split];
					const auto& b = intervals[(split + 1) * size + right];
					if (a.split < 0 || b.split < 0)
						continue;
					if (connected && total.connections == a.connections + b.connections)
						continue;
					const double this_cost =
					    cost_domain::contraction_cost_from_weights(total.weight, a.weight, b.weight);
					// Frontier-leaf histories are constant and do not enter the search objective.
					double cost = this_cost;
					if (split > left && split + 1 < right)
						cost = cost_domain::combine_cost(a.cost, b.cost, this_cost);
					else if (split > left)
						cost = cost_domain::combine_cost(a.cost, this_cost);
					else if (split + 1 < right)
						cost = cost_domain::combine_cost(b.cost, this_cost);
					if (total.split < 0 || cost < total.cost) {
						total.cost = cost;
						total.split = split;
					}
				}
			}
		}
		return intervals;
	}

	static void emit_path(const std::vector<Interval>& intervals, int size, int left, int right,
	                      std::vector<std::tuple<int, int, double, double>>& path) {
		if (left == right)
			return;
		const auto& total = intervals[left * size + right];
		const int split = total.split;
		emit_path(intervals, size, left, split, path);
		emit_path(intervals, size, split + 1, right, path);
		const double cost = cost_domain::contraction_cost_from_weights(
		    total.weight, intervals[left * size + split].weight,
		    intervals[(split + 1) * size + right].weight);
		path.emplace_back(left, split + 1, total.weight, cost);
	}

	std::unordered_set<TreeNode*> frontier_;
	std::vector<TreeNode*> order_;
	std::vector<double> weight_;
	std::vector<std::tuple<int, int, double, double>> merges_;
	MergeWriter writer_;

	template <typename RandomEngine> void collect_order(TreeNode* node, RandomEngine& rand) {
		// Frontier leaves can have leaf_num > 1 in the caller's count layer.
		if (frontier_.contains(node)) {
			order_.push_back(node);
			return;
		}
		auto* left = node->left_child;
		auto* right = node->right_child;
		if (std::bernoulli_distribution(0.5)(rand))
			std::swap(left, right);
		collect_order(left, rand);
		collect_order(right, rand);
	}
};

} // namespace nestopt

#endif
