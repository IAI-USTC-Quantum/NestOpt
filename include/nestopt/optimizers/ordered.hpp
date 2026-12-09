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
		merges_.clear();
		merges_.reserve(count - 1);
		if (!window.flat_edges.has_hyperedges) {
			reduce_weight(order_, weight_, window.flat_edges);
			const auto intervals = optimize_intervals(weight_, size, connected);
			if (intervals[size - 1].split < 0)
				return false;
			emit_path(intervals, size, 0, size - 1, merges_);
		} else {
			const auto intervals = optimize_intervals_hyper(order_, window.flat_edges, connected);
			if (intervals[size - 1].split < 0)
				return false;
			emit_path_hyper(intervals, size, 0, size - 1, merges_);
		}
		writer_.apply(window, order_, merges_);
		agent.clear_available_nodes();
		return true;
	}

  private:
	struct Interval {
		double weight = cost_domain::weight_identity();
		double cost = cost_domain::additive_zero();
		double local_cost = cost_domain::additive_zero();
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

	static std::vector<Interval> optimize_intervals_hyper(const std::vector<TreeNode*>& order,
	                                                      FlatEdges& flat_edges, bool connected) {
		const int size = static_cast<int>(order.size());
		struct TouchedEdge {
			int edge_id;
			int count;
			std::vector<int> positions;
		};
		auto* edge_tag = flat_edges.edge_tag.data();
		for (int i = 0; i < size; ++i)
			for (int e : order[i]->val.flat_inds)
				edge_tag[e] = -1;
		std::vector<TouchedEdge> touched;
		for (int i = 0; i < size; ++i) {
			const auto& inds = order[i]->val.flat_inds;
			const auto& counts = order[i]->val.flat_counts;
			for (std::size_t j = 0; j < inds.size(); ++j) {
				const int e = inds[j];
				int slot = edge_tag[e];
				if (slot < 0) {
					slot = static_cast<int>(touched.size());
					edge_tag[e] = slot;
					touched.push_back({e, counts[j], {i}});
				} else {
					touched[slot].count += counts[j];
					touched[slot].positions.push_back(i);
				}
			}
		}

		// closed_log[l][r]: sum of log10(d_e) for edges completely closed inside [l, r].
		// miss_log[l][r]: sum of log10(d_e) for edges disjoint from [l, r].
		// conn_pairs[l][r]: count of consecutive occurrence pairs (i_t, i_{t+1}) of connected edges inside [l, r].
		std::vector<double> closed_log(static_cast<std::size_t>(size) * size, 0.);
		std::vector<double> miss_log(static_cast<std::size_t>(size) * size, 0.);
		std::vector<int> conn_pairs(static_cast<std::size_t>(size) * size, 0);
		double total_log = 0.;
		for (const auto& entry : touched) {
			edge_tag[entry.edge_id] = 0;
			const double w = flat_edges.edge_weight[entry.edge_id];
			const double log_d = cost_domain::weight_score_to_log(w);
			const bool external = entry.count < flat_edges.edge_degree[entry.edge_id];
			const bool is_conn = cost_domain::has_connection(w);
			total_log += log_d;
			const auto& pos = entry.positions;
			if (!external)
				closed_log[pos.front() * size + pos.back()] += log_d;
			// Gaps where [l, r] completely misses this edge.
			if (pos.front() > 0)
				miss_log[0 * size + (pos.front() - 1)] += log_d;
			for (std::size_t t = 0; t + 1 < pos.size(); ++t) {
				if (pos[t] + 1 <= pos[t + 1] - 1)
					miss_log[(pos[t] + 1) * size + (pos[t + 1] - 1)] += log_d;
				if (is_conn)
					conn_pairs[pos[t] * size + pos[t + 1]] += 1;
			}
			if (pos.back() + 1 < size)
				miss_log[(pos.back() + 1) * size + (size - 1)] += log_d;
		}
		// 2D accumulation: closed_log and conn_pairs sum over sub-intervals [a, b] <= [l, r] (l <= a <= b <= r).
		for (int l = size - 1; l >= 0; --l) {
			for (int r = l; r < size; ++r) {
				double c = closed_log[l * size + r];
				int p = conn_pairs[l * size + r];
				if (l + 1 <= r) {
					c += closed_log[(l + 1) * size + r];
					p += conn_pairs[(l + 1) * size + r];
				}
				if (r - 1 >= l) {
					c += closed_log[l * size + (r - 1)];
					p += conn_pairs[l * size + (r - 1)];
				}
				if (l + 1 <= r - 1) {
					c -= closed_log[(l + 1) * size + (r - 1)];
					p -= conn_pairs[(l + 1) * size + (r - 1)];
				}
				closed_log[l * size + r] = c;
				conn_pairs[l * size + r] = p;
			}
		}
		// miss_log sums over super-intervals [a, b] >= [l, r] (a <= l <= r <= b).
		for (int l = 0; l < size; ++l) {
			for (int r = size - 1; r >= l; --r) {
				double m = miss_log[l * size + r];
				if (l > 0) m += miss_log[(l - 1) * size + r];
				if (r + 1 < size) m += miss_log[l * size + (r + 1)];
				if (l > 0 && r + 1 < size) m -= miss_log[(l - 1) * size + (r + 1)];
				miss_log[l * size + r] = m;
			}
		}

		std::vector<Interval> intervals(static_cast<std::size_t>(size) * size);
		for (int l = 0; l < size; ++l) {
			for (int r = l; r < size; ++r) {
				auto& iv = intervals[l * size + r];
				const double touch = std::max(0., total_log - miss_log[l * size + r]);
				const double open = std::max(0., touch - closed_log[l * size + r]);
				iv.weight = cost_domain::weight_from_log(open);
				iv.connections = conn_pairs[l * size + r];
				if (l == r)
					iv.split = l;
			}
		}
		for (int length = 2; length <= size; ++length) {
			for (int left = 0; left + length <= size; ++left) {
				const int right = left + length - 1;
				auto& total = intervals[left * size + right];
				const double touch = std::max(0., total_log - miss_log[left * size + right]);
				for (int split = left; split < right; ++split) {
					const auto& a = intervals[left * size + split];
					const auto& b = intervals[(split + 1) * size + right];
					if (a.split < 0 || b.split < 0)
						continue;
					if (connected && total.connections == a.connections + b.connections)
						continue;
					const double flop_log = std::max(0., touch - closed_log[left * size + split]
					                                           - closed_log[(split + 1) * size + right]);
					const double this_cost = cost_domain::cost_from_log(flop_log);
					double cost = this_cost;
					if (split > left && split + 1 < right)
						cost = cost_domain::combine_cost(a.cost, b.cost, this_cost);
					else if (split > left)
						cost = cost_domain::combine_cost(a.cost, this_cost);
					else if (split + 1 < right)
						cost = cost_domain::combine_cost(b.cost, this_cost);
					if (total.split < 0 || cost < total.cost) {
						total.cost = cost;
						total.local_cost = this_cost;
						total.split = split;
					}
				}
			}
		}
		return intervals;
	}

	static void emit_path_hyper(const std::vector<Interval>& intervals, int size, int left, int right,
	                            std::vector<std::tuple<int, int, double, double>>& path) {
		if (left == right)
			return;
		const auto& total = intervals[left * size + right];
		const int split = total.split;
		emit_path_hyper(intervals, size, left, split, path);
		emit_path_hyper(intervals, size, split + 1, right, path);
		path.emplace_back(left, split + 1, total.weight, total.local_cost);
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
