#ifndef NESTOPT_COMPARISON_OPTIMIZER_COTENGRA_SUBTREE_HPP
#define NESTOPT_COMPARISON_OPTIMIZER_COTENGRA_SUBTREE_HPP

// Adapted from Cotengra 0.8.3 (Apache-2.0). See NOTICE and LICENSE.cotengra.

#include "nestopt/reference_optimizer/control.hpp"
#include "nestopt/optimizers/exact.hpp"
#include "nestopt/window/root_choosers/weighted.hpp"

#include <set>

namespace nestopt {

enum class CotengraSubtreeSearch { random, bfs, dfs };
enum class CotengraRootSelection { random, maximum, minimum, descend };

struct CotengraSubtreeOptions {
	std::size_t size = 10;
	CotengraSubtreeSearch search = CotengraSubtreeSearch::bfs;
	CotengraRootSelection select = CotengraRootSelection::random;
	RootWeight weight = RootWeight::flops;
	double weight_power = 2.;

	void validate() const {
		if (size < 2 || size >= std::numeric_limits<int>::digits ||
		    (std::size_t{1} << size) > static_cast<std::size_t>(std::numeric_limits<int>::max()) / size ||
		    !std::isfinite(weight_power) || weight_power <= 0.)
			throw std::invalid_argument("invalid Cotengra subtree size or weight power");
	}
};

struct CotengraSubtreeStats {
	std::size_t selected = 0, cache_hits = 0, solved = 0;
};

struct CotengraSubtreeProgress {
	OptimizerEvent event;
	CotengraSubtreeStats stats;
	std::size_t window_size = 0;
	bool cache_hit = false;
};

// Cotengra 0.8.3 subtree_reconfigure, with the native deterministic exact kernel.
template <typename LatType = TensorNetwork>
struct CotengraSubtreeOptimizer : CountedOptimizer {
	CotengraSubtreeOptions options;
	StopCondition stop{100, {}}; // Actual solves, not cache hits.
	OptimizerIdentifier identifier;
	OptimizerCallbacks<CotengraSubtreeProgress, LatType> callbacks;
	CotengraSubtreeStats stats;

	void clear_cache() { already_optimized_.clear(); }
	std::size_t cache_size() const { return already_optimized_.size(); }

	bool run(Agent<LatType>& agent, double, std::default_random_engine& rand) {
		options.validate();
		agent.validate_connected(true);
		auto timer = stop.start();
		detail::CallbackClock clock;
		auto& window = *agent.view();
		for (auto* node : *window.internal_nodes)
			if (!agent.window_root_allowed(node))
				throw std::invalid_argument("Cotengra subtree comparison requires connected intermediate subtrees; use a connected component window");
		agent.fix_cost(true);
		bind_identities(window);
		stats = {};
		clock.report(callbacks, {OptimizerEvent::start, stats}, agent, identifier, true, true,
		             detail::CallbackCostRepair::ancestors);
		ExactOptimizer exact;
		exact.randomness = 0.;
		exact.connected = true;
		std::vector<TreeNode*> candidates;
		std::vector<double> weights;
		const bool descending = options.select == CotengraRootSelection::descend;
		const bool weighted = options.select == CotengraRootSelection::random;
		const auto rank_root = [&](TreeNode* node) {
			const double log_weight = options.weight == RootWeight::flops ? cost_domain::to_log(node->val.this_cost) :
			    cost_domain::weight_score_to_log(node->val.this_weight);
			return RankedRoot{node, identities_.at(node).order, log_weight, -1.};
		};
		std::vector<RankedRoot> ranking;
		if (!descending) {
			ranking.reserve(window.internal_nodes->size());
			for (auto* node : *window.internal_nodes)
				ranking.push_back(rank_root(node));
			std::sort(ranking.begin(), ranking.end(), ranked_before);
		}
		double normalization = 0.;
		bool modified = false;
		const auto reset_candidates = [&] {
			candidates.clear();
			weights.clear();
			if (descending) {
				if (window.root->val.leaf_num > 1 && agent.window_root_allowed(window.root))
					candidates.push_back(window.root);
				return;
			}
			const double maximum = ranking.empty() ? 0. : ranking.front().log_weight;
			for (auto& entry : ranking) {
				candidates.push_back(entry.node);
				if (weighted) {
					if (maximum != normalization || entry.weight < 0.)
						entry.weight = std::pow(10., (entry.log_weight - maximum) / options.weight_power);
					weights.push_back(entry.weight);
				}
			}
			normalization = maximum;
		};
		reset_candidates();
		while (window.leaves->size() > 2 && !candidates.empty() && !stop.reached(stats.solved, timer)) {
			std::size_t selected = 0;
			if (weighted)
				selected = std::discrete_distribution<std::size_t>(weights.begin(), weights.end())(rand);
			else if (options.select == CotengraRootSelection::minimum)
				selected = candidates.size() - 1;
			auto* root = candidates[selected];
			candidates.erase(candidates.begin() + selected);
			if (weighted)
				weights.erase(weights.begin() + selected);
			auto leaves = expand(root, rand);
			Key key;
			for (auto* leaf : leaves)
				key.push_back(identities_.at(leaf).id);
			std::sort(key.begin(), key.end());
			++stats.selected;
			const bool cached = already_optimized_.contains(key);
			if (cached) {
				++stats.cache_hits;
			} else {
				TreeWindow<LatType> sub(window.owner(), root, std::move(leaves));
				const auto root_id = identities_.at(root).id;
				// Only these nodes change rank; unchanged roots keep their score and insertion order.
				if (!descending)
					for (auto* node : *sub.internal_nodes) {
						const auto entry = rank_root(node);
						ranking.erase(std::lower_bound(ranking.begin(), ranking.end(), entry, ranked_before));
					}
				// The pinned implementation adds sub_root once before summing branches (which include it).
				const double cap = std::max(cost_domain::cost_from_log(std::log10(2.)),
				    cost_domain::combine_cost(sub.window_cost(), root->val.this_cost));
				if (!agent.optimize(sub, exact, cap, rand))
					throw std::runtime_error("Cotengra subtree exact solve failed under the current-tree cap");
				visit_window_internal_nodes(sub.root, *sub.leaves, [&](auto* node) {
					fix_node_cost(node);
					// SSA recreates every intermediate except the preserved subtree root.
					identities_[node] = {node == root ? root_id : next_id_++, next_order_++};
					if (!descending) {
						const auto entry = rank_root(node);
						ranking.insert(std::lower_bound(ranking.begin(), ranking.end(), entry, ranked_before), entry);
					}
				});
				agent.fix_ancestors(sub);
				already_optimized_.insert(std::move(key));
				++stats.solved;
				modified = true;
			}
			if (descending) {
				if (root->val.leaf_num > options.size) {
					const auto [left, right] = ordered_children(root);
					for (auto* child : {left, right})
						if (child->val.leaf_num >= 2 && agent.window_root_allowed(child))
							candidates.push_back(child);
				}
				if (candidates.empty() && modified) {
					reset_candidates();
					modified = false;
				}
			} else if (!cached) {
				// A hit excludes that root; an actual solve restores the whole candidate list.
				reset_candidates();
			}
			// Local writeback and fix_ancestors(sub) have already repaired every changed cost.
			clock.report(callbacks, {OptimizerEvent::update, stats, key_size(root), cached}, agent, identifier,
			             false, true, detail::CallbackCostRepair::ancestors);
		}
		agent.fix_cost(true);
		cached_path_ = agent.compact_tree().contractions;
		saved_identities_.clear();
		cached_frontier_.clear();
		const std::unordered_set<TreeNode*> frontier(window.leaves->begin(), window.leaves->end());
		tree::traverse(window.owner().tree, [&](auto* node) {
			if (frontier.contains(node))
				cached_frontier_.push_back(saved_identities_.size());
			const auto found = identities_.find(node);
			saved_identities_.push_back(found == identities_.end() ? Identity{} : found->second);
		});
		identities_.clear();
		clock.report(callbacks, {OptimizerEvent::finish, stats}, agent, identifier, true, true,
		             detail::CallbackCostRepair::ancestors);
		return stats.solved != 0;
	}

  private:
	using Key = std::vector<std::size_t>;
	struct Identity { std::size_t id, order; };
	struct RankedRoot {
		TreeNode* node;
		std::size_t order;
		double log_weight, weight;
	};
	static bool ranked_before(const RankedRoot& a, const RankedRoot& b) {
		return a.log_weight > b.log_weight || (a.log_weight == b.log_weight && a.order < b.order);
	}
	std::set<Key> already_optimized_;
	std::unordered_map<TreeNode*, Identity> identities_;
	// Postorder slots rebind copies after checking topology; cache keys remain SSA ids.
	std::vector<Identity> saved_identities_;
	std::size_t next_id_ = 0, next_order_ = 0;
	std::vector<double> cached_weights_;
	std::vector<std::vector<int>> cached_inputs_;
	std::vector<std::size_t> cached_frontier_;
	std::vector<std::pair<int, int>> cached_path_;

	std::size_t key_size(const TreeNode* root) const { return std::min(options.size, root->val.leaf_num); }

	void bind_identities(const TreeWindow<LatType>& window) {
		identities_.clear();
		identities_.reserve(window.leaves->size() + window.internal_nodes->size());
		std::unordered_map<TreeNode*, std::size_t> slots;
		slots.reserve(2 * window.owner().leaves.size() - 1);
		tree::traverse(window.owner().tree, [&](auto* node) { slots.emplace(node, slots.size()); });
		std::vector<std::vector<int>> inputs;
		std::vector<std::size_t> frontier;
		for (auto* leaf : window.owner().leaves)
			inputs.push_back(leaf->val.flat_inds);
		for (auto* leaf : *window.leaves)
			frontier.push_back(slots.at(leaf));
		std::sort(frontier.begin(), frontier.end());
		// Copies of a forest candidate share identities, but changed networks/slices/frontiers do not.
		if (cached_weights_ != window.flat_edges.edge_weight || cached_inputs_ != inputs || cached_frontier_ != frontier ||
		    cached_path_ != window.owner().compact_tree().contractions) {
			clear_cache();
			saved_identities_.clear();
			cached_weights_ = window.flat_edges.edge_weight;
			cached_inputs_ = std::move(inputs);
			cached_frontier_ = std::move(frontier);
		}
		if (saved_identities_.empty()) {
			const auto n = window.leaves->size();
			next_id_ = n + 1;
			next_order_ = 0;
			for (std::size_t i = 0; i < n; ++i)
				identities_[(*window.leaves)[i]] = {i, 0};
			visit_window_internal_nodes(window.root, *window.leaves, [&](auto* node) {
				identities_[node] = {node == window.root ? n : next_id_++, next_order_++};
			});
		} else {
			for (auto* leaf : *window.leaves)
				identities_[leaf] = saved_identities_.at(slots.at(leaf));
			for (auto* node : *window.internal_nodes)
				identities_[node] = saved_identities_.at(slots.at(node));
		}
	}

	std::pair<TreeNode*, TreeNode*> ordered_children(TreeNode* node) const {
		auto* left = node->left_child;
		auto* right = node->right_child;
		if (left->val.leaf_num < right->val.leaf_num ||
		    (left->val.leaf_num == right->val.leaf_num && identities_.at(left).id > identities_.at(right).id))
			std::swap(left, right);
		return {left, right};
	}

	std::vector<TreeNode*> expand(TreeNode* root, std::default_random_engine& rand) const {
		std::vector<TreeNode*> queue{root}, real_leaves;
		while (queue.size() + real_leaves.size() < options.size && !queue.empty()) {
			std::size_t i = 0;
			if (options.search == CotengraSubtreeSearch::random)
				i = std::uniform_int_distribution<std::size_t>(0, queue.size() - 1)(rand);
			else if (options.search == CotengraSubtreeSearch::dfs)
				i = queue.size() - 1;
			auto* node = queue[i];
			queue.erase(queue.begin() + i);
			if (node->val.leaf_num == 1) {
				real_leaves.push_back(node);
				continue;
			}
			const auto [left, right] = ordered_children(node);
			queue.push_back(right);
			queue.push_back(left);
		}
		queue.insert(queue.end(), real_leaves.begin(), real_leaves.end());
		return queue;
	}
};

} // namespace nestopt

#endif
