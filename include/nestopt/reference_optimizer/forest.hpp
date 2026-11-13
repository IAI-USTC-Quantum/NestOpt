#ifndef NESTOPT_REFERENCE_OPTIMIZER_FOREST_HPP
#define NESTOPT_REFERENCE_OPTIMIZER_FOREST_HPP

#include "nestopt/builders/path.hpp"
#include "nestopt/reference_optimizer/control.hpp"

#include <cmath>

namespace nestopt {

struct ForestOptions {
	std::size_t num_trees = 8;
	double keep_fraction = 0.5;

	void validate() const {
		if (num_trees == 0 || !std::isfinite(keep_fraction) || keep_fraction <= 0. || keep_fraction > 1.)
			throw std::invalid_argument("forest needs positive num_trees and 0 < keep_fraction <= 1");
	}

	std::size_t num_keep() const {
		if (keep_fraction == 1.)
			return num_trees;
		return std::max(std::size_t{1}, static_cast<std::size_t>(num_trees * keep_fraction));
	}
};

struct ForestProgress {
	std::size_t generation;
	std::size_t tree;
	std::size_t parent_rank;
	std::size_t batches;
	double initial_cost;
	double current_cost;
	double best_cost;
	bool batch_finished;
	OptimizerEvent event = OptimizerEvent::update;
};

struct ForestResult {
	std::size_t batches = 0;
	std::size_t generations = 0;
	double initial_cost = cost_domain::additive_zero();
	double best_cost = cost_domain::additive_zero();
	// Completed batch number, or zero when the input remains best.
	std::size_t best_batch = 0;
	bool stopped = false;
};

namespace detail {

// Duplicate trees initially have identical topology, including opaque subtrees.
template <typename LatType>
TreeWindow<LatType> duplicate_forest_window(const TreeWindow<LatType>& source, Tree<LatType>& target) {
	std::unordered_map<TreeNode*, TreeNode*> copies;
	std::vector<std::pair<TreeNode*, TreeNode*>> pending{{source.owner().tree, target.tree}};
	while (!pending.empty()) {
		const auto [old_node, new_node] = pending.back();
		pending.pop_back();
		copies.emplace(old_node, new_node);
		if (!old_node->is_leaf()) {
			pending.emplace_back(old_node->left_child, new_node->left_child);
			pending.emplace_back(old_node->right_child, new_node->right_child);
		}
	}
	std::vector<TreeNode*> leaves;
	for (auto* leaf : *source.leaves)
		leaves.push_back(copies.at(leaf));
	TreeWindow<LatType> result(target, copies.at(source.root), std::move(leaves));
	result.connected = source.connected;
	result.internal_nodes->clear();
	for (auto* node : *source.internal_nodes)
		result.internal_nodes->push_back(copies.at(node));
	return result;
}

// A frontier-relative path can be replayed on the caller's original node pool.
template <typename LatType>
std::vector<std::pair<int, int>> forest_path(const TreeWindow<LatType>& window) {
	std::unordered_map<TreeNode*, int> slots;
	for (std::size_t i = 0; i < window.leaves->size(); ++i)
		slots.emplace((*window.leaves)[i], static_cast<int>(i));
	std::vector<std::pair<int, int>> path;
	visit_window_internal_nodes(window.root, *window.leaves, [&](auto* node) {
		const int left = slots.at(node->left_child), right = slots.at(node->right_child);
		path.emplace_back(left, right);
		slots.emplace(node, left);
	});
	return path;
}

struct ForestWriteback : CountedOptimizer {
	BiPathBuilder<int> builder;
	explicit ForestWriteback(const std::vector<std::pair<int, int>>& path) : builder(path) {}
	template <typename Agent>
	bool run(Agent& agent, double, std::default_random_engine& rand) {
		agent.rebuild_window(builder, rand);
		agent.fix_cost(true);
		return true;
	}
};

// Every candidate owns its mutable tree, agent, optimizer state and random stream.
// Pointers to candidates stay stable while a generation is being evaluated.
template <typename LatType, typename Optimizer> struct ForestCandidate {
	std::unique_ptr<Tree<LatType>> tree;
	Agent<LatType> agent;
	TreeWindow<LatType> window;
	Optimizer optimizer;
	std::default_random_engine random;
	OptimizerIdentifier identifier;

	ForestCandidate(const TreeWindow<LatType>& source, const Optimizer& source_optimizer,
	                std::default_random_engine::result_type seed, TreeNode* component = nullptr)
	    : tree(source.owner().duplicate()), window(duplicate_forest_window(source, *tree)),
	      optimizer(source_optimizer), random(seed) {
		if (component) {
			auto* copied_component = window.root;
			for (auto* node = source.root; node != component; node = node->parent) {
				if (!node || !copied_component)
					throw std::invalid_argument("forest window lies outside the bound component");
				copied_component = copied_component->parent;
			}
			agent.work_on(*tree, copied_component);
		} else {
			agent.work_on(*tree);
		}
	}
};

} // namespace detail

template <typename Optimizer, typename LatType = TensorNetwork>
struct ForestOptimizer : CountedOptimizer {
	Optimizer optimizer;
	ForestOptions options;
	// Steps count completed child calls, including a partial final generation.
	StopCondition stop{{}, 60.};
	OptimizerIdentifier identifier;
	OptimizerCallbacks<ForestProgress, LatType> callbacks;
	std::function<void(Optimizer&, std::default_random_engine&, const OptimizerIdentifier&)> configure;
	ForestResult result;

	explicit ForestOptimizer(Optimizer child = {}) : optimizer(std::move(child)) {}

	bool run(Agent<LatType>& agent, double, std::default_random_engine& rand) {
		options.validate();
		if (!stop.max_steps && !stop.time_limit_s)
			throw std::invalid_argument("forest requires a step or time limit");
		auto timer = stop.start();
		detail::CallbackClock clock;
		auto& window = *agent.view();
		agent.fix_cost(true);
		result = {};
		result.initial_cost = result.best_cost = window.root->val.contraction_cost;
		ForestProgress progress{0, 0, 0, 0, result.initial_cost, result.initial_cost,
		                        result.best_cost, false, OptimizerEvent::start};
		clock.report(callbacks, progress, agent, identifier, true);
		std::vector<std::pair<int, int>> best_path;
		using Candidate = detail::ForestCandidate<LatType, Optimizer>;
		std::vector<std::unique_ptr<Candidate>> forest;
		for (std::size_t generation = 0; window.leaves->size() > 2 && !result.stopped; ++generation) {
			if (stop.reached(result.batches, timer)) {
				result.stopped = true;
				break;
			}
			const auto keep = forest.empty() ? 1 : std::min(options.num_keep(), forest.size());
			std::vector<std::unique_ptr<Candidate>> next;
			next.reserve(options.num_trees);
			for (std::size_t index = 0; index < options.num_trees; ++index) {
				if (stop.reached(result.batches, timer)) {
					result.stopped = true;
					break;
				}
				const auto parent = index % keep;
				const auto& source = forest.empty() ? window : forest[parent]->window;
				const auto& source_optimizer = forest.empty() ? optimizer : forest[parent]->optimizer;
				auto* component = forest.empty() ? agent.component_root() : forest[parent]->agent.component_root();
				auto candidate = std::make_unique<Candidate>(source, source_optimizer, rand(),
				    agent.component_scoped() ? component : nullptr);
				auto& current = *candidate;
				current.identifier = identifier;
				current.identifier.push_back({generation, index});
				if constexpr (requires { current.optimizer.identifier = current.identifier; })
					current.optimizer.identifier = current.identifier;
				current.agent.set_require_connected_output(agent.require_connected_output());
				if (configure)
					configure(current.optimizer, current.random, current.identifier);
				progress = {generation, index, parent, result.batches, result.initial_cost,
				            current.window.root->val.contraction_cost, result.best_cost, false};
				clock.report(callbacks, progress, current.agent, current.identifier, false, false);
				if (stop.reached(result.batches, timer)) {
					result.stopped = true;
					break;
				}
				const auto saved = current.agent.back_up(current.window);
				try {
					current.agent.optimize(current.window, current.optimizer, current.window.window_cost(), current.random);
				} catch (...) {
					// A failing builder may leave incomplete links; repair before destruction.
					current.agent.restore(current.window, saved);
					current.agent.fix_ancestors(current.window);
					throw;
				}
				visit_window_internal_nodes(current.window.root, *current.window.leaves, [](auto* node) { fix_node_cost(node); });
				current.agent.fix_ancestors(current.window);
				++result.batches;
				const double cost = current.window.root->val.contraction_cost;
				if (cost < result.best_cost) {
					best_path = detail::forest_path(current.window);
					result.best_cost = cost;
					result.best_batch = result.batches;
				}
				progress = {generation, index, parent, result.batches, result.initial_cost, cost, result.best_cost, true};
				clock.report(callbacks, progress, current.agent, current.identifier, false, cost <= result.best_cost);
				next.push_back(std::move(candidate));
			}
			if (next.size() == options.num_trees)
				++result.generations;
			// Child calls are atomic; retain finished candidates without completing a partial generation.
			if (result.stopped || stop.reached(result.batches, timer)) {
				result.stopped = true;
				break;
			}
			std::stable_sort(next.begin(), next.end(), [](const auto& a, const auto& b) {
				return a->window.root->val.contraction_cost < b->window.root->val.contraction_cost;
			});
			next.resize(std::min(options.num_keep(), next.size()));
			forest = std::move(next);
		}
		if (result.best_batch) {
			const auto saved = agent.back_up(window);
			try {
				detail::ForestWriteback writeback(best_path);
				agent.optimize(window, writeback, window.window_cost(), rand);
			} catch (...) {
				agent.restore(window, saved);
				agent.fix_ancestors(window);
				throw;
			}
			result.best_cost = window.root->val.contraction_cost;
		}
		agent.finish_connected_output();
		result.best_cost = window.root->val.contraction_cost;
		progress.event = OptimizerEvent::finish;
		progress.batches = result.batches;
		progress.current_cost = progress.best_cost = result.best_cost;
		clock.report(callbacks, progress, agent, identifier, true);
		return result.best_batch != 0;
	}
};

} // namespace nestopt

#endif
