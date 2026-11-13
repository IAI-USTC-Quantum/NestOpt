#ifndef NESTOPT_COMPARISON_OPTIMIZER_COTENGRA_FOREST_HPP
#define NESTOPT_COMPARISON_OPTIMIZER_COTENGRA_FOREST_HPP

// Adapted from Cotengra 0.8.3 (Apache-2.0). See NOTICE and LICENSE.cotengra.

#include "nestopt/comparison_optimizer/cotengra_subtree.hpp"
#include "nestopt/reference_optimizer/forest.hpp"

namespace nestopt {

// Serial Cotengra 0.8.3 forest policy. Original ForestOptimizer/Forest-LO are unchanged.
template <typename LatType = TensorNetwork>
struct CotengraForestOptimizer : CountedOptimizer {
	ForestOptions options;
	std::size_t num_restarts = 10; // Population generations, not independent whole-search restarts.
	CotengraSubtreeOptimizer<LatType> subtree;
	std::vector<CotengraSubtreeSearch> searches{CotengraSubtreeSearch::random, CotengraSubtreeSearch::bfs};
	std::vector<CotengraRootSelection> selections{CotengraRootSelection::random};
	std::vector<RootWeight> weights{RootWeight::flops, RootWeight::size};
	std::vector<double> weight_powers{2.};
	double secondary_weight = 0.001; // Cotengra FlopsObjective; use zero for pure-FLOP comparisons.
	StopCondition stop{}; // Optional cap on completed candidate calls and total time.
	OptimizerIdentifier identifier;
	OptimizerCallbacks<ForestProgress, LatType> callbacks;
	ForestResult result;

	bool run(Agent<LatType>& agent, double, std::default_random_engine& rand) {
		options.validate();
		subtree.options.validate();
		if (num_restarts == 0 || searches.empty() || selections.empty() || weights.empty() || weight_powers.empty() ||
		    !std::isfinite(secondary_weight) || secondary_weight < 0.)
			throw std::invalid_argument("invalid Cotengra forest generations or parameter choices");
		for (double power : weight_powers)
			if (!std::isfinite(power) || power <= 0.)
				throw std::invalid_argument("Cotengra forest weight powers must be positive");
		auto timer = stop.start();
		detail::CallbackClock clock;
		auto& window = *agent.view();
		agent.fix_cost(true);
		result = {};
		result.initial_cost = result.best_cost = window.root->val.contraction_cost;
		ForestProgress progress{0, 0, 0, 0, result.initial_cost, result.initial_cost, result.best_cost, false, OptimizerEvent::start};
		clock.report(callbacks, progress, agent, identifier, true);
		using Candidate = detail::ForestCandidate<LatType, CotengraSubtreeOptimizer<LatType>>;
		struct Ranked {
			std::unique_ptr<Candidate> candidate;
			double score;
			std::size_t batch;
		};
		std::vector<Ranked> forest;
		std::default_random_engine configuration_rng(rand());
		const auto pick = [&](const auto& choices) {
			return choices[std::uniform_int_distribution<std::size_t>(0, choices.size() - 1)(configuration_rng)];
		};
		for (std::size_t generation = 0; generation < num_restarts && window.leaves->size() > 2; ++generation) {
			if (stop.reached(result.batches, timer)) {
				result.stopped = true;
				break;
			}
			std::vector<CotengraSubtreeOptions> configurations(options.num_trees, subtree.options);
			for (auto& config : configurations) {
				config.search = pick(searches);
				config.select = pick(selections);
				config.weight_power = pick(weight_powers);
				config.weight = pick(weights);
			}
			const auto keep = forest.empty() ? 1 : std::min(options.num_keep(), forest.size());
			std::vector<Ranked> next;
			next.reserve(options.num_trees);
			for (std::size_t i = 0; i < options.num_trees; ++i) {
				if (stop.reached(result.batches, timer)) {
					result.stopped = true;
					break;
				}
				const std::size_t parent = i % keep;
				const auto& source = forest.empty() ? window : forest[parent].candidate->window;
				const auto& optimizer = forest.empty() ? subtree : forest[parent].candidate->optimizer;
				auto* component = forest.empty() ? agent.component_root() : forest[parent].candidate->agent.component_root();
				const auto seed = rand();
				std::unique_ptr<Candidate> candidate;
				if (!forest.empty() && i + keep >= options.num_trees) {
					// Earlier offspring own copies; the last offspring can take the parent itself.
					candidate = std::move(forest[parent].candidate);
					candidate->random.seed(seed);
				} else {
					candidate = std::make_unique<Candidate>(source, optimizer, seed, agent.component_scoped() ? component : nullptr);
				}
				auto& current = *candidate;
				if (current.agent.require_connected_output() != agent.require_connected_output())
					current.agent.set_require_connected_output(agent.require_connected_output());
				current.identifier = identifier;
				current.identifier.push_back({generation, i});
				current.optimizer.identifier = current.identifier;
				current.optimizer.options = configurations[i];
				progress = {generation, i, parent, result.batches, result.initial_cost,
				            current.window.root->val.contraction_cost, result.best_cost, false, OptimizerEvent::update};
				clock.report(callbacks, progress, current.agent, current.identifier, false, false);
				const auto saved = current.agent.back_up(current.window);
				try {
					current.agent.optimize(current.window, current.optimizer, current.window.window_cost(), current.random);
				} catch (...) {
					current.agent.restore(current.window, saved);
					current.agent.fix_ancestors(current.window);
					throw;
				}
				++result.batches;
				const double score = rank(current.window);
				next.push_back({std::move(candidate), score, result.batches});
				const auto best = std::min_element(next.begin(), next.end(), [](const auto& a, const auto& b) { return a.score < b.score; });
				result.best_cost = best->candidate->window.root->val.contraction_cost;
				result.best_batch = best->batch;
				progress.batches = result.batches;
				progress.current_cost = current.window.root->val.contraction_cost;
				progress.best_cost = result.best_cost;
				progress.batch_finished = true;
				clock.report(callbacks, progress, current.agent, current.identifier, false, best->batch == result.batches);
			}
			if (next.empty())
				break;
			if (next.size() == options.num_trees)
				++result.generations;
			std::stable_sort(next.begin(), next.end(), [](const auto& a, const auto& b) { return a.score < b.score; });
			// Rank each new generation, not the union with historical candidates.
			next.resize(std::min(options.num_keep(), next.size()));
			forest = std::move(next);
			if (result.stopped)
				break;
		}
		if (!forest.empty()) {
			auto& best = *forest.front().candidate;
			const auto path = detail::forest_path(best.window);
			const auto saved = agent.back_up(window);
			try {
				detail::ForestWriteback writeback(path);
				agent.optimize(window, writeback, window.window_cost(), rand);
			} catch (...) {
				agent.restore(window, saved);
				agent.fix_ancestors(window);
				throw;
			}
			subtree = best.optimizer;
			subtree.identifier = identifier;
			result.best_cost = window.root->val.contraction_cost;
			result.best_batch = forest.front().batch;
		}
		progress.event = OptimizerEvent::finish;
		progress.current_cost = progress.best_cost = result.best_cost;
		clock.report(callbacks, progress, agent, identifier, true);
		return result.batches != 0;
	}

  private:
	double rank(const TreeWindow<LatType>& window) const {
		const double flops = window.window_cost();
		if (secondary_weight == 0.)
			return cost_domain::to_log(flops);
		double writes = cost_domain::additive_zero(), size = 0.;
		for (auto* node : *window.internal_nodes) {
			const double log_size = cost_domain::weight_score_to_log(node->val.this_weight);
			writes = cost_domain::combine_cost(writes, cost_domain::cost_from_log(log_size));
			size = std::max(size, log_size);
		}
		return cost_domain::to_log(flops) + secondary_weight * (cost_domain::to_log(writes) + size);
	}
};

} // namespace nestopt

#endif
