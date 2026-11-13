#ifndef NESTOPT_COMPARISON_OPTIMIZER_COTENGRA_ANNEALING_HPP
#define NESTOPT_COMPARISON_OPTIMIZER_COTENGRA_ANNEALING_HPP

// Adapted from Cotengra 0.8.3 (Apache-2.0). See NOTICE and LICENSE.cotengra.

#include "nestopt/kernels/rotation3.hpp"
#include "nestopt/reference_optimizer/control.hpp"
#include "nestopt/reference_optimizer/control.hpp"

#include <numbers>
#include <tuple>

namespace nestopt {

struct CotengraAnnealingSchedule {
	double initial_temperature = 2.;
	double final_temperature = 0.05;
	std::size_t temperature_steps = 50;
	std::size_t sweeps_per_temperature = 50;

	void validate() const {
		if (!std::isfinite(initial_temperature) || !std::isfinite(final_temperature) ||
		    initial_temperature <= 0. || final_temperature <= 0. ||
		    temperature_steps == 0 || sweeps_per_temperature == 0)
			throw std::invalid_argument("Cotengra annealing requires positive temperatures, temperature steps and sweeps");
	}

	double temperature(std::size_t step) const {
		// Cotengra uses the geometric midpoint when tsteps == 1.
		const double fraction = temperature_steps == 1 ? 0.5 : static_cast<double>(step) / (temperature_steps - 1);
		return std::exp((1. - fraction) * std::log(initial_temperature) + fraction * std::log(final_temperature));
	}
};

struct CotengraAnnealingProgress {
	OptimizerEvent event;
	std::size_t temperature_step = 0, sweep = 0, attempted = 0;
	double temperature = 0., current_cost = cost_domain::additive_zero();
	double best_cost = cost_domain::additive_zero(), local_delta = 0.;
	bool accepted = false, temperature_finished = false;
};

struct CotengraAnnealingResult {
	Rotation3Stats stats;
	std::size_t sweeps = 0, temperatures = 0, best_step = 0;
	double initial_cost = cost_domain::additive_zero(), final_cost = cost_domain::additive_zero();
	double best_cost = cost_domain::additive_zero();
	bool stopped = false;
};

// Cotengra 0.8.3 simulated_anneal_tree: BFS sweeps and log2 two-node energy.
// RNG and equal-extent child ordering are native; this is not the Python implementation.
template <typename LatType = TensorNetwork>
struct CotengraAnnealingOptimizer : CountedOptimizer {
	CotengraAnnealingSchedule schedule;
	StopCondition stop{}; // Optional caps on rotation attempts and elapsed time.
	OptimizerIdentifier identifier;
	OptimizerCallbacks<CotengraAnnealingProgress, LatType> callbacks;
	CotengraAnnealingResult result;

	bool run(Agent<LatType>& agent, double, std::default_random_engine& rand) {
		schedule.validate();
		if (agent.require_connected_output())
			throw std::invalid_argument("Cotengra SA permits outer products; set require_connected_output=false");
		auto timer = stop.start();
		detail::CallbackClock clock;
		auto& window = *agent.view();
		window.connected = false;
		agent.fix_cost(true);
		result = {};
		result.initial_cost = result.final_cost = result.best_cost = window.root->val.contraction_cost;
		CotengraAnnealingProgress progress{OptimizerEvent::start};
		progress.current_cost = progress.best_cost = result.initial_cost;
		clock.report(callbacks, progress, agent, identifier, true);
		std::uniform_real_distribution<double> uniform(0., 1.);
		std::vector<TreeNode*> queue;
		ThreeSubtreeRotation proposal;
		for (std::size_t t = 0; t < schedule.temperature_steps && window.leaves->size() > 2; ++t) {
			const double temperature = schedule.temperature(t);
			for (std::size_t sweep = 0; sweep < schedule.sweeps_per_temperature; ++sweep) {
				queue.assign(1, window.root);
				for (std::size_t cursor = 0; cursor < queue.size(); ++cursor) {
					if (stop.reached(result.stats.attempted, timer)) {
						result.stopped = true;
						break;
					}
					auto* upper = queue[cursor];
					auto [left, right] = ordered_children(upper);
					const bool left_leaf = left->val.leaf_num == 1, right_leaf = right->val.leaf_num == 1;
					if (left_leaf && right_leaf)
						continue;
					const int rule = std::uniform_int_distribution<int>(left_leaf ? 2 : 0, right_leaf ? 1 : 3)(rand);
					auto* lower = rule < 2 ? left : right;
					auto [a, b] = ordered_children(lower);
					auto* exchanged = (rule == 0 || rule == 3) ? b : a;
					const double before = cost_domain::combine_cost(upper->val.this_cost, lower->val.this_cost);
					propose_three_subtree_rotation(lower, exchanged == lower->left_child, window.flat_edges, false, proposal);
					const double after = cost_domain::combine_cost(proposal.upper_value.this_cost, proposal.lower_value.this_cost);
					const double delta = (cost_domain::to_log(after) - cost_domain::to_log(before)) * std::numbers::log2e * std::numbers::ln10;
					const bool accepted = delta <= 0. || std::log(uniform(rand)) < -delta / temperature;
					++result.stats.attempted;
					++result.stats.proposed;
					if (accepted) {
						apply_three_subtree_rotation(proposal, window.root);
						agent.clear_available_nodes();
						++result.stats.accepted;
						result.stats.uphill_accepted += delta > 0.;
					}
					result.final_cost = window.root->val.contraction_cost;
					if (result.final_cost < result.best_cost) {
						result.best_cost = result.final_cost;
						result.best_step = result.stats.attempted;
					}
					progress = {OptimizerEvent::update, t, sweep, result.stats.attempted, temperature,
					            result.final_cost, result.best_cost, delta, accepted, false};
					clock.report(callbacks, progress, agent, identifier, false, true, detail::CallbackCostRepair::ancestors);
					// The accepted topology determines the remaining sweep, as in Cotengra.
					std::tie(left, right) = ordered_children(upper);
					if (left->val.leaf_num > 2)
						queue.push_back(left);
					if (right->val.leaf_num > 2)
						queue.push_back(right);
				}
				if (result.stopped)
					break;
				++result.sweeps;
			}
			if (result.stopped)
				break;
			++result.temperatures;
			progress.temperature_finished = true;
			clock.report(callbacks, progress, agent, identifier);
		}
		agent.fix_cost(true);
		result.final_cost = window.root->val.contraction_cost;
		progress.event = OptimizerEvent::finish;
		progress.current_cost = result.final_cost;
		progress.best_cost = result.best_cost;
		progress.accepted = progress.temperature_finished = false;
		clock.report(callbacks, progress, agent, identifier, true);
		// Official SA returns the last state, not the historical best state.
		return result.stats.accepted != 0;
	}

  private:
	static std::pair<TreeNode*, TreeNode*> ordered_children(TreeNode* node) {
		auto* left = node->left_child;
		auto* right = node->right_child;
		if (left->val.leaf_num < right->val.leaf_num)
			std::swap(left, right);
		return {left, right};
	}
};

} // namespace nestopt

#endif
