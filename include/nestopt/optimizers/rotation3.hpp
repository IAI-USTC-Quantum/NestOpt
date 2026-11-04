#ifndef NESTOPT_OPTIMIZERS_ROTATION3_HPP
#define NESTOPT_OPTIMIZERS_ROTATION3_HPP

#include "nestopt/agent.hpp"
#include "nestopt/kernels/three_subtree_rotation.hpp"
#include "nestopt/reference_optimizer/control.hpp"

#include <cmath>
#include <functional>
#include <random>
#include <stdexcept>

namespace nestopt {

struct Rotation3Stats {
	std::size_t attempted = 0;
	std::size_t proposed = 0;
	std::size_t accepted = 0;
	std::size_t uphill_accepted = 0;

	Rotation3Stats& operator+=(const Rotation3Stats& other) {
		attempted += other.attempted;
		proposed += other.proposed;
		accepted += other.accepted;
		uphill_accepted += other.uphill_accepted;
		return *this;
	}
};

struct Rotation3Update {
	std::size_t step;
	double temperature;
	bool proposed;
	bool accepted;
	double current_cost;
	double proposed_cost;
	OptimizerEvent event = OptimizerEvent::update;
};

// Energy is log10 of the supplied cumulative cost. A zero temperature
// accepts only non-increasing proposals.
inline double metropolis_probability(double current_cost, double proposed_cost, double temperature) {
	if (proposed_cost <= current_cost)
		return 1.;
	if (temperature == 0.)
		return 0.;
	const double delta = cost_domain::to_log(proposed_cost) - cost_domain::to_log(current_cost);
	return std::exp(-delta / temperature);
}

// One fixed-temperature batch. Cooling, restarts and best-tree restoration
// belong to the caller; the next batch continues from this batch's final state.
template <typename LatType = TensorNetwork>
class Rotation3Optimizer : public CountedOptimizer {
  public:
	double temperature = 0.1;
	StopCondition stop{1000, {}};
	bool connected = true;
	Rotation3Stats stats;
	double final_cost = cost_domain::additive_zero();
	OptimizerIdentifier identifier;
	OptimizerCallbacks<Rotation3Update, LatType> callbacks;

	template <typename RandomEngine>
	bool run(Agent<LatType>& agent, double, RandomEngine& rand) {
		agent.validate_connected(connected);
		if (!std::isfinite(temperature) || temperature < 0.)
			throw std::invalid_argument("SA temperature must be finite and nonnegative");
		auto& window = *agent.view();
#ifndef NDEBUG
		agent.validate();
#endif
		auto timer = stop.start();
		detail::CallbackClock clock;
		agent.fix_cost(true);
		stats = {};
		final_cost = window.root->val.contraction_cost;
		clock.report(callbacks, {0, temperature, false, false, final_cost, final_cost, OptimizerEvent::start},
		             agent, identifier, true, true, detail::CallbackCostRepair::ancestors);
		const auto& nodes = *window.internal_nodes;
		std::uniform_real_distribution<double> uniform(0., 1.);
		for (std::size_t step = 0; !stop.reached(stats.attempted, timer); ++step) {
			++stats.attempted;
			bool proposed = false, accepted = false;
			double cost = final_cost;
			if (nodes.size() >= 2) {
				TreeNode* lower;
				do {
					lower = nodes[std::uniform_int_distribution<std::size_t>(0, nodes.size() - 1)(rand)];
				} while (lower == window.root);
				auto* upper = lower->parent;
				const bool side = std::bernoulli_distribution(0.5)(rand);
				// Check both directions of a connected move; fixed outer products elsewhere are allowed.
				const bool valid_start = !connected ||
				    (share_index(lower->left_child->val, lower->right_child->val, window.flat_edges) &&
				     share_index(upper->left_child->val, upper->right_child->val, window.flat_edges));
				proposed = agent.window_root_allowed(upper) && valid_start &&
				    propose_three_subtree_rotation(lower, side, window.flat_edges, connected, proposal_);
				if (proposed) {
					++stats.proposed;
					cost = rotation_cost(proposal_, window.root);
					auto* energy_root = agent.acceptance_root(upper);
					const double before = energy_root->val.contraction_cost;
					const double after = rotation_cost(proposal_, energy_root);
					const bool uphill = after > before;
					accepted = !uphill || uniform(rand) < metropolis_probability(before, after, temperature);
					if (accepted) {
						apply_three_subtree_rotation(proposal_, window.root);
						agent.invalidate_connectivity(lower);
						agent.clear_available_nodes();
						final_cost = window.root->val.contraction_cost;
						++stats.accepted;
						stats.uphill_accepted += uphill;
					}
				}
			}
			clock.report(callbacks, {step + 1, temperature, proposed, accepted, final_cost, cost},
			             agent, identifier, false, true, detail::CallbackCostRepair::ancestors);
		}
		agent.fix_cost(true);
		clock.report(callbacks, {stats.attempted, temperature, false, false, final_cost, final_cost, OptimizerEvent::finish},
		             agent, identifier, true, true, detail::CallbackCostRepair::ancestors);
		return stats.accepted != 0;
	}

  private:
	ThreeSubtreeRotation proposal_;
};

} // namespace nestopt

#endif
