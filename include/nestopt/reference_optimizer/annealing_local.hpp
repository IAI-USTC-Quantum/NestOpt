#ifndef NESTOPT_REFERENCE_OPTIMIZER_ANNEALING_LOCAL_HPP
#define NESTOPT_REFERENCE_OPTIMIZER_ANNEALING_LOCAL_HPP

#include "nestopt/reference_optimizer/annealing.hpp"
#include "nestopt/reference_optimizer/local.hpp"
#include <optional>

namespace nestopt {

// Continue LO from SA's returned terminal state on the same window and RNG.
// Repair between stages only when the next stage requires a connected input.
template <typename LatType = TensorNetwork>
struct AnnealingLocalOptimizer : CountedOptimizer {
	AnnealingOptimizer<LatType> sa;
	std::optional<AnnealingOptimizer<LatType>> cooling;
	LocalOptimizer<LatType> lo;
	OptimizerIdentifier identifier;

	AnnealingLocalOptimizer() {
		sa.schedule = {1., 1., true, RotationEnergy::local, 1.};
		sa.stop = {1000000, {}};
		sa.best_policy = AnnealingBestPolicy::none;
		lo.size = 12;
		lo.stop = {1000, {}};
	}

	bool run(Agent<LatType>& agent, double cost, std::default_random_engine& rand) {
		auto& window = *agent.view();
		sa.identifier = lo.identifier = identifier;
		const bool sa_changed = agent.optimize(window, sa, cost, rand);
		bool cooled = false;
		if (cooling) {
			cooling->identifier = identifier;
			if (cooling->schedule.connected && !window.connected)
				agent.reorder_connected();
			cooled = agent.optimize(window, *cooling, agent.window_cost(), rand);
		}
		if (lo.exact.connected && !window.connected)
			agent.reorder_connected();
		const bool lo_changed = agent.optimize(window, lo, agent.window_cost(), rand);
		agent.finish_connected_output();
		return sa_changed || cooled || lo_changed;
	}
};

} // namespace nestopt

#endif
