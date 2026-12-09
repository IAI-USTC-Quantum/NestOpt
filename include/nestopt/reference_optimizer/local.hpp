#ifndef NESTOPT_REFERENCE_OPTIMIZER_LOCAL_HPP
#define NESTOPT_REFERENCE_OPTIMIZER_LOCAL_HPP

#include "nestopt/reference_optimizer/control.hpp"
#include "nestopt/optimizers/exact.hpp"
#include "nestopt/window/expanders/random.hpp"
#include "nestopt/window/root_choosers/random.hpp"

namespace nestopt {

struct LocalProgress {
	OptimizerEvent event;
	std::size_t steps;
	std::size_t solved_windows;
	bool accepted = false;
};

template <typename LatType = TensorNetwork, typename Chooser = RandomRootChooser,
          typename Expander = RandomExpander>
struct LocalOptimizer : CountedOptimizer {
	std::size_t size = 16;
	StopCondition stop{10000, {}};
	Chooser chooser;
	Expander expander;
	ExactOptimizer exact;
	OptimizerIdentifier identifier;
	OptimizerCallbacks<LocalProgress, LatType> callbacks;
	std::size_t steps_run = 0, solved_windows = 0;

	explicit LocalOptimizer(Chooser root_chooser = {}, Expander window_expander = {})
	    : chooser(std::move(root_chooser)), expander(std::move(window_expander)) {}

	bool run(Agent<LatType>& agent, double, std::default_random_engine& rand) {
		if (size < 3)
			throw std::invalid_argument("local window size must be at least 3");
		agent.validate_connected(exact.connected);
		agent.view()->connected = agent.view()->connected && exact.connected;
		auto timer = stop.start();
		detail::CallbackClock clock;
		steps_run = solved_windows = 0;
		bool accepted = false;
		clock.report(callbacks, {OptimizerEvent::start, 0, 0}, agent, identifier, true);
		const auto target = std::min(size, agent.view()->leaves->size());
		const bool has_callbacks = callbacks.output || callbacks.save;
		const std::size_t clock_interval = target <= 8 ? 64 : target <= 11 ? 16 : 1;
		const auto reached_stop = [&] {
			if (stop.max_steps && steps_run >= *stop.max_steps)
				return true;
			return timer.budget() && (steps_run % clock_interval == 0) && timer.expired();
		};
		while (target > 2 && !reached_stop()) {
			if (agent.available_nodes(target).empty())
				break;
			auto [window, cost] = agent.choose_sub_window(chooser, expander, target, rand);
			accepted = agent.optimize(window, exact, cost, rand);
			solved_windows += accepted;
			++steps_run;
			if (has_callbacks && !reached_stop())
				clock.report(callbacks, {OptimizerEvent::update, steps_run, solved_windows, accepted}, agent, identifier);
		}
		agent.finish_connected_output();
		// Repair inside this count layer even when no output or saving is enabled.
		agent.fix_cost(true);
		clock.report(callbacks, {OptimizerEvent::finish, steps_run, solved_windows, accepted}, agent, identifier, true);
		return solved_windows != 0;
	}
};

} // namespace nestopt

#endif
