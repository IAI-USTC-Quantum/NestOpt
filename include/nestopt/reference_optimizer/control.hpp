#ifndef NESTOPT_REFERENCE_OPTIMIZER_CONTROL_HPP
#define NESTOPT_REFERENCE_OPTIMIZER_CONTROL_HPP

#include "nestopt/agent.hpp"
#include <timer/budget_timer.hpp>

#include <functional>
#include <optional>

namespace nestopt {

// Configuration is copied with an optimizer; elapsed time and counts are not.
struct StopCondition {
	std::optional<std::size_t> max_steps;
	std::optional<double> time_limit_s;

	TIMER::BudgetTimer start() const {
		auto timer = time_limit_s ? TIMER::BudgetTimer(*time_limit_s) : TIMER::BudgetTimer();
		timer.start();
		return timer;
	}
	bool reached(std::size_t steps, const TIMER::BudgetTimer& timer) const {
		return (max_steps && steps >= *max_steps) || timer.expired();
	}
};

struct ForestPosition {
	std::size_t generation;
	std::size_t tree;
	bool operator==(const ForestPosition&) const = default;
};

// Empty for standalone calls. Nested forests append to the path; indices are zero-based.
using OptimizerIdentifier = std::vector<ForestPosition>;
enum class OptimizerEvent { start, update, finish };

template <typename Progress, typename LatType = TensorNetwork>
struct OptimizerCallbacks {
	using Function = std::function<void(const Progress&, const Agent<LatType>&, const OptimizerIdentifier&)>;
	Function output;
	Function save;
	double output_interval_s = 0.;
	double save_interval_s = 0.;
};

namespace detail {

enum class CallbackCostRepair { window, ancestors };

// Each run owns its callback clocks. Reading or saving a tree always sees repaired caches.
class CallbackClock {
	using Clock = TIMER::BudgetTimer::Clock;
	Clock::time_point output_ = Clock::now(), save_ = output_;

  public:
	template <typename Progress, typename LatType>
	void report(const OptimizerCallbacks<Progress, LatType>& callbacks, const Progress& progress,
	            Agent<LatType>& agent, const OptimizerIdentifier& identifier, bool force = false, bool allow_save = true,
	            CallbackCostRepair repair = CallbackCostRepair::window) {
		const auto now = Clock::now();
		const bool output = callbacks.output && (force ||
		    std::chrono::duration<double>(now - output_).count() >= callbacks.output_interval_s);
		const bool save = allow_save && callbacks.save && (force ||
		    std::chrono::duration<double>(now - save_).count() >= callbacks.save_interval_s);
		if (!output && !save)
			return;
		if (agent.view()) {
			if (repair == CallbackCostRepair::window)
				agent.fix_cost(true);
			else
				agent.fix_ancestors(*agent.view());
		}
		if (output) {
			output_ = now;
			callbacks.output(progress, agent, identifier);
		}
		if (save) {
			save_ = now;
			callbacks.save(progress, agent, identifier);
		}
	}
};

} // namespace detail
} // namespace nestopt

#endif
