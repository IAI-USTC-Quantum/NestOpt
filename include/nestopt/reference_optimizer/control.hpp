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
	std::optional<TIMER::BudgetTimer::TimePoint> deadline{};

	TIMER::BudgetTimer start() const {
		auto limit = time_limit_s;
		const auto now = TIMER::BudgetTimer::Clock::now();
		if (deadline) {
			const auto remaining = std::max(0., std::chrono::duration<double>(*deadline - now).count());
			limit = limit ? std::min(*limit, remaining) : remaining;
		}
		auto timer = limit ? TIMER::BudgetTimer(*limit) : TIMER::BudgetTimer();
		timer.start(now);
		return timer;
	}
	bool reached(std::size_t steps, const TIMER::BudgetTimer& timer) const {
		return (max_steps && steps >= *max_steps) || (timer.budget() && timer.expired());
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
	Clock::time_point polled_ = Clock::now(), output_ = polled_, save_ = polled_;

  public:
	template <typename Progress, typename LatType>
	void report(const OptimizerCallbacks<Progress, LatType>& callbacks, const Progress& progress,
	            Agent<LatType>& agent, const OptimizerIdentifier& identifier, bool force = false, bool allow_save = true,
	            CallbackCostRepair repair = CallbackCostRepair::window) {
		report_lazy(callbacks, [&]() -> const Progress& { return progress; }, agent, identifier, force, allow_save, repair);
	}

	// Build progress only when a callback is due, after repairing the tree caches.
	template <typename Progress, typename LatType, typename MakeProgress>
	void report_lazy(const OptimizerCallbacks<Progress, LatType>& callbacks, MakeProgress&& make_progress,
	                 Agent<LatType>& agent, const OptimizerIdentifier& identifier, bool force = false, bool allow_save = true,
	                 CallbackCostRepair repair = CallbackCostRepair::window, bool allow_output = true, bool poll_time = true) {
		if (!callbacks.output && !callbacks.save)
			return;
		// Step-based callbacks need no clock read between timed polling points.
		if (force || poll_time) polled_ = Clock::now();
		const bool output = allow_output && callbacks.output && (force ||
		    callbacks.output_interval_s <= 0. ||
		    std::chrono::duration<double>(polled_ - output_).count() >= callbacks.output_interval_s);
		const bool save = allow_save && callbacks.save && (force ||
		    callbacks.save_interval_s <= 0. ||
		    std::chrono::duration<double>(polled_ - save_).count() >= callbacks.save_interval_s);
		if (!output && !save)
			return;
		if (agent.view()) {
			if (repair == CallbackCostRepair::window)
				agent.fix_cost(true);
			else
				agent.fix_ancestors(*agent.view());
		}
		const auto& progress = make_progress();
		if (output) {
			output_ = polled_;
			callbacks.output(progress, agent, identifier);
		}
		if (save) {
			save_ = polled_;
			callbacks.save(progress, agent, identifier);
		}
	}
};

} // namespace detail
} // namespace nestopt

#endif
