#ifndef NESTOPT_REFERENCE_OPTIMIZER_ANNEALING_HPP
#define NESTOPT_REFERENCE_OPTIMIZER_ANNEALING_HPP

#include "nestopt/optimizers/rotation3.hpp"

namespace nestopt {

enum class AnnealingMode { fixed_temperature_count, fixed_steps_per_temperature };

struct AnnealingSchedule {
	AnnealingMode mode = AnnealingMode::fixed_temperature_count;
	double initial_temperature = 0.1;
	double final_temperature = 0.0001;
	std::size_t temperature_steps = 100;
	std::size_t updates_per_temperature = 1000;
	double cooling_factor = 0.95;
	bool connected = true;

	void validate() const {
		if (!std::isfinite(initial_temperature) || initial_temperature <= 0.)
			throw std::invalid_argument("annealing initial_temperature must be finite and positive");
		switch (mode) {
		case AnnealingMode::fixed_temperature_count:
			if (!std::isfinite(final_temperature) || final_temperature <= 0. || final_temperature > initial_temperature)
				throw std::invalid_argument("annealing requires finite temperatures with 0 < final <= initial");
			if (temperature_steps == 0)
				throw std::invalid_argument("annealing temperature_steps must be positive");
			break;
		case AnnealingMode::fixed_steps_per_temperature:
			if (updates_per_temperature == 0)
				throw std::invalid_argument("annealing updates_per_temperature must be positive");
			if (!std::isfinite(cooling_factor) || cooling_factor <= 0. || cooling_factor >= 1.)
				throw std::invalid_argument("annealing cooling_factor must be finite and between 0 and 1");
			break;
		default:
			throw std::invalid_argument("invalid annealing mode");
		}
	}

	double temperature(std::size_t step) const {
		if (step == 0)
			return initial_temperature;
		if (mode == AnnealingMode::fixed_steps_per_temperature)
			return std::exp(std::log(initial_temperature) + static_cast<double>(step) * std::log(cooling_factor));
		if (temperature_steps == 1)
			return initial_temperature;
		if (step + 1 == temperature_steps)
			return final_temperature;
		const double fraction = static_cast<double>(step) / (temperature_steps - 1);
		return std::exp((1. - fraction) * std::log(initial_temperature) + fraction * std::log(final_temperature));
	}
};

struct AnnealingProgress {
	std::size_t temperature_step;
	std::size_t total_steps;
	Rotation3Update update;
	double best_cost;
	bool temperature_finished = false;
	OptimizerEvent event = OptimizerEvent::update;
};

struct AnnealingResult {
	Rotation3Stats stats;
	double initial_cost = cost_domain::additive_zero();
	double best_cost = cost_domain::additive_zero();
	std::size_t best_step = 0;
};


template <typename LatType = TensorNetwork>
struct AnnealingOptimizer : CountedOptimizer {
	AnnealingSchedule schedule;
	// The optional step cap counts rotation attempts over the entire schedule.
	StopCondition stop{{}, 60.};
	OptimizerIdentifier identifier;
	OptimizerCallbacks<AnnealingProgress, LatType> callbacks;
	AnnealingResult result;

	template <typename RandomEngine>
	bool run(Agent<LatType>& agent, double, RandomEngine& rand) {
		schedule.validate();
		agent.validate_connected(schedule.connected);
		if (!stop.time_limit_s)
			throw std::invalid_argument("annealing requires a finite time budget");
		auto budget = stop.start();
		detail::CallbackClock clock;
		auto& window = *agent.view();
		agent.fix_cost(true);
		result = {};
		result.initial_cost = result.best_cost = window.root->val.contraction_cost;
		auto best = agent.back_up();
		const bool split_time = schedule.mode == AnnealingMode::fixed_temperature_count;
		auto timers = budget.split(std::vector<double>(split_time ? schedule.temperature_steps : 1, 1.));
		if (!split_time)
			timers.front().start();
		Rotation3Optimizer<LatType> rotation;
		rotation.connected = schedule.connected;
		rotation.identifier = identifier;
		AnnealingProgress progress{};
		for (std::size_t step = 0; ; ++step) {
			if (split_time && step == schedule.temperature_steps)
				break;
			if (step != 0 && ((stop.max_steps && result.stats.attempted >= *stop.max_steps) ||
			    (!split_time && timers.front().expired())))
				break;
			auto& timer = timers[split_time ? step : 0];
			if (split_time)
				timer.start();
			rotation.temperature = schedule.temperature(step);
			rotation.stop.time_limit_s = timer.split({1.}).front().budget();
			rotation.stop.max_steps = split_time ? std::nullopt :
			    std::optional<std::size_t>(schedule.updates_per_temperature);
			if (stop.max_steps) {
				const auto remaining = *stop.max_steps - result.stats.attempted;
				rotation.stop.max_steps = rotation.stop.max_steps ?
				    std::min(*rotation.stop.max_steps, remaining) : remaining;
			}
			rotation.callbacks.output = [&](const Rotation3Update& update, const auto&, const auto&) {
				if (update.event == OptimizerEvent::finish)
					return;
				const auto total = result.stats.attempted + update.step;
				if (update.current_cost < result.best_cost) {
					best = agent.back_up();
					result.best_cost = update.current_cost;
					result.best_step = total;
				}
				progress = {step, total, update, result.best_cost, false,
				    step == 0 && update.step == 0 ? OptimizerEvent::start : OptimizerEvent::update};
				clock.report(callbacks, progress, agent, identifier, progress.event == OptimizerEvent::start, true,
				             detail::CallbackCostRepair::ancestors);
			};
			agent.optimize(window, rotation, window.window_cost(), rand);
			result.stats += rotation.stats;
			progress.temperature_finished = true;
			progress.event = OptimizerEvent::update;
			clock.report(callbacks, progress, agent, identifier, false, true, detail::CallbackCostRepair::ancestors);
		}
		agent.restore(window, best);
		agent.fix_cost(true);
		progress.event = OptimizerEvent::finish;
		progress.temperature_finished = false;
		progress.update.current_cost = result.best_cost;
		progress.update.proposed = progress.update.accepted = false;
		clock.report(callbacks, progress, agent, identifier, true);
		return result.stats.accepted != 0;
	}
};

} // namespace nestopt

#endif
