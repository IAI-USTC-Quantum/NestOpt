#ifndef NESTOPT_REFERENCE_OPTIMIZER_ANNEALING_LOCAL_HPP
#define NESTOPT_REFERENCE_OPTIMIZER_ANNEALING_LOCAL_HPP

#include "nestopt/reference_optimizer/annealing.hpp"
#include "nestopt/reference_optimizer/local.hpp"
#include <algorithm>
#include <optional>

namespace nestopt {

struct ConvergedLocalStage {
	std::size_t size = 6;
	std::size_t initial_steps = 0; // Steps run before checking chunk convergence.
	std::size_t chunk_steps = 2000;
	std::size_t max_steps = 48000;
	double min_log10_drop = 0.01;
};

struct GatedLocalStage : ConvergedLocalStage {
	// Run when no outer acceptance ceiling is set or current log10(F_win) <= ceiling + margin.
	double ceiling_margin_log10 = 1.0;
};

// Continue LO from SA's returned terminal state on the same window and RNG.
// Repair between stages only when the next stage requires a connected input.
template <typename LatType = TensorNetwork>
struct AnnealingLocalOptimizer : CountedOptimizer {
	AnnealingOptimizer<LatType> sa;
	std::optional<AnnealingOptimizer<LatType>> cooling;
	LocalOptimizer<LatType> lo;
	std::optional<ConvergedLocalStage> converged_lo;
	std::optional<GatedLocalStage> gated_lo;
	std::optional<double> acceptance_ceiling_log10;
	OptimizerIdentifier identifier;
	std::size_t converged_lo_steps_run = 0;
	std::size_t gated_lo_steps_run = 0;
	bool gated_lo_ran = false;

	AnnealingLocalOptimizer() {
		sa.schedule = {1., 1., true, RotationEnergy::local, 1.};
		sa.stop = {1000000, {}};
		sa.best_policy = AnnealingBestPolicy::none;
		lo.size = 12;
		lo.stop = {1000, {}};
	}

	void set_acceptance_ceiling(std::optional<double> ceiling_log10) noexcept {
		acceptance_ceiling_log10 = ceiling_log10;
	}

	bool run(Agent<LatType>& agent, double cost, std::default_random_engine& rand) {
		auto& window = *agent.view();
		converged_lo_steps_run = 0;
		gated_lo_steps_run = 0;
		gated_lo_ran = false;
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
		bool lo_changed = false;
		if (!converged_lo && !gated_lo) {
			lo_changed = agent.optimize(window, lo, agent.window_cost(), rand);
		} else {
			using Clock = TIMER::BudgetTimer::Clock;
			std::optional<TIMER::BudgetTimer::TimePoint> deadline = lo.stop.deadline;
			if (lo.stop.time_limit_s) {
				const auto rel = Clock::now() + std::chrono::duration_cast<Clock::duration>(
				    std::chrono::duration<double>(std::max(0., *lo.stop.time_limit_s)));
				deadline = deadline ? std::min(*deadline, rel) : rel;
			}
			const auto expired = [&] { return deadline && Clock::now() >= *deadline; };
			bool ran_first_lo = false;
			if (converged_lo) {
				lo_changed = run_converged_stage(agent, window, *converged_lo, deadline, rand, converged_lo_steps_run);
				ran_first_lo = true;
			} else if (!expired()) {
				LocalOptimizer<LatType> first = lo;
				first.identifier = identifier;
				first.stop = {lo.stop.max_steps, {}, deadline};
				lo_changed = agent.optimize(window, first, agent.window_cost(), rand);
				ran_first_lo = true;
			}
			if (gated_lo && !expired()) {
				if (!ran_first_lo)
					agent.fix_cost();
				const double cur_log = cost_domain::to_log(agent.window_cost());
				if (!acceptance_ceiling_log10 || cur_log <= *acceptance_ceiling_log10 + gated_lo->ceiling_margin_log10) {
					gated_lo_ran = true;
					lo_changed = run_converged_stage(agent, window, *gated_lo, deadline, rand, gated_lo_steps_run) || lo_changed;
				}
			}
		}
		agent.finish_connected_output();
		return sa_changed || cooled || lo_changed;
	}

  private:
	bool run_converged_stage(Agent<LatType>& agent, TreeWindow<LatType>& window, const ConvergedLocalStage& stage,
	                         const std::optional<TIMER::BudgetTimer::TimePoint>& deadline,
	                         std::default_random_engine& rand, std::size_t& total_steps) {
		if (stage.size < 3 || stage.max_steps == 0 || (stage.initial_steps == 0 && stage.chunk_steps == 0) ||
		    !std::isfinite(stage.min_log10_drop) || stage.min_log10_drop < 0.)
			throw std::invalid_argument("invalid converged local stage configuration");
		using Clock = TIMER::BudgetTimer::Clock;
		const auto expired = [&] { return deadline && Clock::now() >= *deadline; };
		if (expired())
			return false;
		bool changed = false;
		std::size_t done = 0;
		auto run_chunk = [&](std::size_t steps) {
			if (!steps || expired())
				return false;
			LocalOptimizer<LatType> chunk = lo;
			chunk.size = stage.size;
			chunk.identifier = identifier;
			chunk.stop = {steps, {}, deadline};
			const bool accepted = agent.optimize(window, chunk, agent.window_cost(), rand);
			done += chunk.steps_run;
			total_steps += chunk.steps_run;
			changed = changed || accepted;
			return chunk.steps_run > 0;
		};
		if (stage.initial_steps > 0) {
			run_chunk(std::min(stage.initial_steps, stage.max_steps));
		} else {
			agent.fix_cost();
		}
		double best_log = cost_domain::to_log(agent.window_cost());
		while (stage.chunk_steps > 0 && done < stage.max_steps && !expired()) {
			const std::size_t next = std::min(stage.chunk_steps, stage.max_steps - done);
			if (!run_chunk(next))
				break;
			const double cur_log = cost_domain::to_log(agent.window_cost());
			if (best_log - cur_log >= stage.min_log10_drop)
				best_log = cur_log;
			else
				break;
		}
		return changed;
	}
};

} // namespace nestopt

#endif
