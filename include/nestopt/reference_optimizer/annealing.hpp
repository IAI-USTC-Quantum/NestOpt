#ifndef NESTOPT_REFERENCE_OPTIMIZER_ANNEALING_HPP
#define NESTOPT_REFERENCE_OPTIMIZER_ANNEALING_HPP

#include "nestopt/kernels/rotation3.hpp"
#include "nestopt/kernels/sa_bitset.hpp"
#include "nestopt/reference_optimizer/control.hpp"

#include <limits>
#include <optional>

namespace nestopt {

struct AnnealingSchedule {
	double initial_temperature = 0.1;
	double final_temperature = 0.0001;
	bool connected = true;
	RotationEnergy energy = RotationEnergy::global;
	double cooling_factor = 0.9999;

	void validate() const {
		if (!std::isfinite(initial_temperature) || !std::isfinite(final_temperature) ||
		    final_temperature < 0. || initial_temperature < final_temperature ||
		    (final_temperature == 0. && initial_temperature != 0.))
			throw std::invalid_argument("annealing requires 0 < final <= initial, or both temperatures zero");
		if (!std::isfinite(cooling_factor) || cooling_factor <= 0. || cooling_factor > 1.)
			throw std::invalid_argument("SA cooling_factor must be in (0, 1]");
	}
};

enum class AnnealingBestPolicy { none, track, restore };

struct AnnealingProgress : Rotation3Update {
	double best_cost = std::numeric_limits<double>::quiet_NaN();
	OptimizerEvent event = OptimizerEvent::update;
};

struct AnnealingResult {
	Rotation3Stats stats;
	double initial_cost = cost_domain::additive_zero();
	double final_cost = cost_domain::additive_zero();
	double best_cost = std::numeric_limits<double>::quiet_NaN();
	std::size_t best_step = 0;
	double time_to_best_s = 0.;
	double rotation_loop_s = 0.;
};

template <typename LatType = TensorNetwork>
struct AnnealingOptimizer : CountedOptimizer {
	static constexpr int default_steps = 100000;
	AnnealingSchedule schedule;
	std::optional<Squeeze> squeeze;
	StopCondition stop{default_steps, {}};
	AnnealingBestPolicy best_policy = AnnealingBestPolicy::none;
	OptimizerIdentifier identifier;
	OptimizerCallbacks<AnnealingProgress, LatType> callbacks;
	std::size_t output_interval_steps = 0;
	std::size_t save_interval_steps = 0;
	bool time_rotation_loop = false;
	AnnealingResult result;

	const typename Agent<LatType>::Backup& best_tree() const {
		if (!best_)
			throw std::logic_error("best_tree requires SA best tracking");
		return *best_;
	}

	template <typename RandomEngine>
	bool run(Agent<LatType>& agent, double, RandomEngine& rand) {
		schedule.validate();
		if ((!stop.max_steps && !stop.time_limit_s && !stop.deadline) || (stop.max_steps && *stop.max_steps == 0))
			throw std::invalid_argument("SA requires a positive step limit or a time limit");
		agent.validate_connected(schedule.connected);
		auto timer = stop.start();
		detail::CallbackClock clock;
		auto& window = *agent.view();
		window.connected = window.connected && schedule.connected;
		agent.fix_cost(true);
		result = {};
		result.initial_cost = result.final_cost = window.root->val.contraction_cost;
		best_.reset();
		const bool track_best = best_policy != AnnealingBestPolicy::none;
		const int internal_count = static_cast<int>(window.internal_nodes->size());
		auto width_score = squeeze ? squeeze->score(*window.internal_nodes) : 0;
		auto best_width_score = width_score;
		ThreeSubtreeRotation width_scratch;
		if (track_best) {
			result.best_cost = result.initial_cost;
			best_ = agent.back_up();
		}
		const auto costs = (squeeze || schedule.energy == RotationEnergy::local) && !track_best ?
		    RotationCostUpdate::deferred : RotationCostUpdate::eager;
		const auto repair = costs == RotationCostUpdate::deferred ?
		    detail::CallbackCostRepair::window : detail::CallbackCostRepair::ancestors;
		double temperature = schedule.initial_temperature;
		double last_temperature = temperature;
		AnnealingProgress progress{{0, temperature, false, false, result.initial_cost},
		                           result.best_cost, OptimizerEvent::start};
		clock.report(callbacks, progress, agent, identifier, true, true, detail::CallbackCostRepair::ancestors);
		constexpr std::size_t clock_interval = 1000;
		const auto stopped = [&] {
			return (stop.max_steps && result.stats.attempted >= *stop.max_steps) ||
			    (timer.budget() && result.stats.attempted % clock_interval == 0 && timer.expired());
		};
		std::vector<TreeNode*> candidates;
		candidates.reserve(window.internal_nodes->size());
		for (auto* node : *window.internal_nodes)
			if (node != window.root) candidates.push_back(node);
		std::uniform_int_distribution<std::size_t> choose(0, candidates.empty() ? 0 : candidates.size() - 1);
		std::uniform_real_distribution<double> uniform(0., 1.);
		std::bernoulli_distribution side(0.5);
		const bool has_callbacks = callbacks.output || callbacks.save;
		const bool timed_callbacks = (callbacks.output && callbacks.output_interval_s > 0.) ||
		    (callbacks.save && callbacks.save_interval_s > 0.);
		BitsetSAState bitset;
		const bool use_bitset = !squeeze && !candidates.empty() && bitset.init(window, schedule.connected);
		const auto loop_start = time_rotation_loop ? TIMER::BudgetTimer::Clock::now() : TIMER::BudgetTimer::TimePoint{};
		if (use_bitset) {
			const auto& bs_candidates = bitset.candidates();
			const bool is_local = schedule.energy == RotationEnergy::local;
			while (!stopped()) {
				last_temperature = temperature;
				++result.stats.attempted;
				const double u = uniform(rand);
				const int lower_id = bs_candidates[choose(rand)];
				const bool exchange_left = side(rand);
				const Rotation3Result update = is_local
				    ? bitset.attempt<RotationEnergy::local>(lower_id, exchange_left, schedule.connected,
				                                            temperature, u, costs)
				    : bitset.attempt<RotationEnergy::global>(lower_id, exchange_left, schedule.connected,
				                                             temperature, u, costs);
				result.stats.proposed += update.proposed;
				result.stats.accepted += update.accepted;
				result.stats.uphill_accepted += update.accepted && update.uphill;
				if (track_best && update.accepted && bitset.root_cost() < result.best_cost) {
					bitset.sync_to_tree(window.flat_edges);
					best_ = agent.back_up();
					result.best_cost = window.root->val.contraction_cost;
					result.best_step = result.stats.attempted;
					result.time_to_best_s = timer.elapsed();
				}
				if (has_callbacks) {
					const bool poll_time = result.stats.attempted % clock_interval == 0;
					const bool output = callbacks.output && (output_interval_steps ?
					    result.stats.attempted % output_interval_steps == 0 : callbacks.output_interval_s <= 0. || poll_time);
					const bool save = callbacks.save && (save_interval_steps ?
					    result.stats.attempted % save_interval_steps == 0 : callbacks.save_interval_s <= 0. || poll_time);
					if (output || save || (timed_callbacks && poll_time)) {
						bitset.sync_to_tree(window.flat_edges);
						clock.report_lazy(callbacks, [&]() -> const AnnealingProgress& {
							const double current = window.root->val.contraction_cost;
							progress = {{result.stats.attempted, temperature, update.proposed, update.accepted, current},
							            result.best_cost};
							result.final_cost = current;
							return progress;
						}, agent, identifier, false, save, repair, output, timed_callbacks && poll_time);
					}
				}
				temperature = std::max(schedule.final_temperature, temperature * schedule.cooling_factor);
				if (temperature <= schedule.final_temperature * (1. + 1e-12))
					temperature = schedule.final_temperature;
			}
			bitset.sync_to_tree(window.flat_edges);
		} else {
			while (!stopped()) {
				last_temperature = temperature;
				++result.stats.attempted;
				Rotation3Result update;
				if (!candidates.empty()) {
					const double u = uniform(rand);
					const double allowance = temperature == 0. ? 0. :
					    u == 0. ? std::numeric_limits<double>::max() : -temperature * std::log(u);
					auto* lower = candidates[choose(rand)];
					const bool exchange_left = side(rand);
					if (squeeze)
						update = attempt_squeeze_rotation(lower, exchange_left, window.flat_edges,
						    schedule.connected, allowance, costs, window.root, *squeeze,
						    internal_count, width_score, width_scratch);
					else update = schedule.energy == RotationEnergy::local
					    ? attempt_rotation3_local(lower, exchange_left, window.flat_edges, schedule.connected, allowance, costs, window.root)
					    : attempt_rotation3(lower, exchange_left, window.flat_edges, schedule.connected, allowance, costs, window.root);
				}
				result.stats.proposed += update.proposed;
				result.stats.accepted += update.accepted;
				result.stats.uphill_accepted += update.accepted && update.uphill;
				if (track_best && update.accepted && (squeeze ? width_score < best_width_score :
				        window.root->val.contraction_cost < result.best_cost)) {
					best_ = agent.back_up();
					best_width_score = width_score;
					result.best_cost = window.root->val.contraction_cost;
					result.best_step = result.stats.attempted;
					result.time_to_best_s = timer.elapsed();
				}
				if (has_callbacks) {
					const bool poll_time = result.stats.attempted % clock_interval == 0;
					const bool output = callbacks.output && (output_interval_steps ?
					    result.stats.attempted % output_interval_steps == 0 : callbacks.output_interval_s <= 0. || poll_time);
					const bool save = callbacks.save && (save_interval_steps ?
					    result.stats.attempted % save_interval_steps == 0 : callbacks.save_interval_s <= 0. || poll_time);
					// Keep timed polling independent of any additional step gate.
					if (output || save || (timed_callbacks && poll_time))
						clock.report_lazy(callbacks, [&]() -> const AnnealingProgress& {
							const double current = window.root->val.contraction_cost;
							progress = {{result.stats.attempted, temperature, update.proposed, update.accepted, current},
							            result.best_cost};
							result.final_cost = current;
							return progress;
						}, agent, identifier, false, save, repair, output, timed_callbacks && poll_time);
				}
				temperature = std::max(schedule.final_temperature, temperature * schedule.cooling_factor);
				if (temperature <= schedule.final_temperature * (1. + 1e-12))
					temperature = schedule.final_temperature;
			}
		}
		if (time_rotation_loop)
			result.rotation_loop_s = std::chrono::duration<double>(TIMER::BudgetTimer::Clock::now() - loop_start).count();
		if (best_policy == AnnealingBestPolicy::restore)
			agent.restore(window, *best_);
		const bool reorder = agent.connected_output_pending();
		const double best_before_reorder = result.best_cost;
		if (reorder) {
			// Export the best snapshot in the same connected form as the terminal tree.
			if (best_policy == AnnealingBestPolicy::track) {
				const auto terminal = agent.back_up();
				agent.restore(window, *best_);
				agent.reorder_connected();
				agent.fix_cost(true);
				result.best_cost = window.root->val.contraction_cost;
				if (squeeze) best_width_score = squeeze->score(*window.internal_nodes);
				best_ = agent.back_up();
				agent.restore(window, terminal);
			}
			agent.reorder_connected();
		}
		agent.fix_cost(true);
		result.final_cost = window.root->val.contraction_cost;
		if (reorder && track_best &&
		    (best_policy == AnnealingBestPolicy::restore || (squeeze ?
		        squeeze->score(*window.internal_nodes) < best_width_score : result.final_cost < result.best_cost))) {
			best_ = agent.back_up();
			result.best_cost = result.final_cost;
		}
		if (reorder && track_best && result.best_cost != best_before_reorder) {
			result.best_step = result.stats.attempted;
			result.time_to_best_s = timer.elapsed();
		}
		if (result.stats.accepted != 0) {
			agent.clear_available_nodes();
		}
		progress.event = OptimizerEvent::finish;
		progress.step = result.stats.attempted;
		progress.temperature = last_temperature;
		progress.best_cost = result.best_cost;
		progress.current_cost = result.final_cost;
		progress.proposed = progress.accepted = false;
		clock.report(callbacks, progress, agent, identifier, true);
		return result.stats.accepted != 0;
	}

  private:
	std::optional<typename Agent<LatType>::Backup> best_;
};

} // namespace nestopt

#endif
