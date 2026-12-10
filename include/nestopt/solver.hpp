#ifndef NESTOPT_SOLVER_HPP
#define NESTOPT_SOLVER_HPP

#include "nestopt/builders/greedy.hpp"
#include "nestopt/component_search.hpp"
#include "nestopt/preprocess/preprocess.hpp"
#include "nestopt/reference_optimizer/annealing_local.hpp"
#include "nestopt/reference_optimizer/nested.hpp"

namespace nestopt {

namespace solver {
using Clock = std::chrono::steady_clock;
using TimePoint = Clock::time_point;
inline constexpr std::size_t pilot_steps = 1000, hold_steps = 10000;

inline void validate_budget(double seconds) {
	if ((std::bit_cast<std::uint64_t>(seconds) & 0x7ff0000000000000ULL) == 0x7ff0000000000000ULL ||
	    seconds < 1. || seconds >= std::chrono::duration<double>(TimePoint::max() - Clock::now()).count())
		throw std::invalid_argument("solver time budget must be finite, at least 1 second, and fit the clock");
}

struct Refinement {
	std::size_t outer = 0, local = 0, inner_sa_steps = 0, inner_lo_steps = 0; // SA steps per phase (warmup and cooling).
	std::chrono::seconds nlo100_budget{0}; // Before switching to this window size.
	std::size_t inner_lo_chunk = 0, inner_lo_max_steps = 0;
	double inner_lo_min_drop = 0.01;
	std::size_t gated_local = 0, gated_lo_chunk = 0, gated_lo_max_steps = 0;
	double gated_lo_min_drop = 0.01, gated_lo_ceiling_margin = 1.0;
};

inline constexpr Refinement nlo100{
    100, 6, 50'000, 2000, std::chrono::seconds{0},
    2000, 48'000, 0.01
};

inline Refinement refinement_for(std::size_t n) {
	using std::chrono::seconds;
	if (n < 20) return {};
	if (n < 60) return {0, 16};
	if (n < 120) return {50, 6, 0, 10000};
	if (n < 240) return nlo100;
	const auto large = [](std::size_t outer, seconds lead) {
		return Refinement{
		    outer, 6, 5'000 * outer, 8000, lead,
		    2000, 48'000, 0.01,
		    8, 1000, 24'000, 0.01, 1.0
		};
	};
	if (n < 360) return large(200, seconds{0});
	if (n < 480) return large(300, seconds{5});
	return large(400, seconds{10});
}

struct ScheduledRefinement {
	Refinement method;
	TimePoint deadline;
};

inline std::vector<ScheduledRefinement> plan_refinement(std::size_t n, TimePoint start, TimePoint end) {
	if (n < 20 || start >= end) return {};
	const auto target = refinement_for(n);
	if (target.nlo100_budget == std::chrono::seconds::zero()) return {{target, end}};
	if (end - start <= target.nlo100_budget) return {{nlo100, end}};
	return {{nlo100, start + target.nlo100_budget}, {target, end}};
}

struct SAPlan {
	double budget_s = 0.; // Half the actual time left; a full schedule may finish earlier.
	std::size_t cooling = 0, hold = 0;
};

inline SAPlan plan_sa(std::size_t n, double remaining_s, double seconds_per_rotation) {
	if (!(seconds_per_rotation > 0.))
		throw std::invalid_argument("SA calibration requires a positive duration");
	const long double size = n;
	const long double full = std::round(size * size * size / 5.L);
	constexpr auto max = std::numeric_limits<std::size_t>::max();
	if (full >= static_cast<long double>(max - hold_steps))
		throw std::overflow_error("full SA schedule exceeds the rotation counter");
	SAPlan plan{std::max(0., remaining_s) / 2.};
	const auto capacity = static_cast<std::size_t>(std::min(full + hold_steps,
	    std::floor(static_cast<long double>(plan.budget_s) / seconds_per_rotation)));
	if (!capacity) return plan;
	plan.hold = std::min(hold_steps, capacity - 1);
	plan.cooling = capacity - plan.hold;
	return plan;
}

struct RefinementStage {
	Refinement method;
	std::size_t attempts = 0;
	double elapsed_s = 0., start_log10_F = 0., best_log10_F = 0.;
};

struct Run {
	std::size_t size = 0;
	bool exact_completed = false;
	std::size_t pilot = 0, cooling = 0, hold = 0;
	double pilot_loop_s = 0., sa_s = 0.;
	SAPlan plan;
	std::vector<RefinementStage> refinements;
};

struct Result {
	CompactTree tree; // Original tensor IDs, including the reductions.
	std::size_t reduced_size = 0;
	double elapsed_s = 0., cost_log10 = 0., greedy_cost_log10 = 0.;
	std::vector<Run> runs;
};

namespace detail {
inline double seconds(TimePoint start, TimePoint end) {
	return std::chrono::duration<double>(end - start).count();
}
inline TimePoint after(TimePoint start, double duration) {
	return start + std::chrono::duration_cast<Clock::duration>(std::chrono::duration<double>(duration));
}

inline void solve_exact(Agent<>& agent, TreeWindow<>& w, std::default_random_engine& rng,
                        TimePoint deadline, Run& run, bool connected) {
	ExactOptimizer exact;
	exact.connected = connected;
	exact.randomness = 0.;
	exact.deadline = deadline;
	run.exact_completed = agent.optimize(w, exact, w.window_cost(), rng);
	if (!run.exact_completed && !exact.timed_out)
		throw std::logic_error("exact search did not recover its feasible incumbent");
	agent.tree().fix_cost();
}

inline AnnealingSchedule local_schedule(std::size_t steps, double from, double to) {
	return {steps == 1 ? to : from, to, true, RotationEnergy::local,
	        steps > 1 ? std::exp(std::log(to / from) / static_cast<double>(steps - 1)) : 1.};
}

inline AnnealingResult anneal(Agent<>& agent, TreeWindow<>& w, std::default_random_engine& rng,
                              std::size_t steps, double from, double to, TimePoint deadline,
                              bool restore_best = false, bool measure = false) {
	if (!steps || Clock::now() >= deadline) return {};
	AnnealingOptimizer<> sa;
	sa.schedule = local_schedule(steps, from, to);
	sa.best_policy = restore_best ? AnnealingBestPolicy::restore : AnnealingBestPolicy::none;
	sa.stop = {steps, {}, deadline};
	sa.time_rotation_loop = measure;
	agent.optimize(w, sa, w.window_cost(), rng);
	return sa.result;
}

inline void solve_scope(Agent<>& agent, TreeWindow<>& w, std::default_random_engine& rng,
                        TimePoint deadline, Run& run) {
	run.size = w.leaves->size();
	if (run.size < 20) {
		solve_exact(agent, w, rng, deadline, run, agent.require_connected_output());
		return;
	}
	double incumbent = w.root->val.contraction_cost;
	auto best = agent.back_up(w);
	auto remember = [&](const Agent<>& current) {
		if (w.root->val.contraction_cost < incumbent) {
			incumbent = w.root->val.contraction_cost;
			best = current.back_up(w);
		}
	};
	const auto start = Clock::now();
	const auto pilot = anneal(agent, w, rng, pilot_steps, 1., 1., deadline, false, true);
	run.pilot = pilot.stats.attempted;
	run.pilot_loop_s = pilot.rotation_loop_s;
	const auto measured = Clock::now();
	if (run.pilot == pilot_steps && measured < deadline) {
		const double per_rotation = std::max(run.pilot_loop_s, std::chrono::duration<double>(Clock::duration{1}).count()) / pilot_steps;
		run.plan = plan_sa(run.size, seconds(measured, deadline), per_rotation);
		const auto sa_end = after(measured, run.plan.budget_s);
		// Reserve time for the cold stage instead of letting a slow cooling run consume it.
		const auto cool_end = after(sa_end, -static_cast<double>(run.plan.hold) * per_rotation);
		run.cooling = anneal(agent, w, rng, run.plan.cooling, 1., 0.05, cool_end).stats.attempted;
		run.hold = anneal(agent, w, rng, run.plan.hold, 0.05, 0.05, sa_end, true).stats.attempted;
	}
	remember(agent);
	const auto refine_start = Clock::now();
	run.sa_s = seconds(start, refine_start);
	auto restore_best = [&] {
		if (w.root->val.contraction_cost > incumbent)
			agent.restore(w, best);
		agent.fix_ancestors(w);
	};
	for (const auto& [policy, stage_end] : plan_refinement(run.size, refine_start, deadline)) {
		const auto stage_start = Clock::now();
		if (stage_start >= stage_end) continue;
		if (!run.refinements.empty()) restore_best();
		auto& stage = run.refinements.emplace_back();
		stage.method = policy;
		stage.start_log10_F = cost_domain::to_log(w.root->val.contraction_cost);
		auto refine = [&](auto& optimizer) {
			optimizer.stop = {{}, {}, stage_end};
			optimizer.callbacks.output = [&](const auto&, const Agent<>& current, const auto&) { remember(current); };
			agent.optimize(w, optimizer, w.window_cost(), rng);
			stage.attempts = optimizer.steps_run;
		};
		if (!policy.outer) {
			LocalOptimizer<> lo;
			lo.size = policy.local;
			lo.exact.deadline = stage_end;
			refine(lo);
		} else if (!policy.inner_sa_steps) {
			NestedOptimizer<> nlo;
			nlo.size = policy.outer;
			nlo.inner.size = policy.local;
			nlo.inner.stop = {policy.inner_lo_steps, {}, stage_end};
			refine(nlo);
		} else {
			NestedOptimizer<AnnealingLocalOptimizer<>> nlo;
			nlo.size = policy.outer;
			nlo.inner.sa.stop = {policy.inner_sa_steps, {}, stage_end};
			auto& cooling = nlo.inner.cooling.emplace();
			cooling.schedule = local_schedule(policy.inner_sa_steps, 1., 0.05);
			cooling.stop = nlo.inner.sa.stop;
			nlo.inner.lo.size = policy.local;
			nlo.inner.lo.stop = {policy.inner_lo_steps, {}, stage_end};
			if (policy.inner_lo_chunk && policy.inner_lo_max_steps) {
				nlo.inner.converged_lo = ConvergedLocalStage{
				    policy.local, policy.inner_lo_steps, policy.inner_lo_chunk,
				    policy.inner_lo_max_steps, policy.inner_lo_min_drop};
			}
			if (policy.gated_local && policy.gated_lo_chunk && policy.gated_lo_max_steps) {
				nlo.inner.gated_lo = GatedLocalStage{
				    {policy.gated_local, 0, policy.gated_lo_chunk,
				     policy.gated_lo_max_steps, policy.gated_lo_min_drop},
				    policy.gated_lo_ceiling_margin};
			}
			refine(nlo);
		}
		stage.best_log10_F = cost_domain::to_log(incumbent);
		stage.elapsed_s = seconds(stage_start, Clock::now());
	}
	restore_best();
}
} // namespace detail

// One seed, one core. Disconnected components share the same deadline, not a fresh budget each.
inline Result solve(const TensorNetwork& network, double budget_s, std::default_random_engine& rng,
                    PreprocessMode reduction = PreprocessMode::bounded, TimePoint caller_deadline = TimePoint::max()) {
	validate_budget(budget_s);
	const auto start = Clock::now(), deadline = std::min(caller_deadline, detail::after(start, budget_s));
	Tree<> tree(network);
	Agent<> agent;
	agent.work_on(tree);
	agent.build_tree(Preprocess<int>{reduction}, GreedyBuilder{1., 0.01}, rng);
	Result result;
	result.reduced_size = tree.working_lat.size();
	result.greedy_cost_log10 = cost_domain::to_log(tree.contraction_cost());
	auto whole = tree.preprocessed_window();
	if (result.reduced_size < 20) {
		// Over the entire reduced network, even outer products are admissible.
		agent.set_require_connected_output(false);
		detail::solve_scope(agent, whole, rng, deadline, result.runs.emplace_back());
	} else {
		agent.set_require_connected_output(true);
		prepare_connected_search(agent, whole, rng);
		auto scopes = tree.component_windows();
		std::vector<double> weights;
		for (const auto& w : scopes) {
			const double n = w.leaves->size();
			weights.push_back(n > 2 ? n * n : 0.);
		}
		TIMER::BudgetTimer pool(std::max(0., detail::seconds(start, deadline)));
		pool.start(start);
		const auto shares = pool.split(weights, 0.1);
		for (std::size_t i = 0; i < scopes.size(); ++i) {
			auto& w = scopes[i];
			agent.work_on(tree, w.root);
			const auto end = scopes.size() == 1 ? deadline :
			    std::min(deadline, detail::after(Clock::now(), *shares[i].budget()));
			detail::solve_scope(agent, w, rng, end, result.runs.emplace_back());
		}
	}
	tree.fix_cost();
	result.cost_log10 = cost_domain::to_log(tree.contraction_cost());
	result.tree = tree.compact_tree();
	result.elapsed_s = detail::seconds(start, Clock::now());
	return result;
}
} // namespace solver
} // namespace nestopt

#endif
