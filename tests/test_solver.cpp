#include "nestopt/solver.hpp"
#include <iostream>

namespace ct = nestopt;
namespace s = ct::solver;

namespace {
void check(bool ok, const char* message) {
	if (!ok) throw std::runtime_error(message);
}

void policy() {
	for (double b : {-1., 0., 0.999, std::numeric_limits<double>::infinity(),
	                 std::numeric_limits<double>::quiet_NaN()}) {
		try { s::validate_budget(b); } catch (const std::invalid_argument&) { continue; }
		throw std::runtime_error("invalid budget accepted");
	}
	s::validate_budget(1.);
	using namespace std::chrono;
	const auto start = s::TimePoint{} + seconds(17);
	check(s::plan_refinement(572, start, start).empty(), "exhausted budget scheduled a phase");
	for (auto [n, outer, local, sa, steps, lead_s, gated] : std::vector<std::array<std::size_t,7>>{
	         {19,0,0,0,0,0,0}, {20,0,16,0,0,0,0}, {59,0,16,0,0,0,0}, {60,50,6,0,10000,0,0},
	         {119,50,6,0,10000,0,0}, {120,100,6,50000,2000,0,0}, {239,100,6,50000,2000,0,0},
	         {240,200,6,1000000,8000,0,8}, {359,200,6,1000000,8000,0,8},
	         {360,300,6,1500000,8000,5,8}, {479,300,6,1500000,8000,5,8},
	         {480,400,6,2000000,8000,10,8}}) {
		auto r = s::refinement_for(n);
		check(r.outer == outer && r.local == local && r.inner_sa_steps == sa && r.inner_lo_steps == steps &&
		      r.nlo100_budget == seconds(lead_s) && r.gated_local == gated,
		      "wrong refinement tier");
		if (n >= 120) {
			check(r.inner_lo_chunk == 2000 && r.inner_lo_max_steps == 48000 &&
			      std::abs(r.inner_lo_min_drop - 0.01) < 1e-12,
			      "wrong converged LO(6) parameters");
		}
		if (gated) {
			check(r.gated_lo_chunk == 1000 && r.gated_lo_max_steps == 24000 &&
			      std::abs(r.gated_lo_min_drop - 0.01) < 1e-12 &&
			      std::abs(r.gated_lo_ceiling_margin - 1.0) < 1e-12,
			      "wrong gated LO(8) parameters");
		} else {
			check(r.gated_lo_chunk == 0 && r.gated_lo_max_steps == 0, "unexpected gated LO stage");
		}
		if (sa) {
			const auto schedule = s::detail::local_schedule(sa, 1., 0.05);
			check(schedule.initial_temperature == 1. && schedule.final_temperature == 0.05 &&
			      std::abs(std::pow(schedule.cooling_factor, sa-1) - 0.05) < 1e-9,
			      "inner cooling does not reach its final temperature on the last attempt");
		}
		for (auto budget : {1ms, 4999ms, 5'000ms, 5001ms, 9999ms, 10'000ms, 10001ms, 64'000ms}) {
			const auto end = start + budget;
			auto plan = s::plan_refinement(n, start, end);
			if (n < 20) {
				check(plan.empty(), "exact tier got heuristic phases");
				continue;
			}
			const bool two_stages = lead_s && budget > seconds(lead_s);
			check(plan.size() == (two_stages ? 2u : 1u) && plan.back().deadline == end,
			      "wrong phase count or final deadline");
			const auto& first = plan.front();
			check(first.method.outer == (lead_s ? 100 : outer) &&
			      first.deadline == (two_stages ? start + seconds(lead_s) : end), "wrong first phase");
			if (lead_s)
				check(first.method.local == 6 && first.method.inner_sa_steps == 50000 &&
				      first.method.inner_lo_steps == 2000 && first.method.inner_lo_chunk == 2000 &&
				      first.method.inner_lo_max_steps == 48000 && first.method.gated_local == 0,
				      "warm start is not NLO(100,SA+6)");
			if (two_stages)
				check(plan.back().method.outer == outer && plan.back().method.inner_sa_steps == sa &&
				      plan.back().method.inner_lo_steps == steps && plan.back().method.gated_local == gated,
				      "wrong larger NLO");
		}
	}
	// A quarter schedule would take 40 seconds, but only 30 of 60 belong to SA.
	auto short_plan = s::plan_sa(100, 60., 40./60000.);
	check(short_plan.budget_s == 30. && short_plan.cooling >= 34999 && short_plan.cooling <= 35000 &&
	      short_plan.hold == 10000, "quarter-length floor returned");
	auto full = s::plan_sa(100, 1000., .001);
	check(full.cooling == 200000 && full.hold == 10000, "full schedule cap missing");
	auto tiny = s::plan_sa(100, .25, .001);
	check(tiny.cooling == 1 && tiny.hold + tiny.cooling <= 125, "cold hold overflowed its budget");
}

void replay(const ct::TensorNetwork& net, const s::Result& r) {
	ct::Tree<> restored(net);
	restored.load_tree(r.tree);
	restored.fix_cost();
	restored.validate();
	check(r.tree.contractions.size() == net.node_count()-1, "original leaves missing");
	check(std::abs(ct::cost_domain::to_log(restored.contraction_cost()) - r.cost_log10) < 1e-8,
	      "reported cost does not replay");
}

void small() {
	std::default_random_engine rng(92);
	ct::TensorNetwork net;
	net.bond_dimensions = {2, 2, 100};
	net.node_indices = {{0}, {1}, {0,1,2}};
	// The optimal first contraction is the outer product of the two vectors.
	auto exact = s::solve(net, 1., rng, ct::PreprocessMode::none);
	check(exact.runs.size() == 1 && exact.runs[0].exact_completed && exact.runs[0].pilot == 0, "wrong exact route");
	check(std::abs(exact.cost_log10 - std::log10(404.)) < 1e-8, "exact solve omitted an outer product");
	replay(net, exact);
	auto reduced = s::solve(net, 1., rng);
	check(reduced.reduced_size < 3 && reduced.runs[0].exact_completed, "reduction not applied");
	replay(net, reduced);
	ct::Tree<> tree(net);
	ct::Agent<> agent;
	agent.work_on(tree);
	agent.set_require_connected_output(false);
	agent.build_tree(ct::NonPreprocess{}, ct::GreedyBuilder{}, rng);
	auto scope = tree.preprocessed_window();
	const auto before = tree.compact_tree().contractions;
	s::Run run;
	s::detail::solve_exact(agent, scope, rng, s::Clock::now(), run, false);
	check(!run.exact_completed && tree.compact_tree().contractions == before, "timeout claimed exact or lost incumbent");
}

void heuristic() {
	ct::TensorNetwork net;
	net.node_indices.resize(24);
	for (int i=0; i<24; ++i) {
		net.bond_dimensions.push_back(2);
		net.node_indices[i] = {(i+23)%24, i};
	}
	std::default_random_engine rng(42);
	auto r = s::solve(net, 1., rng, ct::PreprocessMode::none);
	const auto& run = r.runs.at(0);
	check(run.pilot == 1000 && run.pilot_loop_s > 0. && run.cooling == 2765 && run.hold == 10000,
	      "SA pilot, full cooling schedule, or cold finish is incorrect");
	check(run.refinements.size() == 1 && run.refinements.front().method.local == 16 &&
	      run.refinements.front().attempts != 0 && r.cost_log10 <= r.greedy_cost_log10 + 1e-9 &&
	      std::abs(run.refinements.front().best_log10_F - r.cost_log10) < 1e-8,
	      "refinement or incumbent missing");
	replay(net, r);
	auto expired = s::solve(net, 1., rng, ct::PreprocessMode::none, s::Clock::now());
	check(expired.runs.at(0).pilot == 0 && expired.runs[0].refinements.empty(),
	      "a 1 s request restarted the clock after its caller deadline");
	replay(net, expired);
}

void converged_and_gated_lo() {
	// Verify outer acceptance ceiling calculation in both LINEAR and LOG cost domains.
	const double scope = ct::cost_domain::cost_from_log(37.0);
	const double win = ct::cost_domain::cost_from_log(35.0);
	const double zero_ceil = ct::detail::acceptance_ceiling_log10(win, scope, 0.0);
	check(std::abs(zero_ceil - 35.0) < 1e-9, "zero randomness ceiling should equal window log10 cost");
	const double expected_ceil = std::log10(std::pow(10., 35.0) + std::pow(10., 37.0) * (std::pow(10., 0.01) - 1.));
	const double got_ceil = ct::detail::acceptance_ceiling_log10(win, scope, 0.01);
	check(std::abs(got_ceil - expected_ceil) < 1e-4, "acceptance ceiling log10 mismatch");

	// Build a 12x12 2D grid (144 tensors, triggers nlo100 SA+LO(6) tier in solve() and tests gating directly).
	ct::TensorNetwork grid;
	const int L = 12;
	grid.node_indices.resize(L * L);
	int edge = 0;
	for (int r = 0; r < L; ++r) {
		for (int c = 0; c < L; ++c) {
			if (c + 1 < L) {
				grid.bond_dimensions.push_back(2);
				grid.node_indices[r * L + c].push_back(edge);
				grid.node_indices[r * L + c + 1].push_back(edge);
				++edge;
			}
			if (r + 1 < L) {
				grid.bond_dimensions.push_back(2);
				grid.node_indices[r * L + c].push_back(edge);
				grid.node_indices[(r + 1) * L + c].push_back(edge);
				++edge;
			}
		}
	}

	std::default_random_engine rng(1234);
	ct::Tree<> tree(grid);
	ct::Agent<> agent;
	agent.work_on(tree);
	agent.set_require_connected_output(true);
	agent.build_tree(ct::NonPreprocess{}, ct::GreedyBuilder{1., 0.01}, rng);
	auto w = tree.preprocessed_window();

	// 1. Tight ceiling far below window cost -> gated LO(8) must be skipped, converged LO(6) must stop early before cap.
	{
		ct::AnnealingLocalOptimizer<> opt;
		opt.sa.stop = {200, {}};
		auto& cool = opt.cooling.emplace();
		cool.schedule = s::detail::local_schedule(200, 1., 0.05);
		cool.stop = {200, {}};
		opt.converged_lo = ct::ConvergedLocalStage{6, 200, 100, 5000, 0.01};
		opt.gated_lo = ct::GatedLocalStage{{8, 0, 50, 500, 0.01}, 1.0};
		opt.set_acceptance_ceiling(-100.0);
		agent.optimize(w, opt, w.window_cost(), rng);
		check(opt.converged_lo_steps_run >= 200 && opt.converged_lo_steps_run < 5000,
		      "converged LO(6) did not early-stop before hard cap");
		check(!opt.gated_lo_ran && opt.gated_lo_steps_run == 0,
		      "gated LO(8) ran despite being far above acceptance ceiling");
	}

	// 2. Generous ceiling above window cost -> gated LO(8) must trigger and stop before its cap.
	{
		ct::AnnealingLocalOptimizer<> opt;
		opt.sa.stop = {200, {}};
		opt.converged_lo = ct::ConvergedLocalStage{6, 200, 100, 5000, 0.01};
		opt.gated_lo = ct::GatedLocalStage{{8, 0, 50, 500, 0.01}, 1.0};
		opt.set_acceptance_ceiling(100.0);
		agent.optimize(w, opt, w.window_cost(), rng);
		check(opt.gated_lo_ran && opt.gated_lo_steps_run >= 50 && opt.gated_lo_steps_run <= 500,
		      "gated LO(8) did not run when within ceiling margin");
	}

	// 3. NestedOptimizer forwards acceptance ceiling and clears it afterward.
	{
		ct::NestedOptimizer<ct::AnnealingLocalOptimizer<>> nlo;
		nlo.size = 40;
		nlo.trial_count = 1;
		nlo.stop = {2, {}};
		nlo.inner.sa.stop = {100, {}};
		nlo.inner.converged_lo = ct::ConvergedLocalStage{6, 100, 50, 500, 0.01};
		nlo.inner.gated_lo = ct::GatedLocalStage{{8, 0, 20, 100, 0.01}, 1.0};
		agent.optimize(w, nlo, w.window_cost(), rng);
		check(nlo.steps_run == 2 && !nlo.inner.acceptance_ceiling_log10.has_value(),
		      "NestedOptimizer did not run or failed to clear acceptance ceiling");
	}

	// 4. End-to-end solver::solve() on n = 144 exercises the new NLO(100, SA+6) tier cleanly.
	auto solved = s::solve(grid, 1., rng, ct::PreprocessMode::none);
	check(solved.runs.size() == 1 && solved.runs[0].size == 144, "unexpected run count or size");
	check(!solved.runs[0].refinements.empty(), "expected nlo100 refinement stage");
	const auto& st = solved.runs[0].refinements.front();
	check(st.method.outer == 100 && st.method.inner_sa_steps == 50000 && st.method.inner_lo_steps == 2000 &&
	      st.method.gated_local == 0,
	      "n=144 did not dispatch to NLO(100,SA+6)");
	replay(grid, solved);
}
} // namespace

int main() {
	try { policy(); small(); heuristic(); converged_and_gated_lo(); }
	catch (const std::exception& e) { std::cerr << "solver: " << e.what() << '\n'; return 1; }
}
