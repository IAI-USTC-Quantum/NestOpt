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
	for (auto [n, outer, local, sa, steps, lead_s] : std::vector<std::array<std::size_t,6>>{
	         {19,0,0,0,0,0}, {20,0,16,0,0,0}, {59,0,16,0,0,0}, {60,50,6,0,10000,0},
	         {119,50,6,0,10000,0}, {120,100,6,0,25000,0}, {239,100,6,0,25000,0},
	         {240,200,8,1000000,6000,0}, {359,200,8,1000000,6000,0},
	         {360,300,10,1500000,4000,40}, {479,300,10,1500000,4000,40},
	         {480,400,12,2000000,2000,80}}) {
		auto r = s::refinement_for(n);
		check(r.outer == outer && r.local == local && r.inner_sa_steps == sa && r.inner_lo_steps == steps &&
		      r.nlo100_budget == seconds(lead_s),
		      "wrong refinement tier");
		if (sa) {
			const auto schedule = s::detail::local_schedule(sa, 1., 0.05);
			check(schedule.initial_temperature == 1. && schedule.final_temperature == 0.05 &&
			      std::abs(std::pow(schedule.cooling_factor, sa-1) - 0.05) < 1e-9,
			      "inner cooling does not reach its final temperature on the last attempt");
		}
		for (auto budget : {1ms, 39999ms, 40'000ms, 40001ms, 64'000ms, 79999ms, 80'000ms, 80001ms, 128'000ms}) {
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
				check(first.method.local == 6 && first.method.inner_sa_steps == 0 &&
				      first.method.inner_lo_steps == 25000, "warm start is not NLO(100,6)");
			if (two_stages)
				check(plan.back().method.outer == outer && plan.back().method.inner_sa_steps == sa &&
				      plan.back().method.inner_lo_steps == steps, "wrong larger NLO");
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
} // namespace

int main() {
	try { policy(); small(); heuristic(); }
	catch (const std::exception& e) { std::cerr << "solver: " << e.what() << '\n'; return 1; }
}
