#include "nestopt/reference_optimizer/annealing.hpp"
#include "nestopt/reference_optimizer/nested.hpp"

#include <iostream>

namespace ct = nestopt;

namespace {

// A(8,2)-B(8,2)-C(2), with one open leg of dimension 2 on A.
// BC first costs 32 FLOPs and produces size 8; AB first costs 36 and produces size 4.
struct Fixture {
	ct::TensorNetwork network;
	ct::Tree<> tree;
	ct::Agent<> agent;
	std::default_random_engine rng{3};

	static ct::TensorNetwork chain() {
		ct::TensorNetwork net;
		net.bond_dimensions = {8, 2, 2};
		net.node_indices = {{0, 2}, {0, 1}, {1}};
		return net;
	}
	explicit Fixture(bool bc_first) : network(chain()), tree(network) {
		ct::CompactTree order;
		if (bc_first) order.contractions = {{1, 2}, {0, 1}};
		else order.contractions = {{0, 1}, {0, 2}};
		tree.load_tree(order);
		agent.work_on(tree);
	}
};

void require(bool test, const char* message) {
	if (!test) throw std::runtime_error(message);
}

template <class Optimizer>
void check_result(Optimizer& optimizer, bool bc_first, int expected_over, int expected_flops) {
	Fixture f(bc_first);
	auto w = f.tree.global_window();
	const ct::Squeeze objective(2., 3.);
	f.agent.optimize(w, optimizer, w.window_cost(), f.rng);
	require(objective.score(*w.internal_nodes) == expected_over, "wrong number of over-target intermediates");
	require(std::abs(ct::cost_domain::to_log(f.tree.contraction_cost()) - std::log10(expected_flops)) < 1e-6,
	        "physical FLOP cache or chosen topology is wrong");
	f.tree.validate();
}

void run() {
	const ct::Squeeze goal(2., 3.);
	ct::LocalOptimizer lo;
	lo.size = 3;
	lo.stop.max_steps = 1;
	lo.exact.randomness = 0.;
	check_result(lo, false, 1, 32); // Legacy FLOP optimization.
	lo.exact.squeeze = goal;
	check_result(lo, true, 0, 36);
	ct::AnnealingOptimizer sa;
	sa.squeeze = goal;
	sa.best_policy = ct::AnnealingBestPolicy::restore;
	sa.schedule.initial_temperature = sa.schedule.final_temperature = 0.;
	sa.stop.max_steps = 50;
	check_result(sa, true, 0, 36);
	require(sa.result.best_step > 0, "SA best should follow width even when FLOPs increase");
	ct::NestedOptimizer nlo;
	nlo.size = nlo.inner.size = 3;
	nlo.stop.max_steps = nlo.inner.stop.max_steps = 1;
	nlo.squeeze = nlo.inner.exact.squeeze = goal;
	check_result(nlo, true, 0, 36);
	require(nlo.accepted_count == 1, "NLO rejected the width improvement");
	// A very high SA temperature must not cross the hard ceiling from a feasible start.
	sa.squeeze.emplace(2., 2.);
	sa.schedule.initial_temperature = sa.schedule.final_temperature = 1e6;
	sa.best_policy = ct::AnnealingBestPolicy::none;
	check_result(sa, false, 0, 36);
	require(sa.result.stats.proposed && !sa.result.stats.accepted, "SA admitted an over-ceiling rotation");
}

} // namespace

int main() {
	try { run(); }
	catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
}
