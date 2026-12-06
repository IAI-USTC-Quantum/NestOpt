#include "nestopt/reference_optimizer/nested.hpp"
#include <iostream>
#include <source_location>

namespace ct = nestopt;

namespace {
void check(bool x, std::source_location loc = std::source_location::current()) {
	if (!x) throw std::runtime_error("joint-cost regression at line " + std::to_string(loc.line()));
}
bool near(double native, double expected) {
	return std::abs(ct::cost_domain::to_log(native)-std::log10(expected)) < 1e-6;
}

void chain(double alpha, bool nested, bool start_bc) {
	ct::TensorNetwork net;
	net.bond_dimensions = {8, 2, 2};
	net.node_indices = {{0,2}, {0,1}, {1}};
	ct::CompactTree order;
	if (start_bc) order.contractions = {{1,2},{0,1}};
	else order.contractions = {{0,1},{0,2}};
	ct::Tree tree(net);
	tree.load_tree(order);
	ct::Agent agent;
	agent.work_on(tree);
	auto scope = tree.global_window();
	std::default_random_engine rng(9);
	const ct::AllPermuteCost goal(alpha);
	if (nested) {
		ct::NestedOptimizer nlo;
		nlo.size = nlo.inner.size = 3;
		nlo.stop.max_steps = nlo.inner.stop.max_steps = 1;
		nlo.accept_randomness = nlo.inner.exact.randomness = 0.;
		nlo.transfer = nlo.inner.exact.transfer = goal;
		agent.optimize(scope, nlo, scope.window_cost(), rng);
		check(nlo.accepted_count == 1);
	} else {
		ct::LocalOptimizer lo;
		lo.size = 3;
		lo.stop.max_steps = 1;
		lo.exact.randomness = 0.;
		lo.exact.transfer = goal;
		agent.optimize(scope, lo, scope.window_cost(), rng);
	}
	// BC: F=32, Q=3*(16+16+2)+4*8+2=136; AB: F=36, Q=120.
	const bool bc = alpha < .25;
	check(near(tree.contraction_cost(), bc ? 32. : 36.));
	check(near(goal.score(*scope.internal_nodes), bc ? 32.+alpha*136. : 36.+alpha*120.));
	tree.validate();
}

void splits() {
	// Exercise cached splits (not only pairs/triples), with and without a cap.
	const ct::AllPermuteCost goal(2.);
	std::vector<double> w(16, ct::cost_domain::weight_identity());
	auto weight=[](double n) { return ct::cost_domain::weight_from_log(std::log10(n)); };
	for (int i = 0; i < 4; ++i) w[5*i] = weight(6.);
	for (int i = 0; i < 3; ++i) w[4*i+i+1] = w[4*(i+1)+i] = weight(i==1 ? 3. : 2.);
	for (bool connected : {false,true}) {
		ct::breadth_first_workspace state; std::default_random_engine rng(7);
		ct::run_breadth_first(w, 4, connected, -1., 0., rng, state, goal);
		auto brute = [&](auto&& rec, int mask) -> double {
			if (!(mask & (mask-1))) return 0.;
			double best = 1e80;
			for (int a=(mask-1)&mask; a; a=(a-1)&mask) {
				const int b=mask^a;
				if (a>b || (connected && !(state.neighbor[a]&b))) continue;
				auto size = [&](int m) { return std::pow(10.,ct::cost_domain::weight_score_to_log(state.weight_rec[m])); };
				const auto x=size(a),y=size(b),z=size(mask);
				best=std::min(best,rec(rec,a)+rec(rec,b)+std::sqrt(x*y*z)+2.*(3.*(x+y)+z));
			}
			return best;
		};
		const auto best=brute(brute,15);
		check(state.calculated[15] && near(state.cost_total_rec[15],best));
		ct::run_breadth_first(w,4,connected,ct::cost_domain::cost_from_log(std::log10(best)),0.,rng,state,goal);
		check(state.calculated[15] && near(state.cost_total_rec[15],best));
	}
}
}

int main() {
	try {
		for (bool nested : {true,false})
			for (double alpha : {0.,.1,1.}) chain(alpha,nested,alpha>.25);
		splits();
	} catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
}
