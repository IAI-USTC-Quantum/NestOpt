#include "nestopt/reference_optimizer/slice_annealing.hpp"

#include <iostream>
#include <set>

namespace ct = nestopt;
namespace {

void check(bool ok, const char* reason) {
	if (!ok) throw std::runtime_error(reason);
}
void near(double a, double b) {
	check(std::abs(a - b) < 3e-6, "total FLOPs disagree with explicit fixed slicing");
}
template<class F> void invalid(F f) {
	try { f(); } catch (const std::invalid_argument&) { return; }
	throw std::runtime_error("expected invalid configuration to be rejected");
}
double rebuild(const ct::TensorNetwork& tn, const ct::CompactTree& snapshot) {
	ct::Tree<> tree(tn);
	tree.load_tree(snapshot);
	double total = ct::cost_domain::to_log(tree.contraction_cost());
	for (const auto& cut : snapshot.slices) total += cut.log_dimension;
	return total;
}
std::set<int> cuts(const ct::CompactTree& snapshot) {
	std::set<int> result;
	for (const auto& cut : snapshot.slices) result.insert(cut.edge);
	return result;
}

void check_swap() {
	const ct::TensorNetwork tn{ct::TensorNetwork::Scale::linear, {7, 2, 1}, {}, {{0, 2}, {0, 1}, {1, 2}}};
	const ct::CompactTree order{{{0, 1}, {0, 2}}, {}};
	ct::slice_sa::State state(tn, order, {1});
	const auto before = state.snapshot();
	// Cutting D=7 instead of D=2 reduces per-task work from 8 to 4 but raises total FLOPs.
	const double delta = std::log10(28. / 16.);
	const auto no = state.try_exchange(0, 0, 0.9 * delta);
	near(no.before, std::log10(16.));
	near(no.proposed, std::log10(28.));
	check(!no.accepted && state.log_total_cost() == no.before && before.contractions == state.snapshot().contractions &&
	      cuts(state.snapshot()) == cuts(before), "rejection must leave tree, cuts and cost unchanged");
	const auto yes = state.try_exchange(0, 0, 1.1 * delta);
	check(yes.accepted && cuts(state.snapshot()) == std::set<int>{0}, "uphill Metropolis acceptance");
	near(state.log_total_cost(), rebuild(tn, state.snapshot()));
	check(state.try_exchange(0, 1, 0.).accepted, "downhill cut must be accepted at zero temperature");
	invalid([&] { state.try_exchange(0, 2, 100.); });
	invalid([&] { state.try_exchange(0, 1, 100.); });
	check(!state.attempt(0, false, 100.).proposed, "intrinsic D=1 must not connect a rotation");
	check(state.attempt(0, true, 100.).accepted, "a temporarily sliced physical bridge must still connect a rotation");
	auto proposed = state.snapshot();
	proposed.slices[0] = {0, std::log10(7.)};
	near(state.try_exchange(0, 0, 100.).proposed, rebuild(tn, proposed));
	near(state.log_total_cost(), rebuild(tn, state.snapshot()));
}

void check_schedule() {
	const ct::TensorNetwork tn{ct::TensorNetwork::Scale::linear, {3, 5, 2, 4, 7, 2, 1, 3, 5}, {},
	    {{0, 2, 6, 7}, {0, 1, 4, 7}, {1, 2, 3}, {3, 4, 5}, {5, 6, 8}}};
	const ct::CompactTree order{{{0, 1}, {0, 2}, {0, 3}, {0, 4}}, {}};
	ct::SliceAnnealingOptimizer optimizer;
	optimizer.num_slices = 3;
	optimizer.rounds = 40;
	optimizer.rotations_per_round = 7;
	optimizer.initial_temperature = 2.;
	optimizer.final_temperature = 0.02;
	std::vector<ct::SliceAnnealingRound> log;
	optimizer.on_round = [&](const auto& r) { log.push_back(r); };
	std::mt19937 rng(25);
	const auto result = optimizer.run(tn, order.contractions, rng);
	check(result.initial_cuts.size() == 3 && log.size() == 40 && result.rotations.attempted == 280 &&
	      result.swap_attempts == 40, "wrong initial cut count or move counts");
	std::set<int> mask(result.initial_cuts.begin(), result.initial_cuts.end());
	check(mask.size() == 3 && !mask.contains(6), "initial cuts must be distinct and non-unit");
	auto initial = order;
	for (int id : mask) initial.slices.push_back({id, std::log10(tn.bond_dimensions[id])});
	near(result.initial_log10, rebuild(tn, initial));
	double best = result.initial_log10;
	std::size_t accepted = 0;
	for (std::size_t i = 0; i < log.size(); ++i) {
		const auto& r = log[i];
		check(r.round == i + 1 && r.rotations.attempted == 7, "one rotation batch per round");
		check(mask.contains(r.exchange.released) && !mask.contains(r.exchange.sliced) && r.exchange.sliced != 6,
		      "an exchange must sample one old and one previously uncut edge");
		if (r.exchange.accepted) {
			mask.erase(r.exchange.released);
			mask.insert(r.exchange.sliced);
			++accepted;
		}
		near(r.current_log10, r.exchange.accepted ? r.exchange.proposed : r.exchange.before);
		check(mask.size() == 3 && r.best_log10 <= best && r.best_log10 <= r.current_log10 &&
		      r.best_log10 <= r.exchange.before && r.best_attempt <= (i + 1) * 8, "inconsistent round best");
		best = r.best_log10;
	}
	check(accepted == result.swap_accepted && cuts(result.final_tree) == mask && cuts(result.best_tree).size() == 3,
	      "stored cuts must belong to their stored tree");
	check(log.front().temperature == 2. && log.back().temperature == 0.02, "cooling endpoints");
	near(result.best_log10, rebuild(tn, result.best_tree));
	near(result.final_log10, rebuild(tn, result.final_tree));
	optimizer.on_round = {};
	rng.seed(25);
	const auto repeat = optimizer.run(tn, order.contractions, rng);
	check(repeat.initial_cuts == result.initial_cuts && repeat.best_log10 == result.best_log10 &&
	      repeat.best_tree.contractions == result.best_tree.contractions && cuts(repeat.best_tree) == cuts(result.best_tree),
	      "repeated seed must replay the same joint trajectory");

	// Check that the recorder can retain an intermediate rotation, even when both
	// ends of the batch have lost it by the time the first cut proposal is logged.
	bool found = false;
	optimizer.rounds = 1;
	optimizer.rotations_per_round = 100;
	optimizer.initial_temperature = optimizer.final_temperature = 3.;
	ct::SliceAnnealingRound last{};
	optimizer.on_round = [&](const auto& r) { last = r; };
	for (unsigned seed = 1; seed <= 64 && !found; ++seed) {
		rng.seed(seed);
		const auto run = optimizer.run(tn, order.contractions, rng);
		found = run.best_log10 + 1.e-5 < std::min({run.initial_log10, last.exchange.before, run.final_log10});
		if (found) {
			check(run.best_attempt > 0 && run.best_attempt < 100, "best time must be inside the rotation batch");
			near(run.best_log10, rebuild(tn, run.best_tree));
		}
	}
	check(found, "best state inside a rotation batch was not retained");
	optimizer.num_slices = 8;
	invalid([&] { optimizer.run(tn, order.contractions, rng); });
	optimizer.num_slices = 0;
	invalid([&] { optimizer.run(tn, order.contractions, rng); });
}
} // namespace

int main() {
	try {
		check_swap();
		check_schedule();
	} catch (const std::exception& e) {
		std::cerr << e.what() << '\n';
		return 1;
	}
}
