#include "nestopt/reference_optimizer/nested.hpp"
#include "nestopt/builders/path.hpp"
#include "tree_test_support.hpp"

#include <iostream>

namespace ct = nestopt;

namespace {

void require(bool condition, const char* message) {
	if (!condition)
		throw std::runtime_error(message);
}

struct NoOp : ct::CountedOptimizer {
	bool run(ct::Agent<>&, double, std::default_random_engine&) { return false; }
};

// On the 2--16 chain, the two connected orders cost 48 and 34 respectively.
struct ChainBuilder {
	bool rejected = true;
	template <typename Net, typename Absorb, typename Contract>
	auto run(Net& lat, Absorb&& absorb, Contract&& contract, std::default_random_engine&) {
		int first = -1, middle = -1, last = -1;
		for (const auto& [key, node] : lat) {
			const auto& indices = node.val->val.flat_inds;
			if (indices.size() == 2)
				middle = key;
			else if (indices.front() == (rejected ? 0 : 1))
				first = key;
			else
				last = key;
		}
		require(first >= 0 && middle >= 0 && last >= 0, "test chain was not preserved");
		lat.absorb(first, middle, absorb, contract);
		lat.absorb(first, last, absorb, contract);
		return lat[first].val;
	}
};

void check_budget(bool rejected, std::size_t limit, bool expired = false) {
	ct::TensorNetwork tn;
	tn.bond_dimensions = {2, 16};
	tn.node_indices = {{0}, {0, 1}, {1}};
	TestTree<ct::TensorNetwork> tree(tn);
	std::default_random_engine rand(17);
	tree.agent.build_tree(ct::NonPreprocess{}, ct::PathBuilder<int>({2, 1, 0}), rand);
	auto window = tree.global_window();
	const auto original = tree.agent.compact_tree().contractions;
	ct::NestedOptimizer<NoOp, ChainBuilder> optimizer;
	optimizer.size = 3;
	optimizer.trial_count = 5;
	optimizer.accept_randomness = 0.;
	optimizer.builder.rejected = rejected;
	optimizer.stop = {limit, expired ? std::optional<double>(0.) : std::nullopt};
	const std::size_t expected = expired ? 0 : limit;
	for (int repeat = 0; repeat < 2; ++repeat) {
		std::size_t updates = 0, starts = 0, finishes = 0, saves = 0;
		optimizer.callbacks.output = [&](const auto& p, const auto& current, const auto&) {
			if (p.event == ct::OptimizerEvent::start) {
				++starts;
				require(p.step == 0 && p.window == 0 && p.trial == 0, "NLO start counts were not reset");
			} else if (p.event == ct::OptimizerEvent::update) {
				require(p.step == ++updates && p.step <= expected, "NLO skipped or exceeded the attempt budget");
				require(p.accepted != rejected, "test candidate acceptance changed");
				require(p.window == (rejected ? (updates - 1) / 5 + 1 : updates), "window count is wrong");
				require(p.trial == (rejected ? (updates - 1) % 5 + 1 : 1), "within-window trial count is wrong");
			} else {
				++finishes;
				require(p.step == expected, "finish did not report the final attempt count");
			}
			require(std::abs(ct::cost_domain::to_log(current.tree_cost()) - std::log10(34.)) < 3e-7,
			        "rejected candidate was not restored");
		};
		optimizer.callbacks.save = [&](const auto& p, const auto&, const auto&) {
			require(p.step <= expected, "save callback exceeded the attempt budget");
			++saves;
		};
		tree.agent.optimize(window, optimizer, window.window_cost(), rand);
		require(optimizer.steps_run == expected && optimizer.attempts == expected && updates == expected,
		        "NLO steps and candidate attempts differ");
		require(optimizer.windows_run == (rejected ? (expected + 4) / 5 : expected), "incorrect final window count");
		require(optimizer.accepted_count == (rejected ? 0 : expected), "incorrect accepted count");
		require(starts == 1 && finishes == 1 && saves == expected + 2, "NLO callback counts differ");
		require(tree.agent.compact_tree().contractions == original, "test tree changed");
		tree.validate();
	}
}

} // namespace

int main() {
	try {
		for (bool rejected : {false, true})
			for (std::size_t limit : {0, 1, 2, 5, 7})
				check_budget(rejected, limit);
		check_budget(true, 1000, true);
		std::cout << "Nested candidate-attempt tests passed.\n";
	} catch (const std::exception& error) {
		std::cerr << "nested: " << error.what() << '\n';
		return 1;
	}
}
