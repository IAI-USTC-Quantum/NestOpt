#include "../source/run_common.hpp"
#include "nestopt/builders/path.hpp"
#include "tree_test_support.hpp"

#include <sstream>

namespace ct = nestopt;

namespace {

void require(bool condition, const char* message) {
	if (!condition)
		throw std::runtime_error(message);
}

void test_seed_initialization() {
	std::size_t first_choices = 0;
	for (int seed = 1; seed <= 4096; ++seed) {
		auto rng = example::make_random_engine(seed);
		auto repeat = example::make_random_engine(seed);
		require(rng == repeat, "same user seed changed the random stream");
		first_choices += std::uniform_int_distribution<int>(0, 1)(rng);
	}
	require(first_choices > 1800 && first_choices < 2300,
	        "adjacent seeds have correlated first binary choices");
}

void test_restarts(int restarts) {
	ct::TensorNetwork network;
	network.bond_dimensions = {2, 16};
	network.node_indices = {{0}, {0, 1}, {1}};
	TestTree<ct::TensorNetwork> tree(network);
	tree.agent.set_require_connected_output(false);
	std::default_random_engine rand(4);
	tree.agent.build_tree(ct::NonPreprocess{}, ct::PathBuilder<int>({0, 1, 2}), rand);
	auto window = tree.global_window();
	const auto initial = tree.agent.compact_tree().contractions;
	auto expected_path = initial;
	auto expected_rand = rand;
	std::ostringstream summary;
	std::size_t calls = 0;
	const std::vector<std::vector<int>> orders{{0, 1, 2}, {1, 2, 0}, {0, 2, 1}, {2, 1, 0}};
	const std::vector<double> costs{48, 34, 64, 34};
	const auto best_run = example::run_restarts(tree.agent, window, restarts, summary, [&](std::size_t run) {
		require(run == calls++, "incorrect restart numbering");
		require(tree.agent.compact_tree().contractions == initial, "restart did not restore the initial tree");
		require(rand() == expected_rand(), "restart changed the random stream");
		TestOptimizer search{[&](auto& agent) {
			agent.rebuild_window(ct::PathBuilder<int>(orders[run]), rand);
			agent.fix_cost();
		}};
		tree.agent.optimize(window, search, window.window_cost(), rand);
		require(std::abs(ct::cost_domain::to_log(tree.agent.tree_cost()) - std::log10(costs[run])) < 3e-7,
		        "test search produced an unexpected cost");
		if (run == 1)
			expected_path = tree.agent.compact_tree().contractions;
	});
	require(calls == static_cast<std::size_t>(restarts) + 1, "incorrect number of complete searches");
	require(best_run == (restarts == 0 ? 0 : 1), "restart selection did not retain the first best result");
	require(tree.agent.compact_tree().contractions == expected_path, "final tree is not the selected best result");
	tree.validate();
	std::istringstream rows(summary.str());
	std::string header;
	std::getline(rows, header);
	require(header == "run\tinitial_cost_log10\tfinal_cost_log10\tbest_cost_log10\tbest_run\telapsed_s\ttotal_elapsed_s",
	        "incorrect restart summary columns");
	double previous_elapsed = 0.;
	for (std::size_t expected = 0; expected < calls; ++expected) {
		std::size_t run, selected;
		double initial_cost, final_cost, best_cost, elapsed, total_elapsed;
		require(static_cast<bool>(rows >> run >> initial_cost >> final_cost >> best_cost >> selected >> elapsed >> total_elapsed),
		        "missing restart summary row");
		require(run == expected && selected == (run == 0 ? 0 : 1), "incorrect summary run selection");
		require(std::abs(initial_cost - std::log10(48.)) < 3e-7 &&
		            std::abs(final_cost - std::log10(costs[run])) < 3e-7 &&
		            std::abs(best_cost - std::log10(run == 0 ? 48. : 34.)) < 3e-7,
		        "incorrect restart summary cost");
		require(elapsed >= 0. && total_elapsed >= elapsed && total_elapsed >= previous_elapsed,
		        "restart timing lost earlier runs");
		previous_elapsed = total_elapsed;
	}
	std::size_t extra;
	require(!(rows >> extra), "unexpected extra restart row");
	bool threw = false;
	try {
		test_seed_initialization();
		example::run_restarts(tree.agent, window, -1, summary, [](std::size_t) {
			throw std::runtime_error("negative restart count invoked the search");
		});
	} catch (const std::invalid_argument&) {
		threw = true;
	}
	require(threw, "negative restart count accepted");
}

} // namespace

int main() {
	try {
		for (int restarts : {0, 2, 3})
			test_restarts(restarts);
		std::cout << "Program-level restart tests passed.\n";
	} catch (const std::exception& error) {
		std::cerr << "restarts: " << error.what() << '\n';
		return 1;
	}
}
