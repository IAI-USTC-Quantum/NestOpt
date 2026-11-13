#include "nestopt/comparison_optimizer/cotengra_annealing.hpp"
#include "nestopt/comparison_optimizer/cotengra_forest.hpp"
#include "nestopt/builders/path.hpp"
#include "tree_test_support.hpp"

#include <iostream>
#include <numeric>

namespace ct = nestopt;

namespace {

void require(bool value, const char* message) {
	if (!value) throw std::runtime_error(message);
}

ct::TensorNetwork network(int count) {
	ct::TensorNetwork tn;
	tn.node_indices.resize(count);
	for (int i = 0; i < count; ++i)
		for (int j = i + 1; j < count; ++j)
			if (j == i + 1 || (i + j) % 3 == 0) {
				const int bond = tn.bond_dimensions.size();
				tn.bond_dimensions.push_back(2 + (i + j) % 4);
				tn.node_indices[i].push_back(bond);
				tn.node_indices[j].push_back(bond);
			}
	const int dangling = tn.bond_dimensions.size();
	tn.bond_dimensions.push_back(3);
	tn.node_indices[0].push_back(dangling);
	return tn;
}

void build(TestTree<ct::TensorNetwork>& tree, int count, bool connected = true) {
	tree.agent.set_require_connected_output(connected);
	std::vector<int> order(count);
	std::iota(order.begin(), order.end(), 0);
	std::default_random_engine rng(1);
	tree.agent.build_tree(ct::NonPreprocess{}, ct::PathBuilder<int>(order), rng);
}

struct Value { std::vector<int> indices; long double cost; };

Value check_cost(const ct::TreeNode* node, const ct::TensorNetwork& tn) {
	if (node->is_leaf()) return {tn.node_indices.at(node->val.tensor_id), 0.};
	auto left = check_cost(node->left_child, tn), right = check_cost(node->right_child, tn);
	std::sort(left.indices.begin(), left.indices.end());
	std::sort(right.indices.begin(), right.indices.end());
	std::vector<int> involved, output;
	std::set_union(left.indices.begin(), left.indices.end(), right.indices.begin(), right.indices.end(), std::back_inserter(involved));
	std::set_symmetric_difference(left.indices.begin(), left.indices.end(), right.indices.begin(), right.indices.end(), std::back_inserter(output));
	long double local = 1.;
	for (int bond : involved) local *= tn.bond_dimensions[bond];
	const auto total = local + left.cost + right.cost;
	require(node->val.flat_inds == output, "incorrect tensor indices");
	require(std::abs(ct::cost_domain::to_log(node->val.this_cost) - std::log10(local)) < 1e-7, "incorrect local cost");
	require(std::abs(ct::cost_domain::to_log(node->val.contraction_cost) - std::log10(total)) < 1e-7, "incorrect aggregate cost");
	return {output, total};
}

ct::TensorNetwork chain() {
	ct::TensorNetwork tn;
	tn.bond_dimensions = {2, 16};
	tn.node_indices = {{0}, {0, 1}, {1}};
	return tn;
}

void test_sa() {
	const auto tn = chain();
	bool saw_uphill_final = false;
	for (int seed = 1; seed <= 12; ++seed) {
		TestTree<ct::TensorNetwork> tree(tn);
		build(tree, 3, false);
		auto window = tree.global_window();
		ct::CotengraAnnealingOptimizer sa;
		sa.schedule = {2., 2., 1, 1};
		std::size_t updates = 0;
		sa.callbacks.output = [&](const auto& p, const auto&, const auto& id) {
			require(id.empty(), "standalone SA has a forest identifier");
			check_cost(tree.tree, tn);
			if (p.event != ct::OptimizerEvent::update || p.temperature_finished) return;
			++updates;
			const double uphill = std::log2(64. / 48.), downhill = std::log2(34. / 48.);
			require(std::abs(p.local_delta - uphill) < 1e-7 || std::abs(p.local_delta - downhill) < 1e-7,
			        "SA did not use the two-contraction log2 energy");
		};
		std::default_random_engine rng(seed);
		tree.agent.optimize(window, sa, window.window_cost(), rng);
		require(updates == 1 && sa.result.stats.attempted == 1 && sa.result.sweeps == 1 && sa.result.temperatures == 1,
		        "incorrect one-sweep SA counts");
		require(tree.agent.tree_cost() == sa.result.final_cost, "SA did not return its last state");
		saw_uphill_final |= sa.result.final_cost > sa.result.best_cost;
		tree.validate();
	}
	require(saw_uphill_final, "SA unexpectedly restored the historical best");
	ct::CotengraAnnealingSchedule schedule{2., 0.02, 1, 1};
	require(std::abs(schedule.temperature(0) - 0.2) < 1e-12, "one-temperature schedule is not the geometric midpoint");
	TestTree<ct::TensorNetwork> tree(tn);
	build(tree, 3, false);
	auto window = tree.global_window();
	ct::CotengraAnnealingOptimizer sa;
	sa.schedule = {2., 0.02, 3, 7};
	std::default_random_engine rng(8);
	tree.agent.optimize(window, sa, window.window_cost(), rng);
	require(sa.result.stats.attempted == 21 && sa.result.sweeps == 21 && sa.result.temperatures == 3, "SA sweep schedule is wrong");
	sa.stop.max_steps = 5;
	tree.agent.optimize(window, sa, window.window_cost(), rng);
	require(sa.result.stats.attempted == 5 && sa.result.stopped, "SA did not respect its attempt cap");
	check_cost(tree.tree, tn);
}

void test_subtree() {
	for (auto search : {ct::CotengraSubtreeSearch::random, ct::CotengraSubtreeSearch::bfs, ct::CotengraSubtreeSearch::dfs})
		for (auto selection : {ct::CotengraRootSelection::random, ct::CotengraRootSelection::maximum,
		                       ct::CotengraRootSelection::minimum, ct::CotengraRootSelection::descend}) {
			const auto tn = network(7);
			TestTree<ct::TensorNetwork> tree(tn);
			build(tree, 7);
			auto window = tree.global_window();
			ct::CotengraSubtreeOptimizer optimizer;
			optimizer.options = {5, search, selection, ct::RootWeight::flops, 2.};
			optimizer.stop.max_steps = 20;
			double previous = tree.agent.tree_cost();
			optimizer.callbacks.output = [&](const auto&, const auto& agent, const auto&) {
				check_cost(agent.tree().tree, tn);
				require(ct::cost_domain::to_log(agent.tree_cost()) <= ct::cost_domain::to_log(previous) + 1e-7, "exact reconfiguration increased cost");
				previous = agent.tree_cost();
			};
			std::default_random_engine rng(17);
			tree.agent.optimize(window, optimizer, window.window_cost(), rng);
			require(optimizer.stats.selected == optimizer.stats.cache_hits + optimizer.stats.solved, "cache/solve counts disagree");
			require(optimizer.stats.solved > 0 && optimizer.stats.solved <= 20, "subtree solve cap is wrong");
			tree.validate();
		}
}

void test_cache_and_forest() {
	const auto tn = network(6);
	TestTree<ct::TensorNetwork> tree(tn);
	build(tree, 6);
	auto window = tree.global_window();
	const auto initial = tree.agent.compact_tree();
	ct::CotengraSubtreeOptimizer local;
	local.options.size = 2;
	std::default_random_engine rng(5);
	tree.agent.optimize(window, local, window.window_cost(), rng);
	require(local.stats.solved == 5 && local.cache_size() == 5, "two-leaf roots were excluded or not cached");
	tree.agent.optimize(window, local, window.window_cost(), rng);
	require(local.stats.solved == 0 && local.stats.cache_hits == 5, "cached roots did not exhaust the candidate list");
	auto copy = local;
	copy.clear_cache();
	require(local.cache_size() == 5 && copy.cache_size() == 0, "cache copies are shared");
	ct::CotengraForestOptimizer forest;
	forest.options = {4, 0.5};
	forest.num_restarts = 3;
	forest.subtree.options.size = 2;
	forest.secondary_weight = 0.;
	std::size_t first_solves = 0, later_solves = 0, batches = 0;
	forest.subtree.callbacks.output = [&](const auto& p, const auto&, const auto& id) {
		require(id.size() == 1 && id.back().tree < 4, "missing candidate identifier");
		if (p.event == ct::OptimizerEvent::finish) {
			++batches;
			(id.back().generation == 0 ? first_solves : later_solves) += p.stats.solved;
		}
	};
	tree.agent.optimize(window, forest, window.window_cost(), rng);
	require(forest.result.batches == 12 && forest.result.generations == 3 && batches == 12, "incorrect forest population workload");
	require(first_solves == 20 && later_solves == 0, "forest did not inherit per-parent caches");
	require(tree.agent.compact_tree().contractions == initial.contractions, "two-leaf reconfiguration changed topology");
	forest.stop.max_steps = 0;
	tree.agent.optimize(window, forest, window.window_cost(), rng);
	require(forest.result.batches == 0 && forest.result.stopped, "zero forest cap did work");
}

void test_forest_reproducibility() {
	std::vector<std::pair<int, int>> expected;
	for (int repeat = 0; repeat < 2; ++repeat) {
		const auto tn = network(9);
		TestTree<ct::TensorNetwork> tree(tn);
		build(tree, 9);
		auto window = tree.global_window();
		ct::CotengraForestOptimizer forest;
		forest.options = {4, 0.5};
		forest.num_restarts = 3;
		forest.subtree.options.size = 5;
		forest.subtree.stop.max_steps = 8;
		forest.callbacks.output = [&](const auto&, const auto& current, const auto&) { check_cost(current.tree().tree, tn); };
		std::default_random_engine rng(71);
		tree.agent.optimize(window, forest, window.window_cost(), rng);
		tree.validate();
		const auto path = tree.agent.compact_tree().contractions;
		if (repeat == 0) expected = path;
		else require(path == expected, "fixed-seed forest is not reproducible");
	}
}

void test_ssa_cache_identity() {
	ct::TensorNetwork tn;
	tn.bond_dimensions = {4, 2, 4};
	tn.node_indices = {{0}, {0, 1}, {1, 2}, {2}};
	TestTree<ct::TensorNetwork> tree(tn);
	tree.load_tree({{{0, 1}, {2, 3}, {0, 2}}, {}});
	auto window = tree.global_window();
	ct::CotengraSubtreeOptimizer optimizer;
	optimizer.options.size = 2;
	optimizer.options.select = ct::CotengraRootSelection::descend;
	std::default_random_engine rng(37);
	tree.agent.optimize(window, optimizer, window.window_cost(), rng);
	require(optimizer.stats.solved == 3, "initial two-leaf windows were not cached");
	const double initial_cost = tree.agent.tree_cost();
	optimizer.options.size = 3;
	optimizer.stop.max_steps = 1;
	tree.agent.optimize(window, optimizer, window.window_cost(), rng);
	require(std::abs(ct::cost_domain::to_log(tree.agent.tree_cost()) - ct::cost_domain::to_log(initial_cost)) < 1e-7 &&
	            tree.tree->left_child->val.children_num == 2 && tree.tree->right_child->val.children_num == 2,
	        "SSA fixture must rebuild the same balanced topology");
	auto copy = tree.duplicate();
	ct::Agent copied_agent;
	copied_agent.work_on(*copy);
	auto copied_window = copy->global_window();
	auto copied_optimizer = optimizer;
	optimizer.options.size = copied_optimizer.options.size = 2;
	optimizer.stop.max_steps = copied_optimizer.stop.max_steps = 100;
	tree.agent.optimize(window, optimizer, window.window_cost(), rng);
	copied_agent.optimize(copied_window, copied_optimizer, copied_window.window_cost(), rng);
	require(optimizer.stats.solved == 1 && copied_optimizer.stats.solved == 1,
	        "SSA rebuild must invalidate the parent's frontier key, including in a copied tree");
	require(optimizer.stats.cache_hits == copied_optimizer.stats.cache_hits &&
	            optimizer.cache_size() == copied_optimizer.cache_size(), "tree copies lost SSA cache identities");
	check_cost(tree.tree, tn);
	check_cost(copy->tree, tn);
}

void test_negligible_root_cost(int dimension, int bonds) {
	ct::TensorNetwork tn;
	tn.node_indices.resize(3);
	for (int edge = 0; edge < bonds; ++edge) {
		tn.bond_dimensions.push_back(dimension);
		tn.node_indices[0].push_back(edge);
		tn.node_indices[1].push_back(edge);
	}
	tn.bond_dimensions.push_back(2);
	tn.node_indices[1].push_back(bonds);
	tn.node_indices[2].push_back(bonds);
	TestTree<ct::TensorNetwork> tree(tn);
	build(tree, 3);
	auto window = tree.global_window();
	const double before = tree.agent.tree_cost();
	ct::CotengraSubtreeOptimizer optimizer;
	optimizer.options.size = 3;
	optimizer.stop.max_steps = 1;
	std::default_random_engine rng(8);
	tree.agent.optimize(window, optimizer, window.window_cost(), rng);
	require(optimizer.stats.solved == 1, "large-scale exact window was not solved");
	require(std::abs(ct::cost_domain::to_log(tree.agent.tree_cost()) - ct::cost_domain::to_log(before)) < 1e-10,
	        "numerical cap slack changed the optimal contraction cost");
	check_cost(tree.tree, tn);
}

void test_cache_rebind_frontier() {
	const auto tn = network(7);
	TestTree<ct::TensorNetwork> tree(tn);
	build(tree, 7);
	auto* opaque = tree.tree->left_child->left_child->left_child;
	ct::TreeWindow window(tree, tree.tree, {opaque, tree.leaves[4], tree.leaves[5], tree.leaves[6]});
	ct::CotengraSubtreeOptimizer optimizer;
	optimizer.options.size = 2;
	std::default_random_engine rng(41);
	tree.agent.optimize(window, optimizer, window.window_cost(), rng);
	require(optimizer.stats.solved == 3, "opaque frontier must have three two-leaf windows");
	auto copy = tree.duplicate();
	ct::Agent copied_agent;
	copied_agent.work_on(*copy);
	auto* copied_opaque = copy->tree->left_child->left_child->left_child;
	ct::TreeWindow copied_window(*copy, copy->tree, {copy->leaves[6], copy->leaves[5], copy->leaves[4], copied_opaque});
	std::reverse(copied_window.internal_nodes->begin(), copied_window.internal_nodes->end());
	auto copied_optimizer = optimizer;
	copied_agent.optimize(copied_window, copied_optimizer, copied_window.window_cost(), rng);
	require(copied_optimizer.stats.solved == 0 && copied_optimizer.stats.cache_hits == 3,
	        "copied cache must survive frontier and node-pool reordering");
	auto global = copy->global_window();
	copied_agent.optimize(global, copied_optimizer, global.window_cost(), rng);
	require(copied_optimizer.stats.solved == 6, "a changed frontier must invalidate cached identities");
	check_cost(copy->tree, tn);
	copy->validate();
	copied_optimizer.options.size = 7;
	copied_optimizer.options.select = ct::CotengraRootSelection::descend;
	copied_agent.optimize(global, copied_optimizer, global.window_cost(), rng);
	require(copied_optimizer.stats.solved == 1, "full-tree exact window must be solved once");
	auto optimized_copy = copy->duplicate();
	ct::Agent optimized_agent;
	optimized_agent.work_on(*optimized_copy);
	auto optimized_window = optimized_copy->global_window();
	auto optimized_optimizer = copied_optimizer;
	optimized_agent.optimize(optimized_window, optimized_optimizer, optimized_window.window_cost(), rng);
	require(optimized_optimizer.stats.solved == 0 && optimized_optimizer.stats.cache_hits == 1,
	        "topology changes must update saved frontier slots before cloning");
}

void test_opaque_frontier() {
	const auto tn = network(7);
	TestTree<ct::TensorNetwork> tree(tn);
	build(tree, 7, false);
	auto* opaque = tree.tree->left_child->left_child->left_child;
	auto* left = opaque->left_child;
	auto* right = opaque->right_child;
	ct::TreeWindow window(tree, tree.tree, {opaque, tree.leaves[4], tree.leaves[5], tree.leaves[6]});
	ct::CotengraAnnealingOptimizer sa;
	sa.schedule = {2., 0.05, 3, 3};
	std::default_random_engine rng(11);
	tree.agent.optimize(window, sa, window.window_cost(), rng);
	require(opaque->left_child == left && opaque->right_child == right, "SA modified an opaque frontier subtree");
	check_cost(tree.tree, tn);
	tree.validate();
}

} // namespace

int main(int argc, char** argv) {
	try {
		if (argc == 6 && std::string(argv[1]) == "--check-costs") {
			for (int i = 2; i < argc; i += 2) {
				const double a = std::stod(argv[i]), b = std::stod(argv[i + 1]);
				require(std::isfinite(a) && std::isfinite(b) && std::abs(a - b) <= 1e-10,
				        "saved tree cost differs from reported cost");
			}
			return 0;
		}
		test_sa();
		test_subtree();
		test_cache_and_forest();
		test_ssa_cache_identity();
		test_cache_rebind_frontier();
		for (int dimension : {2, 3, 4, 5, 7, 11})
			for (int bonds : {20, 40, 60, 80})
				test_negligible_root_cost(dimension, bonds);
		test_forest_reproducibility();
		test_opaque_frontier();
		std::cout << "Cotengra comparison optimizers passed\n";
	} catch (const std::exception& error) {
		std::cerr << error.what() << '\n';
		return 1;
	}
}
