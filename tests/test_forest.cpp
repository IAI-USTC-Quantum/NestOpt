#include "nestopt/reference_optimizer/local.hpp"
#include "nestopt/window/root_choosers/flops.hpp"
#include "nestopt/window/root_choosers/size.hpp"
#include "nestopt/window/root_choosers/balance.hpp"
#include "nestopt/window/expanders/bfs.hpp"
#include "nestopt/window/expanders/dfs.hpp"
#include "nestopt/reference_optimizer/forest.hpp"
#include "nestopt/reference_optimizer/nested.hpp"
#include "nestopt/reference_optimizer/annealing.hpp"
#include "nestopt/optimizers/ordered.hpp"
#include "nestopt/kernels/rotation3.hpp"
#include "nestopt/window/root_choosers/random.hpp"
#include "nestopt/window/expanders/random.hpp"
#include "nestopt/builders/path.hpp"
#include "tree_test_support.hpp"

#include <iostream>
#include <numeric>
#include <set>
#include <thread>
#include <tuple>

namespace ct = nestopt;

namespace {

void require(bool condition, const char* message) {
	if (!condition)
		throw std::runtime_error(message);
}

ct::TensorNetwork network(int count) {
	ct::TensorNetwork result;
	result.node_indices.resize(count);
	for (int a = 0; a < count; ++a)
		for (int b = a + 1; b < count; ++b) {
			if (b != a + 1 && (a + b) % 3 != 0)
				continue;
			const int id = result.bond_dimensions.size();
			result.bond_dimensions.push_back(2 + (a + 2 * b) % 4);
			result.node_indices[a].push_back(id);
			result.node_indices[b].push_back(id);
		}
	const int dangling = result.bond_dimensions.size();
	result.bond_dimensions.push_back(3);
	result.node_indices[0].push_back(dangling);
	if (count > 1) {
		const int parallel = result.bond_dimensions.size();
		result.bond_dimensions.push_back(2);
		result.node_indices[0].push_back(parallel);
		result.node_indices[1].push_back(parallel);
	}
	return result;
}

void build(TestTree<ct::TensorNetwork>& tree, int count) {
	std::vector<int> order(count);
	std::iota(order.begin(), order.end(), 0);
	std::default_random_engine rand(1);
	tree.agent.build_tree(ct::NonPreprocess{}, ct::PathBuilder<int>(order), rand);
}

struct Reference {
	std::vector<int> indices;
	long double cost;
	long double peak;
};

Reference check_values(const ct::TreeNode* node, const ct::FlatEdges& edges) {
	const auto product = [&](const std::vector<int>& indices) {
		long double value = 1.;
		for (int id : indices) {
			const long double weight = edges.edge_weight[id];
			value *= ct::cost_domain::is_linear ? weight * weight : std::pow(10.L, weight);
		}
		return value;
	};
	if (node->is_leaf())
		return {node->val.flat_inds, 0., product(node->val.flat_inds)};
	const auto left = check_values(node->left_child, edges);
	const auto right = check_values(node->right_child, edges);
	std::vector<int> all, boundary;
	std::set_union(left.indices.begin(), left.indices.end(), right.indices.begin(), right.indices.end(),
	               std::back_inserter(all));
	std::set_symmetric_difference(left.indices.begin(), left.indices.end(), right.indices.begin(), right.indices.end(),
	                              std::back_inserter(boundary));
	const auto local = product(all);
	const auto cost = local + left.cost + right.cost;
	const auto peak = std::max({product(boundary), left.peak, right.peak});
	require(node->val.flat_inds == boundary, "incorrect frontier after subtree reconfiguration");
	require(std::abs(ct::cost_domain::to_log(node->val.this_cost) - std::log10(local)) < 3e-7,
	        "local cost differs from independent contraction");
	require(std::abs(ct::cost_domain::to_log(node->val.contraction_cost) - std::log10(cost)) < 3e-7,
	        "aggregate cost differs from independent contraction");
	require(std::abs(ct::cost_domain::weight_score_to_log(node->val.hist_max_weight) - std::log10(peak)) < 3e-7,
	        "peak size differs from independent contraction");
	return {boundary, cost, peak};
}

template <typename Chooser, typename Expander>
void test_local_combination(Chooser chooser, Expander expander) {
	TestTree<ct::TensorNetwork> tree(network(9));
	build(tree, 9);
	auto window = tree.global_window();
	const auto nodes = *window.internal_nodes;
	const auto leaves = *window.leaves;
	ct::LocalOptimizer local(std::move(chooser), std::move(expander));
	local.size = 5;
	local.stop.max_steps = 12;
	local.exact.randomness = 0.;
	std::size_t reports = 0;
	double previous = tree.agent.tree_cost();
	local.callbacks.output = [&](const ct::LocalProgress& update, const auto&, const auto& id) {
		require(id.empty(), "standalone callback acquired a forest identifier");
		require(ct::cost_domain::to_log(tree.agent.tree_cost()) <=
		            ct::cost_domain::to_log(previous) + 3e-7, "zero-randomness local update increased cost");
		previous = tree.agent.tree_cost();
		require(update.solved_windows <= update.steps, "incorrect local solve count");
		check_values(tree.tree, tree.flat_edges);
		++reports;
	};
	std::default_random_engine rand(17);
	tree.agent.optimize(window, local, window.window_cost(), rand);
	require(reports == 13 && local.steps_run == 12, "incorrect local batch statistics");
	require(nodes == *window.internal_nodes && leaves == *window.leaves && window.root == tree.tree,
	        "local optimization replaced the node pool, root or frontier");
	tree.validate();
}

void test_local() {
	test_local_combination(ct::RandomRootChooser{}, ct::RandomExpander{});
	test_local_combination(ct::FlopsRootChooser{}, ct::BFSExpander{});
	test_local_combination(ct::SizeRootChooser{}, ct::DFSExpander{});
	test_local_combination(ct::BalanceRootChooser{}, ct::RandomExpander{});
	static_assert(std::is_same_v<decltype(ct::LocalOptimizer{}), ct::LocalOptimizer<>>);
	static_assert(std::is_same_v<decltype(ct::LocalOptimizer(ct::FlopsRootChooser{}, ct::BFSExpander{})),
	                            ct::LocalOptimizer<ct::TensorNetwork, ct::FlopsRootChooser, ct::BFSExpander>>);
}

void test_small_local() {
	ct::TensorNetwork tn;
	tn.bond_dimensions = {2, 16};
	tn.node_indices = {{0}, {0, 1}, {1}};
	TestTree<ct::TensorNetwork> tree(tn);
	build(tree, 3);
	auto window = tree.global_window();
	ct::LocalOptimizer local;
	local.size = 16;
	local.stop.max_steps = 4;
	local.exact.randomness = 0.;
	std::default_random_engine rand(3);
	for (int repeat = 0; repeat < 2; ++repeat) {
		tree.agent.optimize(window, local, window.window_cost(), rand);
		require(std::abs(ct::cost_domain::to_log(tree.agent.tree_cost()) - std::log10(34.)) < 3e-7,
		        "three-tensor local problem did not reach the known optimum");
		require(local.steps_run == 4, "local invocation did not reset its step count");
	}
}

void test_population() {
	using Trace = std::tuple<std::size_t, std::size_t, std::size_t, std::size_t, double, double,
	                         double, bool>;
	std::vector<Trace> first_trace;
	std::vector<std::pair<int, int>> first_path;
	for (int repeat = 0; repeat < 2; ++repeat) {
		TestTree<ct::TensorNetwork> tree(network(10));
		build(tree, 10);
		auto window = tree.global_window();
		ct::LocalOptimizer local(ct::FlopsRootChooser{}, ct::BFSExpander{});
		local.size = 5;
		local.stop.max_steps = 9;
		local.exact.randomness = 0.;
		std::size_t total_steps = 0, total_solves = 0;
		local.callbacks.output = [&](const auto& update, const auto&, const auto&) {
			if (update.event == ct::OptimizerEvent::finish) {
				total_steps += update.steps;
				total_solves += update.solved_windows;
			}
		};
		ct::ForestOptimizer forest(local);
		forest.options.num_trees = 4;
		forest.stop = {12, {}};
		double weight_power = 2.;
		forest.configure = [&](auto& child, auto& random, const auto&) {
			child.chooser.weight_power = weight_power = std::array{1., 2.}[
			    std::uniform_int_distribution<std::size_t>(0, 1)(random)];
		};
		std::vector<double> parents{tree.agent.tree_cost()}, children;
		double best = tree.agent.tree_cost();
		auto best_path = tree.agent.compact_tree().contractions;
		std::vector<Trace> trace;
		std::default_random_engine rand(31);
		forest.callbacks.output = [&](const ct::ForestProgress& p, const ct::Agent<>& candidate, const auto&) {
			if (p.event != ct::OptimizerEvent::update) return;
			if (!p.batch_finished) {
				if (p.tree == 0 && p.generation != 0) {
					std::stable_sort(children.begin(), children.end());
					parents.assign(children.begin(), children.begin() + forest.options.num_keep());
					children.clear();
				}
				require(p.parent_rank == p.tree % parents.size() && p.current_cost == parents[p.parent_rank],
				        "forest did not clone the selected survivor");
			} else {
				children.push_back(p.current_cost);
			}
			if (p.best_cost < best) {
				best = p.best_cost;
				best_path = candidate.compact_tree().contractions;
			}
			require(best == p.best_cost && p.current_cost >= best, "forest best-so-far is incorrect");
			trace.emplace_back(p.generation, p.tree, total_steps, total_solves,
			    p.current_cost, p.best_cost, weight_power, p.batch_finished);
			require(&candidate != &tree.agent && &candidate.tree() != &tree,
			        "forest did not use an independent candidate");
			check_values(candidate.tree().tree, candidate.tree().flat_edges);
		};
		tree.agent.optimize(window, forest, window.window_cost(), rand);
		const auto& result = forest.result;
		require(result.batches == 12 && result.generations == 3 && result.stopped, "incorrect population workload");
		require(total_steps == 108 && total_solves <= total_steps, "forest did not account for local steps/solves");
		require(std::abs(ct::cost_domain::to_log(tree.agent.tree_cost()) - ct::cost_domain::to_log(best)) < 3e-7 &&
		            tree.agent.compact_tree().contractions == best_path && best <= result.initial_cost,
		        "forest did not restore the best tree");
		tree.validate();
		if (repeat == 0) {
			first_trace = trace;
			first_path = best_path;
		} else {
			require(trace == first_trace && best_path == first_path, "fixed seed did not reproduce the forest");
		}
	}
}

void test_stop_and_noop() {
	TestTree<ct::TensorNetwork> tree(network(9));
	build(tree, 9);
	auto window = tree.global_window();
	const auto initial = tree.agent.compact_tree().contractions;
	ct::ForestOptimizer forest{ct::LocalOptimizer<>{}};
	forest.stop = {{}, 0.};
	std::default_random_engine rand(8);
	const auto before_rand = rand;
	tree.agent.optimize(window, forest, window.window_cost(), rand);
	require(forest.result.batches == 0 && rand == before_rand &&
	            tree.agent.compact_tree().contractions == initial, "expired budget did work");
	forest.optimizer.size = 4;
	forest.optimizer.stop.max_steps = 5;
	forest.stop = {1, {}};
	std::size_t solves = 0;
	forest.optimizer.callbacks.output = [&](const auto& p, const auto&, const auto&) {
		if (p.event == ct::OptimizerEvent::finish)
			solves += p.steps;
	};
	double best = tree.agent.tree_cost();
	auto best_path = initial;
	forest.callbacks.output = [&](const auto& p, const auto& candidate, const auto&) {
		if (p.event == ct::OptimizerEvent::update && p.best_cost < best) {
			best = p.best_cost;
			best_path = candidate.compact_tree().contractions;
		}
	};
	tree.agent.optimize(window, forest, window.window_cost(), rand);
	require(forest.result.stopped && solves == 5 && forest.result.batches == 1 && forest.result.generations == 0,
	        "forest did not stop within a partial generation");
	require(std::abs(ct::cost_domain::to_log(tree.agent.tree_cost()) - ct::cost_domain::to_log(best)) < 3e-7 &&
	            tree.agent.compact_tree().contractions == best_path,
	        "interrupted forest lost its best tree");
	forest.callbacks = {};
	for (int count : {1, 2}) {
		TestTree<ct::TensorNetwork> small(network(count));
		build(small, count);
		auto scope = small.global_window();
		const auto path = small.agent.compact_tree().contractions;
		small.agent.optimize(scope, forest, scope.window_cost(), rand);
		require(forest.result.batches == 0 && solves == 5 && small.agent.compact_tree().contractions == path,
		        "trivial forest changed the tree");
	}
}

void test_nested() {
	TestTree<ct::TensorNetwork> tree(network(10));
	build(tree, 10);
	auto global = tree.global_window();
	auto* root = tree.tree->left_child;
	std::vector<ct::TreeNode*> frontier{root};
	while (frontier.size() < 4) {
		auto* node = frontier.front();
		frontier.erase(frontier.begin());
		frontier.insert(frontier.begin(), node->left_child);
		frontier.push_back(node->right_child);
	}
	ct::TreeWindow inner(tree, root, frontier);
	const auto opaque = *frontier.front();
	const auto boundary = root->val.flat_inds;
	ct::ForestOptimizer forest{ct::LocalOptimizer<>{}};
	forest.options.num_trees = 2;
	forest.optimizer.size = 3;
	forest.optimizer.stop.max_steps = 5;
	forest.stop = {4, {}};
	std::default_random_engine rand(10);
	TestOptimizer outer{[&](auto& agent) {
		agent.available_nodes(3);
		agent.optimize(inner, forest, inner.window_cost(), rand);
		const auto& result = forest.result;
		require(result.best_cost <= result.initial_cost && agent.view() == &global,
		        "nested forest did not restore its parent view");
		require(tree.tree->val.leaf_num == 10 && root->val.leaf_num == 9,
		        "nested forest corrupted the parent count layer");
	}};
	tree.agent.optimize(global, outer, global.window_cost(), rand);
	require(root->val.flat_inds == boundary && frontier.front()->left_child == opaque.left_child &&
	            frontier.front()->right_child == opaque.right_child &&
	            frontier.front()->val.contraction_cost == opaque.val.contraction_cost,
	        "nested forest modified a frozen frontier subtree");
	check_values(tree.tree, tree.flat_edges);
	tree.validate();
}

struct ProbeOptimizer : ct::CountedOptimizer {
	std::size_t calls = 0;
	std::default_random_engine::result_type draw = 0;
	std::function<void(std::size_t, std::default_random_engine::result_type)> on_run;
	template <typename Agent>
	bool run(Agent&, double, std::default_random_engine& rand) {
		++calls;
		draw = rand();
		if (on_run) on_run(calls, draw);
		return false;
	}
};

void test_candidate_ownership() {
	TestTree<ct::TensorNetwork> tree(network(7));
	build(tree, 7);
	auto window = tree.global_window();
	const auto original = tree.agent.compact_tree().contractions;
	std::unordered_set<ct::TreeNode*> input_nodes;
	tree::traverse(tree.tree, [&](auto* node) { input_nodes.insert(node); });
	ct::ForestOptimizer forest{ProbeOptimizer{}};
	forest.options.num_trees = 4;
	forest.stop = {12, {}};
	std::default_random_engine rand(91), expected_rand = rand;
	expected_rand.discard(12);
	std::unordered_set<ct::TreeNode*> generation_nodes;
	std::set<std::default_random_engine::result_type> draws;
	std::size_t starts = 0, finishes = 0;
	forest.configure = [&](auto& child, auto&, const auto& id) {
		const auto generation = id.back().generation;
		require(&child != &forest.optimizer && child.calls == generation,
		        "optimizer state did not follow the parent");
		child.on_run = [&, generation](auto calls, auto draw) {
			require(calls == generation + 1, "optimizer state leaked between siblings");
			require(draws.insert(draw).second, "siblings reused the same random stream");
			++finishes;
		};
	};
	forest.callbacks.output = [&](const ct::ForestProgress& p, const auto& candidate, const auto&) {
		if (p.event != ct::OptimizerEvent::update) return;
		require(tree.agent.compact_tree().contractions == original, "search modified the input before final writeback");
		require(&candidate.tree() != &tree && &candidate != &tree.agent,
		        "candidate did not own its tree and agent");
		if (!p.batch_finished) {
			if (p.tree == 0)
				generation_nodes.clear();
			tree::traverse(candidate.tree().tree, [&](auto* node) {
				require(!input_nodes.contains(node) && generation_nodes.insert(node).second,
				        "candidates share live tree nodes");
			});
			++starts;
		}
	};
	tree.agent.optimize(window, forest, window.window_cost(), rand);
	const auto& result = forest.result;
	require(starts == 12 && finishes == 12 && result.batches == 12 && result.generations == 3,
	        "generic forest did not run the requested population");
	require(forest.optimizer.calls == 0 && rand == expected_rand && result.best_batch == 0 &&
	            tree.agent.compact_tree().contractions == original, "forest changed the prototype, input or seeding protocol");
}

void test_control_shortcuts() {
	ct::StopCondition stop{3, {}};
	const auto timer = stop.start();
	require(!stop.reached(2, timer) && stop.reached(3, timer), "step-only stopping changed");
	require(stop.reached(0, TIMER::BudgetTimer(0.)), "explicit timer budget was ignored");

	ct::Agent<> agent;
	ct::detail::CallbackClock clock;
	ct::OptimizerCallbacks<int, ct::TensorNetwork> callbacks;
	std::size_t prepared = 0, outputs = 0, saves = 0;
	const auto progress = [&] { ++prepared; return 7; };
	clock.report_lazy(callbacks, progress, agent, {}, true);
	require(prepared == 0, "empty callbacks prepared progress");
	callbacks.save = [&](int value, const auto&, const auto&) {
		require(value == 7, "save callback received incorrect progress");
		++saves;
	};
	callbacks.save_interval_s = 3600.;
	clock.report_lazy(callbacks, progress, agent, {}, true, false);
	require(prepared == 0 && saves == 0, "disabled save callback was invoked");
	clock.report_lazy(callbacks, progress, agent, {}, true);
	require(prepared == 1 && saves == 1, "forced save-only callback was skipped");
	clock.report_lazy(callbacks, progress, agent, {});
	require(prepared == 1 && saves == 1, "save interval was ignored");
	callbacks.output = [&](int, const auto&, const auto&) { ++outputs; };
	clock.report_lazy(callbacks, progress, agent, {}, false, false);
	require(prepared == 2 && outputs == 1 && saves == 1, "disabling save also disabled output");
	clock.report_lazy(callbacks, progress, agent, {}, true, false, ct::detail::CallbackCostRepair::window, false);
	require(prepared == 2, "disabled step gates still prepared progress");
	clock.report_lazy(callbacks, progress, agent, {}, true, true, ct::detail::CallbackCostRepair::window, false);
	require(prepared == 3 && saves == 2 && outputs == 1, "disabling output also disabled saving");
}

struct TimedProbeOptimizer : ct::CountedOptimizer {
	ct::StopCondition stop{3, {}};
	std::size_t steps = 0;
	std::function<void(std::size_t)> on_run;
	template <typename Agent>
	bool run(Agent&, double, std::default_random_engine&) {
		auto timer = stop.start();
		for (steps = 0; !stop.reached(steps, timer); ++steps)
			std::this_thread::sleep_for(std::chrono::milliseconds(10));
		if (on_run) on_run(steps);
		return false;
	}
};

void test_atomic_stopping() {
	TestTree<ct::TensorNetwork> tree(network(7));
	build(tree, 7);
	auto window = tree.global_window();
	ct::ForestOptimizer timed{TimedProbeOptimizer{}};
	timed.options.num_trees = 4;
	timed.stop = {{}, 0.015};
	std::default_random_engine rand(91);
	std::size_t finishes = 0;
	timed.configure = [&](auto& child, auto&, const auto&) {
		require(child.stop.max_steps == 3 && !child.stop.time_limit_s,
		        "forest changed its child's stop condition");
	};
	timed.optimizer.on_run = [&](auto steps) {
		++finishes;
		require(steps == 3, "forest interrupted an atomic child call");
	};
	tree.agent.optimize(window, timed, window.window_cost(), rand);
	require(timed.result.stopped && timed.result.batches == 1 && timed.result.generations == 0 && finishes == 1,
	        "forest started another child or discarded the partial generation");
	ct::ForestOptimizer counted{ProbeOptimizer{}};
	counted.options.num_trees = 4;
	counted.stop = {5, {}};
	tree.agent.optimize(window, counted, window.window_cost(), rand);
	require(counted.result.batches == 5 && counted.result.generations == 1 && counted.result.stopped,
	        "forest step limit did not count atomic child calls");
	bool rejected = false;
	try {
		counted.stop = {};
		tree.agent.optimize(window, counted, window.window_cost(), rand);
	} catch (const std::invalid_argument&) {
		rejected = true;
	}
	require(rejected, "forest accepted an unlimited search");
}

void test_local_timeout() {
	TestTree<ct::TensorNetwork> tree(network(7));
	build(tree, 7);
	auto window = tree.global_window();
	ct::ForestOptimizer forest{ct::LocalOptimizer<>{}};
	forest.options.num_trees = 3;
	forest.optimizer.size = 4;
	forest.optimizer.stop.max_steps = 1;
	forest.stop = {{}, 0.06};
	std::default_random_engine rand(17);
	std::size_t starts = 0, finishes = 0;
	forest.optimizer.callbacks.output = [&](const auto& p, const auto& candidate, const auto& id) {
		require(id.back() == ct::ForestPosition{0, 0}, "timed local search started another child");
		if (p.event == ct::OptimizerEvent::start) {
			++starts;
			std::this_thread::sleep_for(std::chrono::milliseconds(80));
		}
		if (p.event == ct::OptimizerEvent::finish) {
			++finishes;
			require(p.steps == 1, "forest interrupted its child after its own deadline");
		}
		check_values(candidate.tree().tree, candidate.tree().flat_edges);
	};
	tree.agent.optimize(window, forest, window.window_cost(), rand);
	const auto& result = forest.result;
	require(result.stopped && result.generations == 0 && result.batches == 1 && starts == 1 && finishes == 1,
	        "forest started another child after its deadline");
	require(result.best_cost <= result.initial_cost && result.best_cost == tree.agent.tree_cost(),
	        "timed forest did not restore its best tree");
	check_values(tree.tree, tree.flat_edges);
	tree.validate();
}

template <typename Optimizer> void exercise_generic_optimizer(const Optimizer& optimizer) {
	std::vector<std::pair<int, int>> first_path;
	for (int repeat = 0; repeat < 2; ++repeat) {
		TestTree<ct::TensorNetwork> tree(network(7));
		build(tree, 7);
		const auto slice = tree.agent.slice();
		tree.agent.set_require_connected_output(false);
		auto window = tree.global_window();
		const auto leaves = *window.leaves;
		const std::set<ct::TreeNode*> nodes(window.internal_nodes->begin(), window.internal_nodes->end());
		ct::ForestOptimizer forest(optimizer);
		forest.options.num_trees = 3;
		forest.stop = {6, {}};
		std::default_random_engine rand(17);
		forest.callbacks.output = [&](const ct::ForestProgress& p, const auto& candidate, const auto&) {
			require(candidate.tree().slices.size() == 1 && candidate.tree().slices[0].edge == slice.edge,
			        "candidate clone lost slicing");
			if (p.batch_finished)
				check_values(candidate.tree().tree, candidate.tree().flat_edges);
		};
		tree.agent.optimize(window, forest, window.window_cost(), rand);
		const auto& result = forest.result;
		require(result.batches == 6 && result.best_cost == tree.agent.tree_cost() &&
		            ct::cost_domain::to_log(result.best_cost) <= ct::cost_domain::to_log(result.initial_cost) + 3e-7,
		        "generic forest did not return its best candidate");
		require(leaves == *window.leaves && window.root == tree.tree &&
		            nodes == std::set<ct::TreeNode*>(window.internal_nodes->begin(), window.internal_nodes->end()),
		        "forest writeback replaced the original node pool or frontier");
		check_values(tree.tree, tree.flat_edges);
		tree.validate();
		const auto path = tree.agent.compact_tree().contractions;
		if (repeat == 0)
			first_path = path;
		else
			require(path == first_path, "generic optimizer did not reproduce with a fixed seed");
	}
}

struct FailingBuilder {
	template <typename Net, typename Absorb, typename Contract>
	typename Net::NodeValType run(Net& lat, Absorb&& absorb, Contract&& contract, std::default_random_engine&) {
		lat.absorb(lat.begin()->first, std::next(lat.begin())->first, absorb, contract);
		throw std::runtime_error("forest test failure");
	}
};

struct PathOptimizer : ct::CountedOptimizer {
	std::vector<int> order{0, 1, 2};
	bool fail = false;
	template <typename Agent>
	bool run(Agent& agent, double, std::default_random_engine& rand) {
		if (fail)
			agent.rebuild_window(FailingBuilder{}, rand);
		agent.rebuild_window(ct::PathBuilder<int>(order), rand);
		return true;
	}
};

void test_generic_best_and_failure() {
	ct::TensorNetwork tn;
	tn.bond_dimensions = {2, 16};
	tn.node_indices = {{0}, {0, 1}, {1}};
	for (int mode = 0; mode < 4; ++mode) {
		TestTree<ct::TensorNetwork> tree(tn);
		build(tree, 3);
		auto window = tree.global_window();
		const auto original = tree.agent.compact_tree().contractions;
		ct::ForestOptimizer forest{PathOptimizer{}};
		forest.options.num_trees = 2;
		forest.stop = {mode == 1 ? 1 : 4, {}};
		forest.configure = [&](auto& child, auto&, const auto& id) {
			const auto p = id.back();
			child.order = p.generation == 0 && p.tree == 0 ?
			    std::vector<int>{2, 1, 0} : std::vector<int>{0, 1, 2};
			child.fail = mode == 2 && p.tree == 1;
		};
		forest.callbacks.output = [&](const auto& p, const auto&, const auto&) {
			if (p.event != ct::OptimizerEvent::update) return;
			require(tree.agent.compact_tree().contractions == original, "candidate changed the input tree");
			if (mode == 3) forest.stop.max_steps = 0;
		};
		std::default_random_engine rand(4);
		bool threw = false;
		try {
			tree.agent.optimize(window, forest, window.window_cost(), rand);
			const auto& result = forest.result;
			if (mode == 3) {
				require(result.stopped && result.batches == 0 && tree.agent.compact_tree().contractions == original,
				        "stop before a batch performed optimization");
			} else {
				require(result.best_batch == 1 && std::abs(ct::cost_domain::to_log(result.best_cost) - std::log10(34.)) < 3e-7,
				        "forest lost the best tree when subsequent candidates got worse");
				require(result.stopped, "generic forest stopping status is incorrect");
			}
		} catch (const std::runtime_error& error) {
			if (std::string(error.what()) != "forest test failure")
				throw;
			threw = true;
		}
		require(threw == (mode == 2), "optimizer exception was not propagated");
		if (threw)
			require(tree.agent.compact_tree().contractions == original, "failed forest modified its input");
		tree.validate();
		check_values(tree.tree, tree.flat_edges);
	}
}

struct LocalBatchOptimizer : ct::CountedOptimizer {
	ct::RandomRootChooser chooser;
	ct::RandomExpander expander;
	ct::ExactOptimizer exact;
	bool run(ct::Agent<>& agent, double, std::default_random_engine& rand) {
		for (int step = 0; step < 8; ++step) {
			auto [window, cost] = agent.choose_sub_window(chooser, expander, 4, rand);
			agent.optimize(window, exact, cost, rand);
		}
		return true;
	}
};

void test_generic_optimizers() {
	ct::AnnealingOptimizer sa;
	sa.schedule.initial_temperature = sa.schedule.final_temperature = 1.;
	sa.stop.max_steps = 100;
	sa.schedule.connected = false;
	exercise_generic_optimizer(sa);
	ct::OrderedOptimizer ordered;
	ordered.connected = false;
	exercise_generic_optimizer(ordered);
	ct::ExactOptimizer exact;
	exact.connected = false;
	exercise_generic_optimizer(exact);
	LocalBatchOptimizer local;
	local.exact.connected = false;
	exercise_generic_optimizer(local);
}

void test_reference_callbacks() {
	TestTree<ct::TensorNetwork> tree(network(9));
	build(tree, 9);
	auto window = tree.global_window();
	ct::LocalOptimizer local;
	local.size = 4;
	local.stop = {5, {}};
	std::size_t outputs = 0, saves = 0;
	local.callbacks.output = [&](const auto&, const auto& current, const auto& id) {
		require(id.empty() && &current.tree() == &tree, "standalone callback got a wrong tree or identifier");
		check_values(current.tree().tree, current.tree().flat_edges);
		++outputs;
	};
	local.callbacks.save_interval_s = 60.;
	local.callbacks.save = [&](const auto&, const auto& current, const auto& id) {
		require(id.empty(), "standalone saving has an identifier");
		std::ostringstream snapshot;
		current.save_tree(snapshot);
		require(!snapshot.str().empty(), "save callback could not serialize its tree");
		++saves;
	};
	std::default_random_engine rand(7);
	tree.agent.optimize(window, local, window.window_cost(), rand);
	require(local.steps_run == 5 && outputs == 6 && saves == 2, "local stopping or callback intervals are wrong");
	const auto first_path = tree.agent.compact_tree().contractions;
	TestTree<ct::TensorNetwork> silent(network(9));
	build(silent, 9);
	auto silent_window = silent.global_window();
	local.callbacks = {};
	rand.seed(7);
	silent.agent.optimize(silent_window, local, silent_window.window_cost(), rand);
	require(silent.agent.compact_tree().contractions == first_path, "callbacks changed the optimizer trajectory");
	check_values(silent.tree, silent.flat_edges);

	std::vector<ct::OptimizerIdentifier> ids;
	local.callbacks.output = [&](const auto& p, const auto& current, const auto& id) {
		require(&current.tree() != &tree && id.size() == 1, "child callback refers to the original tree");
		if (p.event == ct::OptimizerEvent::start)
			ids.push_back(id);
		check_values(current.tree().tree, current.tree().flat_edges);
	};
	ct::ForestOptimizer forest(local);
	forest.options.num_trees = 2;
	forest.stop = {5, {}};
	std::size_t final_saves = 0;
	forest.callbacks.save = [&](const auto& p, const auto& current, const auto& id) {
		if (p.event == ct::OptimizerEvent::finish) {
			require(id.empty() && &current.tree() == &tree, "forest final save did not use the written-back best");
			require(current.tree_cost() == forest.result.best_cost, "forest saved a stale best tree");
			++final_saves;
		}
	};
	tree.agent.optimize(window, forest, window.window_cost(), rand);
	require(forest.result.batches == 5 && forest.result.generations == 2 && ids.size() == 5 && final_saves == 1,
	        "forest wrapper did not run or save its own result");
	for (std::size_t i = 0; i < ids.size(); ++i)
		require(ids[i][0] == ct::ForestPosition{i / 2, i % 2}, "forest callback identifier collided across generations");
	require(local.identifier.empty() && forest.optimizer.identifier.empty(), "forest changed its prototype identifier");
	tree.validate();

	ct::NestedOptimizer nested;
	nested.size = 7;
	nested.stop = {3, {}};
	nested.inner.size = 4;
	nested.inner.stop = {4, {}};
	std::size_t trials = 0;
	nested.callbacks.output = [&](const auto& p, const auto& current, const auto& id) {
		require(id.empty(), "standalone NLO has a forest identifier");
		trials += p.event == ct::OptimizerEvent::update;
		check_values(current.tree().tree, current.tree().flat_edges);
	};
	tree.agent.optimize(window, nested, window.window_cost(), rand);
	require(nested.steps_run == 3 && trials == 3 && trials == nested.attempts && nested.inner.steps_run == 4,
	        "NLO did not preserve independent outer and inner step limits");
	tree.validate();
}

void test_nested_forest_identifiers() {
	TestTree<ct::TensorNetwork> tree(network(7));
	build(tree, 7);
	auto window = tree.global_window();
	ct::LocalOptimizer local;
	local.size = 3;
	local.stop = {1, {}};
	std::set<std::vector<std::size_t>> ids;
	local.callbacks.output = [&](const auto& p, const auto&, const auto& id) {
		if (p.event != ct::OptimizerEvent::start) return;
		require(id.size() == 2, "nested forest did not append its identifier");
		require(ids.insert({id[0].generation, id[0].tree, id[1].generation, id[1].tree}).second,
		        "nested forest callback identifiers collided");
	};
	ct::ForestOptimizer inner(local);
	inner.options.num_trees = 2;
	inner.stop = {2, {}};
	ct::ForestOptimizer<decltype(inner)> outer{inner};
	outer.options.num_trees = 2;
	outer.stop = {3, {}};
	std::default_random_engine rand(3);
	tree.agent.optimize(window, outer, window.window_cost(), rand);
	require(ids.size() == 6, "nested forest lost child callbacks");
	tree.validate();
}

void test_sa_owned_stop() {
	for (bool timed : {false, true}) {
		TestTree<ct::TensorNetwork> tree(network(7));
		build(tree, 7);
		auto window = tree.global_window();
		ct::AnnealingOptimizer sa;
		sa.schedule.final_temperature = sa.schedule.initial_temperature;
		sa.stop = timed ? ct::StopCondition{{}, 0.03} : ct::StopCondition{20, {}};
		std::size_t completed = 0, saves = 0;
		sa.callbacks.output = [&](const auto& p, const auto& current, const auto& id) {
			require(id.size() == 1 && id[0] == ct::ForestPosition{0, 0}, "SA lost its forest identifier");
			require(p.temperature == sa.schedule.initial_temperature, "single-temperature SA cooled internally");
			if (p.event == ct::OptimizerEvent::finish) {
				++completed;
				require(timed ? p.step > 0 : p.step == 20, "SA did not own its stop condition");
			}
			check_values(current.tree().tree, current.tree().flat_edges);
		};
		sa.callbacks.save_interval_s = 60.;
		sa.callbacks.save = [&](const auto& p, const auto& current, const auto&) {
			if (p.event == ct::OptimizerEvent::finish) {
				++saves;
				require(current.tree_cost() == p.current_cost, "SA saved a stale tree");
			}
		};
		ct::ForestOptimizer forest(sa);
		forest.stop = timed ? ct::StopCondition{{}, 0.01} : ct::StopCondition{1, {}};
		std::default_random_engine rand(33);
		tree.agent.optimize(window, forest, window.window_cost(), rand);
		require(forest.result.batches == 1 && completed == 1 && saves == 1,
		        "forest interrupted or repeated its atomic SA child");
		require(forest.optimizer.stop.max_steps == sa.stop.max_steps &&
		            forest.optimizer.stop.time_limit_s == sa.stop.time_limit_s, "forest overwrote SA limits");
		tree.validate();
	}
}

void test_complete_annealing() {
	TestTree<ct::TensorNetwork> tree(network(7));
	build(tree, 7);
	auto window = tree.global_window();
	ct::AnnealingOptimizer annealing;
	annealing.stop.max_steps = 123;
	annealing.best_policy = ct::AnnealingBestPolicy::restore;
	annealing.schedule.cooling_factor = std::pow(annealing.schedule.final_temperature / annealing.schedule.initial_temperature, 1. / 122.);
	std::size_t attempts = 0, completed = 0, saves = 0;
	annealing.callbacks.output = [&](const auto& p, const auto& current, const auto& id) {
		require(id.size() == 1 && id[0] == ct::ForestPosition{0, 0}, "complete annealing lost its forest identifier");
		if (p.event == ct::OptimizerEvent::update)
			require(p.step == ++attempts, "forest child skipped a rotation attempt");
		if (p.event == ct::OptimizerEvent::finish) {
			++completed;
			require(current.tree_cost() == p.best_cost && p.temperature == annealing.schedule.final_temperature,
			        "annealing did not finish cooling or restore its best");
		}
		check_values(current.tree().tree, current.tree().flat_edges);
	};
	annealing.callbacks.save_interval_s = 60.;
	annealing.callbacks.save = [&](const auto&, const auto&, const auto&) { ++saves; };
	ct::ForestOptimizer forest(annealing);
	forest.stop = {1, {}};
	std::default_random_engine rand(33);
	tree.agent.optimize(window, forest, window.window_cost(), rand);
	require(forest.result.batches == 1 && completed == 1 && saves == 2 && attempts == 123,
	        "forest interrupted the child schedule or annealing ignored its save interval");
	require(forest.optimizer.stop.max_steps == 123, "forest changed the annealing optimizer's budget");
	tree.validate();
}

template <typename Action> void invalid(Action action) {
	bool thrown = false;
	try { action(); } catch (const std::invalid_argument&) { thrown = true; }
	require(thrown, "invalid forest configuration was accepted");
}

void test_invalid() {
	for (int item = 0; item < 4; ++item) {
		ct::ForestOptions options;
		switch (item) {
		case 0: options.num_trees = 0; break;
		case 1: options.keep_fraction = 0.; break;
		case 2: options.keep_fraction = 1.1; break;
		case 3: options.keep_fraction = -1.; break;
		}
		invalid([&] { options.validate(); });
	}
	ct::ForestOptions options;
	options.num_trees = 3;
	options.keep_fraction = 0.5;
	require(options.num_keep() == 1, "forest survivor count must be floor, with a minimum of one");
}

} // namespace

int main() {
	try {
		test_local();
		test_small_local();
		test_population();
		test_stop_and_noop();
		test_nested();
		test_candidate_ownership();
		test_control_shortcuts();
		test_atomic_stopping();
		test_local_timeout();
		test_generic_optimizers();
		test_reference_callbacks();
		test_nested_forest_identifiers();
		test_sa_owned_stop();
		test_complete_annealing();
		test_generic_best_and_failure();
		test_invalid();
		std::cout << "Forest and local optimizer tests passed.\n";
	} catch (const std::exception& error) {
		std::cerr << "forest: " << error.what() << '\n';
		return 1;
	}
}
