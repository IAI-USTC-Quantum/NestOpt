#include "nestopt/reference_optimizer/annealing.hpp"
#include "nestopt/builders/path.hpp"
#include "tree_test_support.hpp"

#include <iostream>
#include <numeric>
#include <tuple>

namespace ct = nestopt;

namespace {

ct::AnnealingResult run_schedule(ct::Agent<>& agent, ct::TreeWindow<>& window,
    const ct::AnnealingSchedule& schedule, std::default_random_engine& rand, const TIMER::BudgetTimer& budget,
    const std::function<void(const ct::AnnealingProgress&)>& observer = {}) {
	ct::AnnealingOptimizer optimizer;
	optimizer.schedule = schedule;
	optimizer.stop.time_limit_s = budget.split({1.}).front().budget();
	if (observer)
		optimizer.callbacks.output = [&](const auto& p, const auto&, const auto&) {
			if (p.event != ct::OptimizerEvent::finish) observer(p);
		};
	agent.optimize(window, optimizer, window.window_cost(), rand);
	return optimizer.result;
}

void require(bool condition, const char* message) {
	if (!condition)
		throw std::runtime_error(message);
}

void near_log(double actual, long double physical, const char* message) {
	require(std::abs(ct::cost_domain::to_log(actual) - std::log10(physical)) < 3e-7, message);
}

ct::TensorNetwork make_network(int size) {
	ct::TensorNetwork network;
	network.node_indices.resize(size);
	for (int a = 0; a < size; ++a)
		for (int b = a + 1; b < size; ++b) {
			if (b != a + 1 && (a + b) % 3 != 0)
				continue;
			const int id = network.bond_dimensions.size();
			network.bond_dimensions.push_back(2 + (3 * a + b) % 4);
			network.node_indices[a].push_back(id);
			network.node_indices[b].push_back(id);
		}
	// Parallel and dangling indices must survive every rotation.
	const int parallel = network.bond_dimensions.size();
	network.bond_dimensions.push_back(3);
	network.node_indices[0].push_back(parallel);
	network.node_indices[1].push_back(parallel);
	const int dangling = network.bond_dimensions.size();
	network.bond_dimensions.push_back(7);
	network.node_indices[0].push_back(dangling);
	return network;
}

void build_path(TestTree<ct::TensorNetwork>& tree, int size) {
	std::vector<int> order(size);
	std::iota(order.begin(), order.end(), 0);
	std::default_random_engine rand(1);
	tree.agent.build_tree(ct::NonPreprocess{}, ct::PathBuilder<int>(order), rand);
}

long double dimension_product(const std::vector<int>& indices, const ct::FlatEdges& edges) {
	long double product = 1.;
	for (int index : indices) {
		const long double weight = edges.edge_weight[index];
		product *= ct::cost_domain::is_linear ? weight * weight : std::pow(10.L, weight);
	}
	return product;
}

struct Reference {
	std::vector<int> indices;
	long double cost;
	long double peak;
};

// Independent arithmetic on physical dimensions checks both storage domains.
Reference check_tree(const ct::TreeNode* node, const ct::FlatEdges& edges) {
	if (node->is_leaf())
		return {node->val.flat_inds, 0., dimension_product(node->val.flat_inds, edges)};
	const auto left = check_tree(node->left_child, edges);
	const auto right = check_tree(node->right_child, edges);
	std::vector<int> all, boundary;
	std::set_union(left.indices.begin(), left.indices.end(), right.indices.begin(), right.indices.end(),
	               std::back_inserter(all));
	std::set_symmetric_difference(left.indices.begin(), left.indices.end(), right.indices.begin(), right.indices.end(),
	                              std::back_inserter(boundary));
	const auto local = dimension_product(all, edges);
	const auto weight = dimension_product(boundary, edges);
	const auto cost = left.cost + right.cost + local;
	const auto peak = std::max({left.peak, right.peak, weight});
	require(boundary == node->val.flat_inds, "rotation changed a boundary incorrectly");
	near_log(node->val.this_cost, local, "local contraction cost mismatch");
	near_log(node->val.contraction_cost, cost, "aggregate contraction cost mismatch");
	require(std::abs(ct::cost_domain::weight_score_to_log(node->val.hist_max_weight) - std::log10(peak)) < 3e-7,
	        "aggregate memory mismatch");
	return {boundary, cost, peak};
}

bool same_value(const ct::NodeValue& a, const ct::NodeValue& b) {
	return a.tensor_id == b.tensor_id && a.exact_free == b.exact_free && a.flat_inds == b.flat_inds &&
	       a.this_cost == b.this_cost && a.this_weight == b.this_weight &&
	       a.contraction_cost == b.contraction_cost && a.hist_max_weight == b.hist_max_weight &&
	       a.children_num == b.children_num && a.leaf_num == b.leaf_num;
}

void test_rotation() {
	TestTree<ct::TensorNetwork> tree(make_network(9));
	build_path(tree, 9);
	auto window = tree.global_window();
	// Exercise both orientations of the selected internal edge.
	for (std::size_t i = 0; i < window.internal_nodes->size(); i += 2) {
		auto* node = window.internal_nodes->at(i);
		node->set_children(node->right_child, node->left_child);
	}
	operations(window).fix_cost();
	const auto nodes = *window.internal_nodes;
	const auto leaves = *window.leaves;
	const auto original_path = tree.agent.compact_tree().contractions;
	ct::ThreeSubtreeRotation proposal;
	int valid = 0, invalid = 0;
	for (bool connected : {true, false}) {
		for (auto* lower : nodes) {
			if (lower == window.root)
				continue;
			for (bool side : {true, false}) {
				std::vector<ct::TreeNode> before;
				for (auto* node : nodes)
					before.push_back(*node);
				const bool success = ct::propose_three_subtree_rotation(lower, side, window.flat_edges, connected, proposal);
				for (std::size_t i = 0; i < nodes.size(); ++i)
					require(same_value(nodes[i]->val, before[i].val) && nodes[i]->left_child == before[i].left_child &&
					            nodes[i]->right_child == before[i].right_child && nodes[i]->parent == before[i].parent,
					        "evaluating a proposal must not modify the tree");
				if (!success) {
					++invalid;
					continue;
				}
				++valid;
				const double expected = ct::rotation_cost(proposal, window.root);
				ct::apply_three_subtree_rotation(proposal, window.root);
				tree.validate();
				const auto reference = check_tree(window.root, window.flat_edges);
				near_log(expected, reference.cost, "ancestor-path prediction mismatch");
				require(tree.agent.compact_tree().contractions != original_path, "rotation must change topology");
				require(ct::propose_three_subtree_rotation(lower, side, window.flat_edges, connected, proposal),
				        "NNI reverse proposal is missing");
				ct::apply_three_subtree_rotation(proposal, window.root);
				require(tree.agent.compact_tree().contractions == original_path, "NNI is not reversible");
				require(nodes == *window.internal_nodes && leaves == *window.leaves && window.root == tree.tree,
				        "NNI replaced window nodes");
				check_tree(window.root, window.flat_edges);
			}
		}
	}
	require(valid > 0 && invalid > 0, "rotation test must include valid and disconnected proposals");
}

void test_metropolis() {
	const double current = ct::cost_domain::cost_from_log(10.);
	const double proposed = ct::cost_domain::cost_from_log(11.);
	require(ct::metropolis_probability(proposed, current, 0.) == 1., "downhill move must be accepted");
	require(ct::metropolis_probability(current, current, 0.1) == 1., "equal-cost move must be accepted");
	require(ct::metropolis_probability(current, proposed, 0.) == 0., "zero-temperature uphill move");
	require(std::abs(ct::metropolis_probability(current, proposed, 0.5) - std::exp(-2.)) < 1e-12,
	        "Metropolis must use the log10 total-cost difference");
}

void test_fixed_temperature() {
	using Row = std::tuple<bool, bool, double, double>;
	std::vector<Row> first_trace;
	std::vector<std::pair<int, int>> first_path;
	for (int repeat = 0; repeat < 2; ++repeat) {
		TestTree<ct::TensorNetwork> tree(make_network(7));
		build_path(tree, 7);
		auto window = tree.global_window();
		ct::Rotation3Optimizer sa;
		sa.temperature = 1000.;
		sa.stop.max_steps = 500;
		std::vector<Row> trace;
		double best = tree.agent.tree_cost();
		sa.callbacks.output = [&](const ct::Rotation3Update& update, const auto&, const auto&) {
			if (update.event == ct::OptimizerEvent::finish) return;
			require(update.temperature == 1000., "single-temperature SA cooled internally");
			require(update.step == trace.size(), "incorrect fixed-temperature update count");
			require(update.current_cost == tree.agent.tree_cost(), "observer sees stale aggregate cost");
			best = std::min(best, update.current_cost);
			trace.emplace_back(update.proposed, update.accepted, update.current_cost, update.proposed_cost);
			check_tree(window.root, window.flat_edges);
		};
		std::default_random_engine rand(45);
		tree.agent.optimize(window, sa, window.window_cost(), rand);
		require(sa.stats.attempted == 500 && trace.size() == 501, "SA did not run the requested attempts");
		require(sa.stats.uphill_accepted > 0, "high-temperature test must accept uphill moves");
		require(sa.final_cost == tree.agent.tree_cost() && best < sa.final_cost,
		        "fixed-temperature SA must continue from its last state, not restore its best");
		tree.validate();
		if (repeat == 0) {
			first_trace = trace;
			first_path = tree.agent.compact_tree().contractions;
		} else {
			require(trace == first_trace && first_path == tree.agent.compact_tree().contractions,
			        "fixed seeds do not reproduce SA");
		}
	}
}

void test_schedule() {
	TestTree<ct::TensorNetwork> tree(make_network(7));
	build_path(tree, 7);
	auto window = tree.global_window();
	const auto initial_path = tree.agent.compact_tree().contractions;
	ct::AnnealingSchedule schedule;
	schedule.initial_temperature = 1.;
	schedule.final_temperature = 0.001;
	schedule.temperature_steps = 4;
	TIMER::BudgetTimer budget(0.04);
	std::default_random_engine rand(17);
	double best = tree.agent.tree_cost();
	std::size_t starts = 0, ends = 0, completed_updates = 0;
	auto previous_end = TIMER::BudgetTimer::Clock::now();
	std::vector<std::pair<int, int>> best_path = initial_path;
	auto last_path = initial_path;
	const auto result = run_schedule(tree.agent, window, schedule, rand, budget,
	    [&](const ct::AnnealingProgress& progress) {
		    const auto& update = progress.update;
		    require(progress.total_steps == completed_updates + update.step,
		            "schedule has incorrect total-update numbering");
		    require(std::abs(update.temperature - std::pow(0.1, progress.temperature_step)) < 1e-12,
		            "incorrect geometric temperature schedule");
		    if (!progress.temperature_finished && update.step == 0) {
			    ++starts;
			    require(tree.agent.compact_tree().contractions == last_path,
			            "cooling must continue from the last state of the previous temperature");
		    }
		    if (progress.temperature_finished) {
			    const auto now = TIMER::BudgetTimer::Clock::now();
			    require(std::chrono::duration<double>(now - previous_end).count() >= 0.009,
			            "temperature did not receive its share of the time budget");
			    previous_end = now;
			    completed_updates += update.step;
			    ++ends;
		    }
		    last_path = tree.agent.compact_tree().contractions;
		    if (update.current_cost < best) {
			    best = update.current_cost;
			    best_path = tree.agent.compact_tree().contractions;
		    }
		    require(progress.best_cost == best, "best-so-far missed an intermediate state");
	    });
	require(starts == 4 && ends == 4 && result.stats.attempted == completed_updates && completed_updates > 0,
	        "temperature or total-update count mismatch");
	require(tree.agent.compact_tree().contractions == best_path && result.best_cost == best &&
	            tree.agent.tree_cost() == best && best <= result.initial_cost,
	        "schedule failed to restore the global best tree");
	check_tree(window.root, window.flat_edges);
	TIMER::BudgetTimer expired(0.);
	starts = ends = 0;
	const auto unchanged = run_schedule(tree.agent, window, schedule, rand, expired,
	    [&](const ct::AnnealingProgress& progress) {
		    require(progress.update.step == 0, "expired temperature budget performed updates");
		    if (progress.temperature_finished)
			    ++ends;
		    else
			    ++starts;
	    });
	require(starts == 4 && ends == 4 && unchanged.stats.attempted == 0 &&
	            tree.agent.compact_tree().contractions == best_path, "zero-budget cooling changed the tree");
}

void test_step_schedule() {
	TestTree<ct::TensorNetwork> tree(make_network(7));
	build_path(tree, 7);
	auto window = tree.global_window();
	ct::AnnealingSchedule schedule;
	schedule.mode = ct::AnnealingMode::fixed_steps_per_temperature;
	schedule.initial_temperature = 1.;
	schedule.cooling_factor = 0.9;
	schedule.updates_per_temperature = 12;
	schedule.temperature_steps = 1;
	schedule.final_temperature = 0.95;
	std::default_random_engine rand(17);
	double best = tree.agent.tree_cost();
	auto best_path = tree.agent.compact_tree().contractions;
	auto previous_path = best_path;
	std::vector<std::size_t> batches;
	std::size_t starts = 0, completed_updates = 0;
	const auto result = run_schedule(tree.agent, window, schedule, rand, TIMER::BudgetTimer(0.04),
	    [&](const ct::AnnealingProgress& progress) {
		    const auto& update = progress.update;
		    require(progress.total_steps == completed_updates + update.step,
		            "fixed-step schedule has incorrect total-update numbering");
		    require(std::abs(update.temperature - std::pow(0.9, progress.temperature_step)) < 1e-12,
		            "fixed-step schedule did not use its cooling factor");
		    if (!progress.temperature_finished && update.step == 0) {
			    require(progress.temperature_step == starts++, "fixed-step schedule skipped a temperature");
			    require(tree.agent.compact_tree().contractions == previous_path,
			            "fixed-step cooling did not continue from the previous final state");
		    }
		    if (progress.temperature_finished) {
			    batches.push_back(update.step);
			    completed_updates += update.step;
		    }
		    previous_path = tree.agent.compact_tree().contractions;
		    if (update.current_cost < best) {
			    best = update.current_cost;
			    best_path = previous_path;
		    }
		    require(progress.best_cost == best, "fixed-step schedule missed an intermediate best");
	    });
	require(starts == batches.size() && batches.size() > 2,
	        "fixed-step cooling stopped at temperature_steps or final_temperature");
	for (std::size_t i = 0; i + 1 < batches.size(); ++i)
		require(batches[i] == schedule.updates_per_temperature, "an intermediate temperature did not run its fixed steps");
	require(batches.back() <= schedule.updates_per_temperature && result.stats.attempted == completed_updates,
	        "fixed-step schedule has incorrect batch or total counts");
	require(tree.agent.compact_tree().contractions == best_path && result.best_cost == best && tree.agent.tree_cost() == best,
	        "fixed-step schedule did not restore its best tree");
	check_tree(window.root, window.flat_edges);

	// The global deadline can interrupt a single long temperature batch.
	schedule.updates_per_temperature = std::numeric_limits<std::size_t>::max();
	std::size_t ends = 0;
	const auto partial = run_schedule(tree.agent, window, schedule, rand, TIMER::BudgetTimer(0.01),
	    [&](const ct::AnnealingProgress& progress) {
		    require(progress.temperature_step == 0, "an incomplete temperature batch cooled prematurely");
		    ends += progress.temperature_finished;
	    });
	require(ends == 1 && partial.stats.attempted > 0 && partial.stats.attempted < schedule.updates_per_temperature,
	        "global deadline failed to interrupt the temperature batch");
	check_tree(window.root, window.flat_edges);

	const auto saved_path = tree.agent.compact_tree().contractions;
	const auto saved_rand = rand;
	TIMER::BudgetTimer expired(1.);
	expired.start(TIMER::BudgetTimer::Clock::now() - std::chrono::seconds(2));
	const auto unchanged = run_schedule(tree.agent, window, schedule, rand, expired);
	require(unchanged.stats.attempted == 0 && unchanged.initial_cost == tree.agent.tree_cost() &&
	            unchanged.best_cost == tree.agent.tree_cost() && rand == saved_rand &&
	            tree.agent.compact_tree().contractions == saved_path,
	        "fixed-step schedule restarted an already exhausted budget");
}

void test_small_exact_result() {
	ct::TensorNetwork network;
	network.bond_dimensions = {2, 16};
	network.node_indices = {{0}, {0, 1}, {1}};
	TestTree<ct::TensorNetwork> tree(network);
	build_path(tree, 3);
	auto window = tree.global_window();
	ct::Rotation3Optimizer sa;
	sa.temperature = 0.;
	sa.stop.max_steps = 200;
	std::default_random_engine rand(8);
	tree.agent.optimize(window, sa, window.window_cost(), rand);
	// The three trees cost 48, 34 and 64 (the last one uses an outer product).
	near_log(sa.final_cost, 34.L, "three-tensor SA did not reach the known optimum");
	require(sa.stats.uphill_accepted == 0 && sa.stats.proposed < sa.stats.attempted,
	        "zero-temperature or connectivity restriction failed");
}

void test_nested_frontier() {
	TestTree<ct::TensorNetwork> tree(make_network(12));
	build_path(tree, 12);
	auto global = tree.global_window();
	std::default_random_engine rand(11);
	TestOptimizer outer{[&](auto& agent) {
		auto* root = global.root->left_child;
		std::vector<ct::TreeNode*> leaves{root};
		while (leaves.size() < 4) {
			auto* node = leaves.front();
			leaves.front() = node->left_child;
			leaves.push_back(node->right_child);
		}
		ct::TreeWindow sub(tree, root, leaves);
		std::vector<std::pair<ct::TreeNode*, ct::TreeNode>> frozen;
		for (auto* leaf : leaves)
			tree::traverse(leaf, [&](auto* node) { frozen.emplace_back(node, *node); });
		agent.available_nodes(4);
		ct::Rotation3Optimizer sa;
		sa.stop.max_steps = 100;
		agent.optimize(sub, sa, sub.window_cost(), rand);
		require(agent.view() == &global && root->val.leaf_num == 11, "SA failed to restore parent counts/view");
		for (const auto& [node, saved] : frozen)
			require(same_value(node->val, saved.val) && node->left_child == saved.left_child &&
			            node->right_child == saved.right_child, "SA entered an opaque frontier subtree");
		std::unordered_set<ct::TreeNode*> expected, actual;
		for (auto* node : *global.internal_nodes)
			if (node->val.leaf_num >= 3)
				expected.insert(node);
		for (auto* node : agent.available_nodes(4))
			actual.insert(node);
		require(actual == expected, "SA failed to update the enclosing candidate list");
		agent.fix_ancestors(sub);
		check_tree(global.root, global.flat_edges);
	}};
	tree.agent.optimize(global, outer, global.window_cost(), rand);
	tree.validate();
}

template <typename Function> void invalid(Function&& function) {
	bool thrown = false;
	try { function(); } catch (const std::invalid_argument&) { thrown = true; }
	require(thrown, "invalid annealing parameter was accepted");
}

void test_invalid_and_small_windows() {
	ct::AnnealingSchedule schedule;
	schedule.temperature_steps = 0;
	invalid([&] { schedule.validate(); });
	schedule.temperature_steps = 1;
	schedule.final_temperature = 1.;
	invalid([&] { schedule.validate(); });
	schedule.final_temperature = 0.;
	invalid([&] { schedule.validate(); });
	schedule.final_temperature = 0.01;
	schedule.temperature_steps = 2;
	auto steps = schedule;
	steps.mode = ct::AnnealingMode::fixed_steps_per_temperature;
	steps.updates_per_temperature = 0;
	invalid([&] { steps.validate(); });
	steps.updates_per_temperature = 12;
	for (double factor : {0., -0.1, 1., 1.1}) {
		steps.cooling_factor = factor;
		invalid([&] { steps.validate(); });
	}
	steps.cooling_factor = 0.9;
	steps.final_temperature = 0.;
	steps.temperature_steps = 0;
	steps.validate();
	steps.mode = static_cast<ct::AnnealingMode>(-1);
	invalid([&] { steps.validate(); });
	for (int size : {1, 2}) {
		ct::TensorNetwork network;
		network.node_indices.resize(size);
		if (size == 2) {
			network.bond_dimensions = {2};
			network.node_indices = {{0}, {0}};
		}
		TestTree<ct::TensorNetwork> tree(network);
		build_path(tree, size);
		auto window = tree.global_window();
		const auto before = tree.agent.compact_tree().contractions;
		ct::Rotation3Optimizer sa;
		sa.stop.max_steps = 10;
		std::default_random_engine rand(0);
		TIMER::BudgetTimer unlimited;
		invalid([&] { run_schedule(tree.agent, window, schedule, rand, unlimited); });
		require(!tree.agent.optimize(window, sa, window.window_cost(), rand), "tiny window cannot rotate");
		require(sa.stats.attempted == 10 && sa.stats.proposed == 0 &&
		            before == tree.agent.compact_tree().contractions, "tiny-window handling failed");
		sa.temperature = -1.;
		invalid([&] { tree.agent.optimize(window, sa, window.window_cost(), rand); });
	}
	TestTree<ct::TensorNetwork> disconnected(make_network(4));
	std::default_random_engine rand(0);
	load_tree(disconnected.agent, ct::CompactTree{{{0, 2}, {0, 1}, {0, 3}}, {}});
	auto window = disconnected.global_window();
	ct::Rotation3Optimizer sa;
	sa.stop.max_steps = 10;
	invalid([&] { disconnected.agent.optimize(window, sa, window.window_cost(), rand); });
	disconnected.agent.set_connected_nodes_only(false);
	invalid([&] { disconnected.agent.optimize(window, sa, window.window_cost(), rand); });
	sa.connected = false;
	disconnected.agent.optimize(window, sa, window.window_cost(), rand);
	check_tree(window.root, window.flat_edges);
}

} // namespace

int main() {
	try {
		test_rotation();
		test_metropolis();
		test_fixed_temperature();
		test_schedule();
		test_step_schedule();
		test_small_exact_result();
		test_nested_frontier();
		test_invalid_and_small_windows();
		std::cout << "rotation and simulated annealing tests passed\n";
	} catch (const std::exception& error) {
		std::cerr << error.what() << '\n';
		return 1;
	}
}
