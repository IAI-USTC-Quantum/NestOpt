#include "../source/run_common.hpp"
#include "nestopt/reference_optimizer/forest.hpp"
#include "nestopt/reference_optimizer/local.hpp"
#include "nestopt/reference_optimizer/annealing.hpp"
#include "nestopt/builders/path.hpp"
#include "nestopt/optimizers/ordered.hpp"
#include "nestopt/window/root_choosers/random.hpp"

#include <numeric>
#include <sstream>

namespace ct = nestopt;

namespace {

ct::AnnealingResult run_schedule(ct::Agent<>& agent, ct::TreeWindow<>& window,
    const ct::AnnealingSchedule& schedule, std::default_random_engine& rand, const TIMER::BudgetTimer& budget,
    const std::function<void(const ct::AnnealingProgress&)>& observer = {}) {
	ct::AnnealingOptimizer optimizer;
	optimizer.schedule = schedule;
	optimizer.schedule.cooling_factor = std::pow(schedule.final_temperature / schedule.initial_temperature, 1. / 999.);
	optimizer.best_policy = ct::AnnealingBestPolicy::restore;
	optimizer.stop = {1000, budget.split({1.}).front().budget()};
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

void near(double a, double b) {
	require(std::abs(a - b) < 1e-7 * std::max({1., std::abs(a), std::abs(b)}), "cost mismatch");
}

template <typename Action> void rejects(Action action) {
	bool failed = false;
	try { action(); } catch (const std::logic_error&) { failed = true; }
	require(failed, "invalid component operation was accepted");
}

ct::TensorNetwork network(bool open = false) {
	ct::TensorNetwork result{ct::TensorNetwork::Scale::linear, {2, 16, 3, 9}, {},
	                         {{0}, {0, 1}, {1}, {2}, {2, 3}, {3}, {}}};
	if (open) {
		result.bond_dimensions.insert(result.bond_dimensions.end(), {7, 11});
		result.node_indices[0].push_back(4);
		result.node_indices[3].push_back(5);
	}
	return result;
}

std::unique_ptr<ct::Tree<>> initial_tree(bool open = false) {
	auto tree = std::make_unique<ct::Tree<>>(network(open));
	tree->load_tree({{{0, 1}, {0, 2}, {3, 4}, {3, 5}, {0, 3}, {0, 6}}, {}});
	return tree;
}

ct::NodeValue reconstructed(const ct::TreeNode* node, const ct::FlatEdges& edges) {
	if (node->is_leaf())
		return node->val;
	ct::NodeValue result;
	ct::contract_value(result, reconstructed(node->left_child, edges), reconstructed(node->right_child, edges), edges);
	near(result.contraction_cost, node->val.contraction_cost);
	near(result.hist_max_weight, node->val.hist_max_weight);
	return result;
}

struct Rebuild : ct::CountedOptimizer {
	ct::BiPathBuilder<int> builder{{{1, 2}, {1, 0}}};
	bool run(ct::Agent<>& agent, double, std::default_random_engine& random) {
		auto* component = agent.component_root();
		agent.rebuild_window(builder, random);
		agent.fix_cost(true);
		require(agent.component_root() == component, "window rebuild changed the component root");
		return true;
	}
};

struct Inspect : ct::CountedOptimizer {
	std::function<void(ct::Agent<>&)> action;
	explicit Inspect(std::function<void(ct::Agent<>&)> action) : action(std::move(action)) {}
	bool run(ct::Agent<>& agent, double, std::default_random_engine&) {
		action(agent);
		return false;
	}
};

struct FreezeFirstPair {
	template <typename Net, typename Absorb, typename Contract>
	void run(Net& lat, Absorb&& absorb, Contract&& contract) const {
		lat.absorb(0, 1, absorb, contract);
	}
};

void test_repair_preserves_preprocessing() {
	for (bool physical_frontier : {false, true}) {
		ct::Tree tree(ct::TensorNetwork{ct::TensorNetwork::Scale::linear, {2, 3, 5}, {},
		                              {{0}, {0, 1}, {1, 2}, {2}}});
		ct::Agent agent;
		agent.work_on(tree);
		std::default_random_engine random(15);
		agent.build_tree(FreezeFirstPair{}, ct::BiPathBuilder<int>{{{0, 3}, {0, 2}}}, random);
		auto* const frozen = tree.working_lat.at(0).val;
		const auto copy = *frozen;
		const auto before = tree.preprocessing_summary();
		auto window = physical_frontier ? tree.global_window() : tree.preprocessed_window();
		require(ct::prepare_connected_search(agent, window, random), "preprocessed input was not repaired");
		require(tree.is_component_separated(), "preprocessed component still contains an outer product");
		require(tree.working_lat.at(0).val == frozen && frozen->left_child == copy.left_child &&
		            frozen->right_child == copy.right_child && frozen->val.flat_inds == copy.val.flat_inds &&
		            frozen->val.this_cost == copy.val.this_cost && frozen->val.contraction_cost == copy.val.contraction_cost,
		        "repair changed frozen preprocessing");
		const auto after = tree.preprocessing_summary();
		require(after.contractions == before.contractions, "repair changed the frozen contraction count");
		near(after.total_cost, before.total_cost);
		agent.validate(window);
		tree.validate();
		reconstructed(tree.tree, tree.flat_edges);
	}
}

void test_binding_and_cost(bool open) {
	auto tree = initial_tree(open);
	const auto roots = tree->component_roots();
	require(roots.size() == 3 && roots.back() == tree->leaves[6], "incorrect component roots");
	auto windows = tree->component_windows();
	require(windows[0].leaves->size() == 3 && windows[1].leaves->size() == 3 &&
	            windows[2].leaves->size() == 1, "incorrect component frontiers");
	require(*windows[0].leaves == std::vector<ct::TreeNode*>{tree->leaves[0], tree->leaves[1], tree->leaves[2]},
	        "component frontier order changed");
	ct::Agent agent;
	agent.work_on(*tree, roots[0]);
	require(agent.component_root() == roots[0] && agent.component_scoped(), "component binding missing");
	near(agent.component_cost(), roots[0]->val.contraction_cost);
	const auto untouched = roots[1]->val.contraction_cost;
	auto* top_left = tree->tree->left_child;
	auto* top_right = tree->tree->right_child;
	const auto above = top_left->val.this_cost;
	auto global = tree->preprocessed_window();
	const auto saved = agent.back_up(global);
	Rebuild optimizer;
	std::default_random_engine random(17);
	Inspect nested{[&](auto& current) {
		auto* parent_view = current.view();
		auto* pair = roots[0]->left_child;
		ct::TreeWindow child(*tree, pair, {pair->left_child, pair->right_child});
		Inspect inspect{[&](auto& inner) {
			require(inner.component_root() == roots[0] && inner.view()->root == pair,
			        "nested window changed the component boundary");
			rejects([&] { inner.work_on(*tree, roots[1]); });
			rejects([&] { inner.restore(global, saved); });
		}};
		current.optimize(child, inspect, child.window_cost(), random);
		require(current.view() == parent_view && current.component_root() == roots[0],
		        "nested return did not restore the view");
	}};
	agent.optimize(windows[0], nested, windows[0].window_cost(), random);
	rejects([&] { agent.optimize(windows[1], optimizer, windows[1].window_cost(), random); });
	rejects([&] { agent.optimize(global, optimizer, global.window_cost(), random); });
	rejects([&] { agent.work_on(*tree, tree->tree); });
	auto foreign = initial_tree();
	rejects([&] { agent.work_on(*tree, foreign->component_roots()[0]); });
	require(agent.component_root() == roots[0] && !agent.view(), "failed binding changed the Agent");
	agent.optimize(windows[0], optimizer, windows[0].window_cost(), random);
	require(tree->component_roots() == roots && roots[1]->val.contraction_cost == untouched,
	        "component optimization changed another component");
	require(tree->tree->left_child == top_left && tree->tree->right_child == top_right &&
	            top_left->val.this_cost == above, "component optimization changed top-level merges");
	if (!open) {
		near(ct::cost_domain::to_log(agent.component_cost()), std::log10(34.));
		near(ct::cost_domain::to_log(agent.tree_cost()), std::log10(72.));
	}
	reconstructed(tree->tree, tree->flat_edges);
	agent.work_on(*tree, roots[1]);
	require(agent.component_root() == roots[1], "same-tree rebinding kept the old component");
	near(agent.component_cost(), untouched);
	agent.restore(global, saved);
	agent.fix_ancestors(global);
	reconstructed(tree->tree, tree->flat_edges);
	std::stringstream snapshot;
	tree->write(snapshot);
	auto loaded = ct::Tree<>::read(snapshot);
	loaded->fix_cost();
	require(loaded->compact_tree().contractions == tree->compact_tree().contractions, "Tree load changed the path");
	const auto loaded_roots = loaded->component_roots();
	agent.work_on(*loaded, loaded_roots[1]);
	require(agent.component_root() == loaded_roots[1], "loaded component binding is stale");
	loaded.reset();
	require(!agent.has_tree() && !agent.component_root(), "destroying the Tree left a dangling binding");
}

void test_preprocessing_and_slicing() {
	ct::Tree tree(network());
	ct::Agent agent;
	std::default_random_engine random(3);
	agent.work_on(tree);
	agent.build_tree(ct::Preprocess<int>{}, ct::RandomBuilder{}, random);
	require(tree.is_component_separated(), "preprocessing lost separated components");
	auto whole = tree.preprocessed_window();
	ct::prepare_connected_search(agent, whole, random);
	agent.validate(whole);
	reconstructed(tree.tree, tree.flat_edges);
	auto windows = tree.component_windows();
	require(windows.size() == 3 && windows[0].leaves->size() == 1, "preprocessed components were lost");
	agent.work_on(tree, windows[0].root);
	require(windows[0].window_cost() == ct::cost_domain::additive_zero(), "frozen frontier counted as an update");
	require(agent.component_cost() != ct::cost_domain::additive_zero(), "component cost omitted preprocessing");
	tree.clear();
	require(!agent.component_root(), "clear left a stale component root");
	rejects([&] { agent.component_cost(); });

	ct::Tree pair(ct::TensorNetwork{ct::TensorNetwork::Scale::linear, {2}, {}, {{0}, {0}}});
	pair.load_tree({{{0, 1}}, {}});
	agent.work_on(pair, pair.tree);
	auto before = pair.preprocessed_window();
	require(agent.is_connected(pair.tree), "unsliced pair should be connected");
	agent.slice();
	require(!agent.is_connected(pair.tree), "slicing kept stale connectivity");
	require(!agent.component_root() && pair.component_roots().size() == 2, "slice did not invalidate the component binding");
	require(pair.is_component_separated(), "sliced pair should be two separated singleton components");
	Rebuild rebuild;
	rejects([&] { agent.optimize(before, rebuild, before.window_cost(), random); });
	agent.work_on(pair, pair.component_roots()[0]);
	require(agent.component_root() == pair.leaves[0], "slice components cannot be rebound");
}

void test_component_exact_costs(bool open, bool nested) {
	auto tree = initial_tree(open);
	ct::Agent agent;
	agent.work_on(*tree);
	auto windows = tree->component_windows();
	const auto roots = tree->component_roots();
	std::default_random_engine random(19);
	for (std::size_t i = 0; i < 2; ++i) {
		auto& window = windows[i];
		agent.work_on(*tree, window.root);
		const double other_cost = roots[1 - i]->val.contraction_cost;
		const double before = agent.component_cost();
		require(example::use_component_exact(agent, window), "small component missed the exact branch");
		if (nested) {
			Inspect optimizer{[&](auto& current) {
				example::optimize_component_exact(current, window, random);
				reconstructed(tree->tree, tree->flat_edges);
			}};
			agent.optimize(window, optimizer, window.window_cost(), random);
		} else {
			example::optimize_component_exact(agent, window, random);
		}
		require(!agent.view() && agent.state() == ct::Agent<>::State::idle, "exact left an active view");
		require(agent.component_cost() < before, "component exact did not improve the known bad tree");
		near(roots[1 - i]->val.contraction_cost, other_cost);
		require(tree->component_roots() == roots, "exact changed the component roots");
		reconstructed(tree->tree, tree->flat_edges);
		tree->validate();
	}
	if (!open)
		near(ct::cost_domain::to_log(agent.tree_cost()), std::log10(66.));
	agent.set_require_connected_output(false);
	require(!example::use_component_exact(agent, windows[0]), "unrestricted search took the exact shortcut");
}

void test_mixed_input(bool open) {
	ct::Tree tree(network(open));
	tree.load_tree({{{0, 3}, {0, 1}, {0, 2}, {0, 4}, {0, 5}, {0, 6}}, {}});
	const auto before = tree.compact_tree().contractions;
	rejects([&] { tree.component_roots(); });
	ct::Agent agent;
	rejects([&] { agent.work_on(tree, tree.tree); });
	require(!agent.has_tree() && tree.compact_tree().contractions == before, "mixed input was silently rewritten");
	require(!tree.is_component_separated(), "interleaved components were classified as separated");
	agent.work_on(tree);
	auto window = tree.preprocessed_window();
	std::default_random_engine random(1);
	bool called = false;
	Inspect inspect{[&](auto&) { called = true; }};
	Inspect connected_inspect{[&](auto& current) { current.validate_connected(true); called = true; }};
	rejects([&] { agent.optimize(window, connected_inspect, window.window_cost(), random); });
	require(!called && agent.state() == ct::Agent<>::State::idle && !agent.view() &&
	            tree.compact_tree().contractions == before, "invalid input changed before rejection");
	agent.set_require_connected_output(false);
	agent.optimize(window, inspect, window.window_cost(), random);
	require(called && !ct::prepare_connected_search(agent, window, random) &&
	            tree.compact_tree().contractions == before, "unrestricted mode reordered the input");
	std::stringstream snapshot;
	tree.write(snapshot);
	auto loaded = ct::Tree<>::read(snapshot);
	require(!loaded->is_component_separated(), "snapshot changed the input's separation property");
	const auto leaves = tree.leaves;
	auto* const root = tree.tree;
	const std::unordered_set<ct::TreeNode*> pool(window.internal_nodes->begin(), window.internal_nodes->end());
	const auto saved_random = random;
	agent.set_require_connected_output(true);
	require(ct::prepare_connected_search(agent, window, random), "mixed input was not repaired");
	require(tree.is_component_separated() && tree.component_roots().size() == 3,
	        "repair did not separate all components");
	require(tree.tree == root && tree.leaves == leaves &&
	            pool == std::unordered_set<ct::TreeNode*>(window.internal_nodes->begin(), window.internal_nodes->end()),
	        "repair replaced the root, leaves or internal node pool");
	require(random == saved_random, "repair consumed optimizer random numbers");
	agent.validate(window);
	tree.validate();
	reconstructed(tree.tree, tree.flat_edges);
	const auto repaired = tree.compact_tree().contractions;
	require(!ct::prepare_connected_search(agent, window, random) && tree.compact_tree().contractions == repaired,
	        "repeated preparation changed the repaired tree");
	for (auto& component : tree.component_windows())
		agent.optimize(component, connected_inspect, component.window_cost(), random);
	ct::Tree reloaded(network(open));
	reloaded.load_tree(tree.compact_tree());
	require(reloaded.is_component_separated(), "repair was lost when loading the saved path");
	near(reloaded.contraction_cost(), tree.contraction_cost());
}

void test_separation_definition() {
	ct::Tree empty(network());
	require(!empty.is_component_separated(), "unbuilt tree was classified as separated");
	for (bool open : {false, true})
		require(initial_tree(open)->is_component_separated(), "valid component tree was rejected");
	ct::TensorNetwork scalars;
	scalars.node_indices.resize(4);
	ct::Tree scalar_tree(scalars);
	scalar_tree.load_tree({{{0, 1}, {2, 3}, {0, 2}}, {}});
	require(scalar_tree.is_component_separated(), "scalar components were rejected");
	ct::Tree chain(ct::TensorNetwork{ct::TensorNetwork::Scale::linear, {2, 3}, {}, {{0}, {0, 1}, {1}}});
	chain.load_tree({{{0, 2}, {0, 1}}, {}});
	require(chain.component_roots().size() == 1 && !chain.is_component_separated(),
	        "an internal outer product followed by reconnection was accepted");
	ct::Tree connected(ct::TensorNetwork{ct::TensorNetwork::Scale::linear, {2, 3}, {}, {{0}, {0, 1}, {1}}});
	connected.load_tree({{{0, 1}, {0, 2}}, {}});
	require(connected.is_component_separated(), "connected chain contractions were rejected");
	ct::Tree sliced(ct::TensorNetwork{ct::TensorNetwork::Scale::linear, {2, 3}, {}, {{0}, {0, 1}, {1}}});
	sliced.load_tree({{{0, 1}, {0, 2}}, {{0, std::log10(2.)}}});
	require(!sliced.is_component_separated(), "slicing hid interleaved component subtrees");
	ct::Agent agent;
	std::default_random_engine random(13);
	agent.work_on(chain);
	ct::TreeWindow frozen(chain, chain.tree, {chain.tree});
	const auto before = chain.compact_tree().contractions;
	rejects([&] { ct::prepare_connected_search(agent, frozen, random); });
	require(chain.compact_tree().contractions == before, "repair modified a frozen subtree");
	for (auto* tree : {&chain, &sliced}) {
		agent.work_on(*tree);
		auto whole = tree->preprocessed_window();
		require(ct::prepare_connected_search(agent, whole, random), "internal outer product was not removed");
		require(tree->is_component_separated(), "connected/sliced input is not separated after repair");
		agent.validate(whole);
		reconstructed(tree->tree, tree->flat_edges);
	}
}

void test_repaired_top_order() {
	ct::Tree tree(ct::TensorNetwork{ct::TensorNetwork::Scale::linear, {5, 4, 3, 2, 2, 3, 7, 11}, {},
	                              {{0, 4}, {0}, {1, 5}, {1}, {2, 6}, {2}, {3, 7}, {3}}});
	tree.load_tree({{{0, 6}, {0, 4}, {0, 2}, {0, 7}, {0, 5}, {0, 3}, {0, 1}}, {}});
	ct::Agent agent;
	agent.work_on(tree);
	auto whole = tree.preprocessed_window();
	std::default_random_engine random(4);
	require(ct::prepare_connected_search(agent, whole, random), "interleaved open components were not repaired");
	const auto roots = tree.component_roots();
	require(roots.size() == 4 && tree.is_component_separated(), "open component roots are incorrect");
	ct::TreeWindow top(tree, tree.tree, roots);
	std::vector<double> sizes;
	for (const auto* node : *top.internal_nodes)
		sizes.push_back(ct::cost_domain::weight_score_to_log(node->val.this_weight));
	std::sort(sizes.begin(), sizes.end());
	for (std::size_t i = 0; i < sizes.size(); ++i)
		near(sizes[i], std::log10(std::array{6., 42., 462.}[i]));
	near(ct::cost_domain::to_log(agent.tree_cost()), std::log10(575.));
	agent.validate(whole);
	reconstructed(tree.tree, tree.flat_edges);
	require(!ct::prepare_connected_search(agent, whole, random), "repaired output order was not idempotent");
}

void test_smallest_first_merges() {
	ct::Tree tree(ct::TensorNetwork{ct::TensorNetwork::Scale::linear, {5, 4, 3, 2, 2, 3, 7, 11}, {},
	                              {{0, 4}, {0}, {1, 5}, {1}, {2, 6}, {2}, {3, 7}, {3}}});
	tree.load_tree({{{0, 1}, {2, 3}, {4, 5}, {6, 7}, {4, 6}, {2, 4}, {0, 2}}, {}});
	ct::Agent agent;
	agent.work_on(tree);
	auto whole = tree.preprocessed_window();
	const auto roots = tree.component_roots();
	auto* const global_root = tree.tree;
	const auto leaves = tree.leaves;
	const std::unordered_set<ct::TreeNode*> pool(whole.internal_nodes->begin(), whole.internal_nodes->end());
	std::vector<std::pair<ct::TreeNode*, ct::TreeNode>> saved;
	for (auto* root : roots)
		tree::traverse(root, [&](auto* node) { saved.emplace_back(node, *node); });
	std::default_random_engine random(99);
	const auto saved_random = random;
	near(ct::cost_domain::to_log(agent.tree_cost()), std::log10(835.));
	require(ct::prepare_connected_search(agent, whole, random), "poor top-level order was not rebuilt");
	near(ct::cost_domain::to_log(agent.tree_cost()), std::log10(575.));
	require(random == saved_random, "deterministic top merge consumed random numbers");
	require(tree.tree == global_root && tree.leaves == leaves && tree.component_roots() == roots &&
	            tree.is_component_separated(), "top merge changed component or global roots");
	require(pool == std::unordered_set<ct::TreeNode*>(whole.internal_nodes->begin(), whole.internal_nodes->end()),
	        "top merge replaced the internal node pool");
	for (const auto& [node, copy] : saved) {
		const auto& a = node->val;
		const auto& b = copy.val;
		require(node->left_child == copy.left_child && node->right_child == copy.right_child &&
		            a.tensor_id == b.tensor_id && a.exact_free == b.exact_free && a.flat_inds == b.flat_inds &&
		            a.this_weight == b.this_weight && a.this_cost == b.this_cost &&
		            a.hist_max_weight == b.hist_max_weight && a.contraction_cost == b.contraction_cost &&
		            a.children_num == b.children_num && a.leaf_num == b.leaf_num,
		        "top merge modified a connected component");
		if (std::find(roots.begin(), roots.end(), node) == roots.end())
			require(node->parent == copy.parent, "top merge moved a component-internal parent");
	}
	ct::TreeWindow top(tree, tree.tree, roots);
	std::vector<double> sizes;
	for (const auto* node : *top.internal_nodes)
		sizes.push_back(ct::cost_domain::weight_score_to_log(node->val.this_weight));
	std::sort(sizes.begin(), sizes.end());
	for (std::size_t i = 0; i < sizes.size(); ++i)
		near(sizes[i], std::log10(std::array{6., 42., 462.}[i]));
	agent.validate(whole);
	reconstructed(tree.tree, tree.flat_edges);
	const auto path = tree.compact_tree().contractions;
	require(!ct::prepare_connected_search(agent, whole, random) && tree.compact_tree().contractions == path,
	        "repeated top merge was not idempotent");
	agent.work_on(tree, roots[0]);
	rejects([&] { ct::prepare_connected_search(agent, whole, random); });
}

void test_searches() {
	for (bool forest : {false, true}) {
		auto tree = initial_tree();
		auto windows = tree->component_windows();
		const auto roots = tree->component_roots();
		ct::Agent agent;
		agent.work_on(*tree, roots[0]);
		std::default_random_engine random(14);
		if (forest) {
			ct::ForestOptimizer optimizer{ct::LocalOptimizer<>{}};
			optimizer.options.num_trees = 3;
			optimizer.optimizer.size = 3;
			optimizer.optimizer.stop.max_steps = 4;
			optimizer.stop = {6, {}};
			optimizer.callbacks.output = [&](const auto&, const ct::Agent<>& candidate, const auto&) {
				require(candidate.component_scoped() && candidate.component_root() != candidate.tree().tree,
				        "forest candidate lost its component boundary");
				reconstructed(candidate.tree().tree, candidate.tree().flat_edges);
			};
			agent.optimize(windows[0], optimizer, windows[0].window_cost(), random);
		} else {
			ct::AnnealingSchedule schedule;
			TIMER::BudgetTimer budget(0.02);
			const auto result = run_schedule(agent, windows[0], schedule, random, budget);
			require(result.stats.attempted > 0, "SA performed no updates");
		}
		near(ct::cost_domain::to_log(agent.component_cost()), std::log10(34.));
		near(ct::cost_domain::to_log(agent.tree_cost()), std::log10(72.));
		require(tree->component_roots() == roots, "search moved component roots");
		reconstructed(tree->tree, tree->flat_edges);
	}
}

void test_component_windows() {
	auto tree = initial_tree();
	ct::Agent agent;
	agent.work_on(*tree);
	auto whole = tree->preprocessed_window();
	const auto roots = tree->component_roots();
	std::default_random_engine random(15);
	for (auto& component : tree->component_windows()) {
		if (component.leaves->size() < 3) continue;
		Inspect check{[&](auto& current) {
		require(current.view()->connected, "component window has a false input tag");
		const auto& available = current.available_nodes(3);
		require(available.size() == 1 && available.front() == component.root,
		        "component search selected a root outside its window");
		ct::RandomRootChooser chooser;
		ct::RandomExpander expander;
		ct::ExactOptimizer exact;
		exact.randomness = 0.;
		for (int step = 0; step < 40; ++step) {
			auto [sub, cost] = current.choose_sub_window(chooser, expander, 3, random);
			require(sub.connected && sub.root == component.root && sub.leaves->size() == 3,
			        "selected window did not inherit its component tag");
			current.optimize(sub, exact, cost, random);
		}
		current.fix_cost(true);
	}};
		agent.optimize(component, check, component.window_cost(), random);
	}
	require(tree->component_roots() == roots, "component search changed top-level merges");
	reconstructed(tree->tree, tree->flat_edges);
	agent.set_require_connected_output(false);
	Inspect unrestricted{[&](auto& current) {
		require(current.available_nodes(3).size() == 4, "candidate list still filters disconnected roots");
	}};
	agent.optimize(whole, unrestricted, whole.window_cost(), random);
	ct::ExactOptimizer exact;
	ct::AnnealingOptimizer sa;
	ct::AnnealingSchedule schedule;
	TIMER::BudgetTimer budget(0.02);
	ct::ForestOptimizer forest{ct::LocalOptimizer<>{}};
	forest.stop = {2, {}};
	rejects([&] { agent.optimize(whole, exact, whole.window_cost(), random); });
	rejects([&] { agent.optimize(whole, sa, whole.window_cost(), random); });
	rejects([&] { run_schedule(agent, whole, schedule, random, budget); });
	rejects([&] { agent.optimize(whole, forest, whole.window_cost(), random); });
	schedule.connected = false;
	run_schedule(agent, whole, schedule, random, budget);
	forest.optimizer.exact.connected = false;
	forest.optimizer.size = 3;
	forest.options.num_trees = 2;
	forest.optimizer.stop.max_steps = 2;
	forest.callbacks.output = [&](const auto&, const ct::Agent<>& candidate, const auto&) {
		require(!candidate.require_connected_output(), "forest lost the all-node switch");
	};
	agent.optimize(whole, forest, whole.window_cost(), random);
	reconstructed(tree->tree, tree->flat_edges);
}

void test_connectivity_is_not_last_merge() {
	ct::Tree chain(ct::TensorNetwork{ct::TensorNetwork::Scale::linear, {2, 3}, {}, {{0}, {0, 1}, {1}}});
	chain.load_tree({{{0, 2}, {0, 1}}, {}});
	ct::Agent agent;
	agent.work_on(chain);
	require(!agent.is_connected(chain.tree->left_child) && agent.is_connected(chain.tree),
	        "a connecting tensor did not reconnect an outer-product child");
	ct::Tree mixed(ct::TensorNetwork{ct::TensorNetwork::Scale::linear, {2}, {}, {{0}, {}, {0}}});
	mixed.load_tree({{{0, 1}, {0, 2}}, {}});
	agent.work_on(mixed);
	require(ct::share_index(mixed.tree->left_child->val, mixed.tree->right_child->val, mixed.flat_edges) &&
	            !agent.is_connected(mixed.tree), "one shared index hid a disconnected descendant");
}

void test_window_tags() {
	for (bool repair_parent : {false, true}) {
		ct::Tree tree(ct::TensorNetwork{ct::TensorNetwork::Scale::linear, {2, 3}, {}, {{0}, {0, 1}, {1}}});
		tree.load_tree({{{0, 1}, {0, 2}}, {}});
		ct::Agent agent;
		agent.work_on(tree);
		auto outer = tree.global_window(), middle = outer, child = outer;
		std::default_random_engine random(19);
		Inspect outer_call{[&](auto& current) {
			Inspect middle_call{[&](auto& nested) {
				require(middle.parent == &outer, "missing direct parent pointer");
				Inspect degrade{[&](auto&) {
					require(child.parent == &middle && child.connected, "child did not inherit the parent tag");
					child.connected = false;
					require(middle.connected && outer.connected, "tag propagated before the child returned");
				}};
				nested.optimize(child, degrade, child.window_cost(), random);
				require(!middle.connected && outer.connected && !child.parent, "child did not degrade just its direct parent");
				Inspect repair_child{[&](auto& inner) {
					require(!child.connected, "child of false parent was reclassified from its actual topology");
					inner.reorder_connected();
					require(child.connected && !middle.connected && outer.connected, "child repair upgraded an ancestor");
				}};
				nested.optimize(child, repair_child, child.window_cost(), random);
				require(!middle.connected && outer.connected, "true child upgraded its false parent on return");
				ct::ExactOptimizer exact;
				ct::OrderedOptimizer ordered;
				rejects([&] { nested.optimize(child, exact, child.window_cost(), random); });
				rejects([&] { nested.optimize(child, ordered, child.window_cost(), random); });
				if (repair_parent) nested.reorder_connected();
			}};
			current.optimize(middle, middle_call, middle.window_cost(), random);
			require(outer.connected == repair_parent && !middle.parent, "parent did not publish its final tag on return");
		}};
		agent.optimize(outer, outer_call, outer.window_cost(), random);
		require(outer.connected && !outer.parent && tree.is_component_separated(), "outermost output was not repaired");
	}
	ct::Tree tree(ct::TensorNetwork{ct::TensorNetwork::Scale::linear, {2, 3}, {}, {{0}, {0, 1}, {1}}});
	tree.load_tree({{{0, 1}, {0, 2}}, {}});
	ct::Agent agent;
	agent.work_on(tree);
	auto outer = tree.global_window(), child = outer;
	std::default_random_engine random(31);
	Inspect outer_call{[&](auto& current) {
		Inspect child_call{[&](auto& nested) {
			const auto saved = nested.back_up();
			Inspect same_window{[&](auto&) {
				child.connected = false;
				require(child.parent == &outer && outer.connected, "same-window call changed its parent linkage");
			}};
			nested.optimize(child, same_window, child.window_cost(), random);
			require(!child.connected && outer.connected, "same-window return propagated or repaired too early");
			nested.restore(saved);
			require(!child.connected, "restoring a backup silently upgraded a false tag");
			nested.reorder_connected();
			throw std::runtime_error("test interruption");
		}};
		bool interrupted = false;
		try { current.optimize(child, child_call, child.window_cost(), random); }
		catch (const std::runtime_error&) { interrupted = true; }
		require(interrupted && current.view() == &outer && outer.connected && !child.parent,
		        "exception lost the active view or propagated a stale child tag");
		ct::ExactOptimizer exact;
		exact.connected = false;
		current.optimize(child, exact, child.window_cost(), random);
		require(!child.connected && !outer.connected, "unrestricted Exact did not publish a false tag");
		current.reorder_connected();
		ct::OrderedOptimizer ordered;
		ordered.connected = false;
		current.optimize(child, ordered, child.window_cost(), random);
		require(!child.connected && !outer.connected, "unrestricted Ordered did not publish a false tag");
	}};
	agent.optimize(outer, outer_call, outer.window_cost(), random);
	require(outer.connected && !agent.view(), "outer output requirement was lost after nested calls");
	agent.set_require_connected_output(false);
	ct::ExactOptimizer exact;
	agent.optimize(outer, exact, outer.window_cost(), random);
	require(outer.connected, "connected optimizer wrongly depends on the global output requirement");
	exact.connected = false;
	agent.optimize(outer, exact, outer.window_cost(), random);
	require(!outer.connected, "disabled output requirement still repaired the tag");
	ct::OrderedOptimizer ordered;
	rejects([&] { agent.optimize(outer, ordered, outer.window_cost(), random); });
}

void test_global_sa_and_forest() {
	for (bool forest : {false, true}) {
		auto tree = initial_tree(true);
		ct::Agent agent;
		agent.work_on(*tree);
		auto whole = tree->preprocessed_window();
		const auto roots = tree->component_roots();
		std::default_random_engine random(14);
		if (forest) {
			ct::ForestOptimizer optimizer{ct::LocalOptimizer<>{}};
			optimizer.options.num_trees = 3;
			optimizer.optimizer.size = 3;
			optimizer.optimizer.stop.max_steps = 8;
			optimizer.stop = {6, {}};
			optimizer.callbacks.output = [&](const auto&, const ct::Agent<>& candidate, const auto&) {
				require(candidate.require_connected_output(), "forest lost the output requirement");
			};
			for (auto& component : tree->component_windows())
				agent.optimize(component, optimizer, component.window_cost(), random);
		} else {
			ct::AnnealingOptimizer sa;
			sa.schedule.initial_temperature = sa.schedule.final_temperature = 0.;
			sa.stop.max_steps = 1000;
			sa.callbacks.output = [&](const auto&, const auto&, const auto&) {
				require(tree->component_roots() == roots, "SA checked lower instead of upper");
				for (auto* node : *whole.internal_nodes)
					require(agent.is_connected(node) == ct::connected_tensor_subnetwork(node, tree->flat_edges),
					        "connected rotation kept an incorrect connectivity cache");
			};
			for (auto& component : tree->component_windows())
				agent.optimize(component, sa, component.window_cost(), random);
		}
		require(tree->component_roots() == roots, "whole-tree search changed fixed component merges");
		reconstructed(tree->tree, tree->flat_edges);
	}
	// Allow internal outer products, then restore each component before the next call.
	auto tree = initial_tree();
	ct::Agent agent;
	agent.work_on(*tree);
	auto whole = tree->preprocessed_window();
	const auto roots = tree->component_roots();
	ct::AnnealingOptimizer sa;
	sa.schedule.connected = false;
	sa.stop.max_steps = 1000;
	sa.schedule.initial_temperature = sa.schedule.final_temperature = 1e6;
	sa.callbacks.output = [&](const auto&, const auto&, const auto&) {
		require(tree->component_roots() == roots, "upper root filtering allowed a cross-component rotation");
		for (auto* node : *whole.internal_nodes)
			require(agent.is_connected(node) == ct::connected_tensor_subnetwork(node, tree->flat_edges), "rotation kept stale connectivity");
	};
	std::default_random_engine random(29);
	for (auto& component : tree->component_windows())
		agent.optimize(component, sa, component.window_cost(), random);
	// Cache must also track changing lower tensor sets and restored paths.
	for (auto* node : *whole.internal_nodes)
		require(agent.is_connected(node) == ct::connected_tensor_subnetwork(node, tree->flat_edges), "stale connectivity cache");
	require(tree->is_component_separated(), "SA did not restore connected component interiors");
	reconstructed(tree->tree, tree->flat_edges);
}

void test_cross_component_improvement() {
	ct::Tree tree(ct::TensorNetwork{ct::TensorNetwork::Scale::linear, {2, 100, 2, 100}, {},
	                               {{0}, {0}, {1, 2}, {2, 3}}});
	tree.load_tree({{{0, 1}, {2, 3}, {0, 2}}, {}});
	ct::Agent agent;
	agent.work_on(tree);
	auto window = tree.preprocessed_window();
	const auto initial = agent.back_up(window);
	near(ct::cost_domain::to_log(agent.tree_cost()), std::log10(30002.));
	ct::AnnealingOptimizer sa;
	sa.schedule.initial_temperature = sa.schedule.final_temperature = 0.;
	sa.stop.max_steps = 500;
	std::default_random_engine random(9);
	for (auto& component : tree.component_windows())
		agent.optimize(component, sa, component.window_cost(), random);
	require(sa.result.stats.proposed == 0, "filtered SA crossed two two-tensor components");
	agent.set_require_connected_output(false);
	sa.schedule.connected = false;
	agent.optimize(window, sa, window.window_cost(), random);
	near(ct::cost_domain::to_log(agent.tree_cost()), std::log10(20202.));
	reconstructed(tree.tree, tree.flat_edges);
	agent.restore(window, initial);
	agent.set_require_connected_output(true);
	require(!agent.is_connected(tree.tree) && agent.is_connected(tree.tree->left_child) &&
	            agent.is_connected(tree.tree->right_child), "restore left stale connectivity");
}

} // namespace

int main() {
	try {
		test_binding_and_cost(false);
		test_binding_and_cost(true);
		test_preprocessing_and_slicing();
		test_repair_preserves_preprocessing();
		for (bool open : {false, true})
			for (bool nested : {false, true})
				test_component_exact_costs(open, nested);
		test_mixed_input(false);
		test_mixed_input(true);
		test_separation_definition();
		test_smallest_first_merges();
		test_repaired_top_order();
		test_searches();
		test_component_windows();
		test_connectivity_is_not_last_merge();
		test_window_tags();
		test_global_sa_and_forest();
		test_cross_component_improvement();
		std::cout << "Connected-component tests passed.\n";
	} catch (const std::exception& error) {
		std::cerr << "components: " << error.what() << '\n';
		return 1;
	}
}
