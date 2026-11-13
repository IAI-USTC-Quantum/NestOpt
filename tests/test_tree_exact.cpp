#include "tree_test_support.hpp"
#include "nestopt/optimizers/exact.hpp"
#include "nestopt/window/expanders/random.hpp"
#include "nestopt/window/root_choosers/random.hpp"
#include "nestopt/builders/path.hpp"
#include "nestopt/builders/random.hpp"

#include <cmath>
#include <iostream>
#include <iterator>
#include <numeric>
#include <unordered_set>

namespace ct = nestopt;

namespace {

struct FixedRootChooser {
	ct::TreeNode* node;

	ct::TreeNode* run(const ct::TreeWindow<net::Network<double, double>>&, std::default_random_engine&) const {
		return node;
	}
};

struct PrepareRootsOptimizer : ct::CountedOptimizer {
	bool run(ct::Agent<net::Network<double, double>>& agent, double, std::default_random_engine&) const {
		auto& window = *agent.view();
		agent.available_nodes(3);
		return true;
	}
};

void require(bool condition, const char* message) {
	if (!condition)
		throw std::runtime_error(message);
}

void near(double actual, double expected, const char* message) {
	const double tolerance = ct::cost_domain::is_linear ? 1e-10 * std::max(1., std::abs(expected)) : 1e-7;
	require(std::abs(actual - expected) <= tolerance, message);
}

net::Network<double, double> make_lat(int size, bool disconnected = false) {
	net::Network<double, double> lat;
	for (int i = 0; i < size; ++i)
		lat.add(std::to_string(i), 0.);
	const int connected_size = size - static_cast<int>(disconnected);
	int edge = 0;
	for (int i = 0; i < connected_size; ++i) {
		for (int j = i + 1; j < connected_size; ++j) {
			if (j != i + 1 && (i + j) % 3 != 0)
				continue;
			const double w = std::log10(2. + (i * 3 + j) % 4);
			const auto a = std::to_string(i), b = std::to_string(j), key = std::to_string(edge++);
			lat.add_edge(a, b, key, key, w);
			lat.at(a).val += w;
			lat.at(b).val += w;
		}
	}
	if (connected_size >= 2) {
		const double w = std::log10(3.);
		lat.add_edge("0", "1", "parallel", "parallel", w);
		lat.at("0").val += w;
		lat.at("1").val += w;
	}
	lat.add_ind("0", "dangling", std::log10(2.));
	lat.at("0").val += std::log10(2.);
	return lat;
}

std::vector<std::string> names(int size) {
	std::vector<std::string> result;
	for (int i = 0; i < size; ++i)
		result.push_back(std::to_string(i));
	return result;
}

double internal_cost(const ct::TreeWindow<net::Network<double, double>>& window) {
	double cost = ct::cost_domain::additive_zero();
	for (auto* node : *window.internal_nodes)
		cost = ct::cost_domain::combine_cost(cost, node->val.this_cost);
	return cost;
}

bool same_value(const ct::NodeValue& a, const ct::NodeValue& b) {
	return a.tensor_id == b.tensor_id && a.flat_inds == b.flat_inds &&
	       a.this_cost == b.this_cost && a.this_weight == b.this_weight &&
	       a.contraction_cost == b.contraction_cost && a.hist_max_weight == b.hist_max_weight &&
	       a.children_num == b.children_num;
}

void check_local_values(const ct::TreeWindow<net::Network<double, double>>& window) {
	for (auto* node : *window.internal_nodes) {
		const auto expected = ct::contract_value(node->left_child->val, node->right_child->val, window.flat_edges);
		require(node->val.flat_inds == expected.flat_inds && node->val.children_num == expected.children_num,
		        "optimized node boundary/count mismatch");
		near(node->val.this_cost, expected.this_cost, "optimized node local cost mismatch");
		near(node->val.this_weight, expected.this_weight, "optimized node weight mismatch");
	}
}

void check_values(const ct::TreeWindow<net::Network<double, double>>& window) {
	check_local_values(window);
	for (auto* node : *window.internal_nodes) {
		const auto expected = ct::contract_value(node->left_child->val, node->right_child->val, window.flat_edges);
		near(node->val.contraction_cost, expected.contraction_cost, "optimized node aggregate cost mismatch");
		near(node->val.hist_max_weight, expected.hist_max_weight, "optimized node maximum mismatch");
	}
}

// Independent exhaustive subset reference in physical linear units. No production
// weight recurrence, split cache, cap pruning, or approximate logsum is used.
double reference_cost(const ct::TreeWindow<net::Network<double, double>>& window, bool connected) {
	const int size = static_cast<int>(window.leaves->size());
	const int count = 1 << size;
	std::vector<std::vector<int>> boundary(count);
	std::vector<long double> best(count, -1.);
	for (int mask = 1; mask < count; ++mask) {
		const int bit = mask & -mask;
		const int rest = mask ^ bit;
		const auto& leaf = (*window.leaves)[__builtin_ctz(static_cast<unsigned>(bit))]->val.flat_inds;
		std::set_symmetric_difference(boundary[rest].begin(), boundary[rest].end(), leaf.begin(), leaf.end(),
		                              std::back_inserter(boundary[mask]));
		if (rest == 0) {
			best[mask] = 0.;
			continue;
		}
		for (int sub = (mask - 1) & mask; sub; sub = (sub - 1) & mask) {
			const int complement = mask ^ sub;
			if (!(sub & bit) || best[sub] < 0. || best[complement] < 0.)
				continue;
			std::vector<int> shared, all;
			std::set_intersection(boundary[sub].begin(), boundary[sub].end(),
			                      boundary[complement].begin(), boundary[complement].end(),
			                      std::back_inserter(shared));
			if (connected && shared.empty())
				continue;
			std::set_union(boundary[sub].begin(), boundary[sub].end(),
			               boundary[complement].begin(), boundary[complement].end(), std::back_inserter(all));
			long double merge_cost = 1.;
			for (int edge : all) {
				const long double w = window.flat_edges.edge_weight[edge];
				if constexpr (ct::cost_domain::is_linear)
					merge_cost *= w * w;
				else
					merge_cost *= std::pow(10.L, w);
			}
			const long double candidate = best[sub] + best[complement] + merge_cost;
			if (best[mask] < 0. || candidate < best[mask])
				best[mask] = candidate;
		}
	}
	require(best.back() >= 0., "reference found no legal tree");
	if constexpr (ct::cost_domain::is_linear)
		return static_cast<double>(best.back());
	else
		return best.back() == 0. ? ct::cost_domain::additive_zero() : static_cast<double>(std::log10(best.back()));
}

void test_exact_minimum() {
	std::default_random_engine rand(103);
	ct::ExactOptimizer exact;
	exact.randomness = 0.;
	int improvements = 0;
	for (bool connected : {true, false}) {
		exact.connected = connected;
		for (int size : {3, 6, 4, 8, 5, 7, 9, 3}) {
			for (int trial = 0; trial < 3; ++trial) {
				TestTree tree(make_lat(size));
				tree.agent.set_require_connected_output(connected);
				auto order = names(size);
				std::shuffle(order.begin(), order.end(), rand);
				if (connected)
					tree.agent.build_tree(ct::NonPreprocess{}, ct::RandomBuilder{}, rand);
				else
					tree.agent.build_tree(ct::NonPreprocess{}, nestopt::PathBuilder<std::string>(order), rand);
				auto window = tree.global_window();
				initialize_counts(window);
				const auto leaves = *window.leaves;
				const auto boundary = window.root->val.flat_inds;
				const auto* boundary_data = window.root->val.flat_inds.data();
				auto* root = window.root;
				const double before = internal_cost(window);
				const double expected = reference_cost(window, connected);
				std::reverse(window.internal_nodes->begin(), window.internal_nodes->end());
				const auto nodes = *window.internal_nodes;
				require(operations(window).optimize(window, exact, before, rand), "minimum-cost exact must succeed at the current cost cap");
				near(internal_cost(window), expected, "exact result differs from exhaustive reference");
				require(operations(window).optimize(window, exact, internal_cost(window), rand),
				        "zero-randomness exact must retain an optimal tree without caller headroom");
				near(internal_cost(window), expected, "repeated exact result differs from exhaustive reference");
				improvements += internal_cost(window) < before;
				require(window.root == root && tree.tree == root && *window.leaves == leaves &&
				            window.root->val.flat_inds == boundary, "exact changed root/frontier identity or boundary");
				require(window.root->val.flat_inds.data() == boundary_data,
				        "exact must keep the root boundary buffer");
				require(*window.internal_nodes == nodes, "exact must leave the internal node list unchanged");
				check_local_values(window);
				operations(window).fix_cost();
				check_values(window);
				tree.validate();
			}
		}
	}
	require(improvements > 0, "tests must include genuinely improved trees");
}

void test_merge_record_values() {
	std::default_random_engine rand(125);
	ct::ExactOptimizer exact;
	exact.randomness = 0.5;
	for (int size : {3, 6, 9}) {
		TestTree tree(make_lat(size));
		tree.agent.build_tree(ct::NonPreprocess{}, nestopt::PathBuilder<std::string>(names(size)), rand);
		auto window = tree.global_window();
		initialize_counts(window);
		std::vector<double> weights;
		nestopt::reduce_weight(*window.leaves, weights, window.flat_edges);
		nestopt::breadth_first_workspace workspace;
		auto reference_rand = rand;
		nestopt::run_breadth_first(weights, size, true, internal_cost(window),
		                      exact.randomness, reference_rand, workspace);
		require(workspace.calculated.back(), "reference kernel must produce a tree");
		std::vector<nestopt::MergeRecord> merges;
		nestopt::emit_merge_records(merges, workspace.weight_rec, workspace.left_child,
		                        workspace.right_child, workspace.comb_size - 1);
		std::reverse(window.internal_nodes->begin(), window.internal_nodes->end());
		const auto nodes = *window.internal_nodes;
		require(operations(window).optimize(window, exact, window_cost(window), rand), "exact must produce the same tree as the kernel");
		require(rand == reference_rand, "writeback must not consume randomness");
		require(*window.internal_nodes == nodes, "writeback must not reorder internal nodes");
		auto slots = *window.leaves;
		for (const auto& [left, right, weight, cost] : merges) {
			auto* node = slots[left]->parent;
			require(node && node == slots[right]->parent,
			        "written tree must follow the emitted merges");
			const auto& value = node->val;
			// Reused parents retain their already correct local values.
			near(value.this_weight, weight, "writeback weight differs from the emitted true weight");
			near(value.this_cost, cost, "writeback cost differs from the emitted true cost");
			require(!value.exact_free, "every internal node must be used exactly once");
			slots[std::min(left, right)] = node;
		}
		require(slots[0] == window.root, "emitted merges must finish at the window root");
		check_local_values(window);
		operations(window).fix_cost();
		check_values(window);
		tree.validate();
	}
}

void test_reordered_node_pool() {
	std::default_random_engine rand(613);
	ct::ExactOptimizer exact;
	exact.randomness = 0.5;
	for (int size : {3, 4, 5, 6, 8}) {
		TestTree tree(make_lat(size));
		tree.agent.build_tree(ct::NonPreprocess{}, nestopt::RandomBuilder{}, rand);
		auto window = tree.global_window();
		initialize_counts(window);
		auto* root = window.root;
		const auto* root_boundary = root->val.flat_inds.data();
		for (int trial = 0; trial < 16; ++trial) {
			// Reuse arbitrary old nodes while later merges still need earlier results.
			std::shuffle(window.leaves->begin(), window.leaves->end(), rand);
			std::shuffle(window.internal_nodes->begin(), window.internal_nodes->end(), rand);
			const auto nodes = *window.internal_nodes;
			const auto leaves = *window.leaves;
			require(operations(window).optimize(window, exact, window_cost(window), rand), "reordered-pool exact must succeed");
			require(*window.internal_nodes == nodes && *window.leaves == leaves,
			        "writeback must preserve node pool and frontier order");
			require(window.root == root && root->val.flat_inds.data() == root_boundary,
			        "writeback must retain the root and its boundary buffer");
			for (auto* node : nodes)
				require(!node->val.exact_free && node->val.leaf_num ==
				            node->left_child->val.leaf_num + node->right_child->val.leaf_num,
				        "writeback must occupy each node and update its leaf count");
			check_local_values(window);
			operations(window).fix_cost();
			check_values(window);
			tree.validate();
		}
	}
}

void test_unchanged_subtrees() {
	std::default_random_engine rand(194);
	TestTree tree(make_lat(6));
	tree.agent.build_tree(ct::NonPreprocess{}, nestopt::PathBuilder<std::string>(names(6)), rand);
	auto window = tree.global_window();
	initialize_counts(window);
	ct::ExactOptimizer exact;
	exact.randomness = 0.;
	require(operations(window).optimize(window, exact, window_cost(window), rand), "initial exact must succeed");
	operations(window).fix_cost();
	const auto nodes = *window.internal_nodes;
	std::vector<std::pair<ct::TreeNode*, ct::TreeNode*>> children;
	std::vector<const int*> boundaries;
	std::vector<ct::NodeValue> values;
	for (auto* node : nodes) {
		std::swap(node->left_child, node->right_child);
		children.emplace_back(node->left_child, node->right_child);
		boundaries.push_back(node->val.flat_inds.data());
		// Reusing unchanged topology must leave aggregate repair to the caller.
		node->val.contraction_cost = ct::cost_domain::cost_from_log(30.);
		node->val.hist_max_weight = ct::cost_domain::weight_from_log(30.);
		// A harmless rounding difference makes an unnecessary rewrite observable.
		node->val.this_cost = std::nextafter(node->val.this_cost, 0.);
		node->val.this_weight = std::nextafter(node->val.this_weight, 0.);
		values.push_back(node->val);
	}
	// The same merge records must also recognize exchanged children as unchanged.
	require(operations(window).optimize(window, exact, internal_cost(window), rand), "repeated exact must succeed");
	for (std::size_t i = 0; i < nodes.size(); ++i) {
		require(nodes[i]->left_child == children[i].first && nodes[i]->right_child == children[i].second,
		        "unchanged subtrees must retain their nodes and child order");
		require(nodes[i]->val.flat_inds.data() == boundaries[i],
		        "unchanged subtrees must retain their boundary buffers");
		require(same_value(nodes[i]->val, values[i]) && nodes[i]->val.leaf_num == values[i].leaf_num,
		        "unchanged subtrees must retain local values, counts and aggregate caches");
		require(!nodes[i]->val.exact_free, "reused parents must be marked occupied");
	}
	require(*window.internal_nodes == nodes, "repeated exact must preserve the internal node list");
	check_local_values(window);
	operations(window).fix_cost();
	check_values(window);
	tree.validate();
}

void test_failure_and_trivial() {
	std::default_random_engine rand(21);
	ct::ExactOptimizer exact;
	TestTree disconnected(make_lat(5, true));
	disconnected.agent.set_require_connected_output(false);
	disconnected.agent.build_tree(ct::NonPreprocess{}, nestopt::PathBuilder<std::string>(names(5)), rand);
	auto window = disconnected.global_window();
	initialize_counts(window);
	std::vector<ct::TreeNode> saved;
	for (auto* node : *window.internal_nodes)
		saved.push_back(*node);
	const auto before = internal_cost(window);
	bool rejected = false;
	try { operations(window).optimize(window, exact, window_cost(window), rand); }
	catch (const std::invalid_argument&) { rejected = true; }
	require(rejected, "connected exact must reject a false window tag");
	for (std::size_t i = 0; i < saved.size(); ++i) {
		const auto* node = (*window.internal_nodes)[i];
		require(node->parent == saved[i].parent && node->left_child == saved[i].left_child &&
		            node->right_child == saved[i].right_child && same_value(node->val, saved[i].val),
		        "failed exact changed the tree");
	}
	require(internal_cost(window) == before, "failed exact changed window cost");
	exact.connected = false;
	exact.randomness = 0.;
	disconnected.agent.set_require_connected_output(false);
	require(operations(window).optimize(window, exact, window_cost(window), rand), "optimize forwards exact success");
	near(internal_cost(window), reference_cost(window, false), "disconnected unrestricted result");
	check_local_values(window);
	operations(window).fix_cost();
	check_values(window);

	exact.connected = true;
	for (int size : {1, 2}) {
		TestTree tree(make_lat(size));
		tree.agent.build_tree(ct::NonPreprocess{}, nestopt::PathBuilder<std::string>(names(size)), rand);
		auto small = tree.global_window();
		initialize_counts(small);
		const auto root = *small.root;
		const auto rng = rand;
		require(operations(small).optimize(small, exact, window_cost(small), rand), "trivial exact must succeed");
		require(same_value(root.val, small.root->val) && root.left_child == small.root->left_child &&
		            root.right_child == small.root->right_child && rand == rng, "trivial exact must be a no-op");
		check_values(small);
	}

	TestTree capped(make_lat(4));
	capped.agent.build_tree(ct::NonPreprocess{}, nestopt::PathBuilder<std::string>(names(4)), rand);
	auto limited = capped.global_window();
	initialize_counts(limited);
	const auto root = *limited.root;
	const double cap = ct::cost_domain::cost_from_log(0.);
	require(!operations(limited).optimize(limited, exact, cap, rand), "exact must use the explicit cap, not root aggregate cost");
	require(same_value(root.val, limited.root->val), "failed cap changed root values");
}

void test_debug_validation() {
	std::default_random_engine rand(39);
	TestTree tree(make_lat(2));
	tree.agent.build_tree(ct::NonPreprocess{}, nestopt::PathBuilder<std::string>(names(2)), rand);
	auto window = tree.global_window();
	initialize_counts(window);
	window.internal_nodes->clear();
	ct::ExactOptimizer exact;
	bool threw = false;
	try {
		operations(window).optimize(window, exact, window_cost(window), rand);
	} catch (const std::invalid_argument&) {
		threw = true;
	}
#ifndef NDEBUG
	require(threw, "debug exact must validate the window");
#else
	// A pair is a no-op, so an invalid node pool is safe for this check.
	require(!threw, "release exact must skip automatic window validation");
#endif
	threw = false;
	try {
		agent_of(window).validate(window);
	} catch (const std::invalid_argument&) {
		threw = true;
	}
	require(threw, "explicit window validation must remain available in every build");
}

void test_coarse_window_and_restore() {
	std::default_random_engine rand(83);
	TestTree tree(make_lat(6));
	tree.agent.build_tree(ct::NonPreprocess{}, nestopt::PathBuilder<std::string>(names(6)), rand);
	auto outer = tree.global_window();
	initialize_counts(outer);
	auto* root = tree.tree->left_child;
	auto* frozen = root->left_child->left_child->left_child;
	require(frozen->val.children_num == 2, "test requires a two-tensor frozen leaf");
	ct::TreeWindow window(tree, root, {frozen, root->left_child->left_child->right_child,
	                                 root->left_child->right_child, root->right_child});
	operations(outer).available_nodes(3);
	operations(outer).optimize(window, PrepareRootsOptimizer{}, window_cost(window), rand);
	// Frontier summaries can dominate root cost but must not enter the exact cap.
	// Set them after cross-layer repair, so this checks exact's opaque frontier.
	frozen->val.contraction_cost = ct::cost_domain::cost_from_log(20.);
	frozen->val.hist_max_weight = ct::cost_domain::weight_from_log(21.);
	tree.agent.fix_ancestors(ct::TreeWindow(tree, frozen, {frozen}));
	const auto frozen_value = frozen->val;
	const auto ancestor = tree.tree->val;
	const auto before = internal_cost(window);
	const auto backup = agent_of(window).back_up(window);
	const auto frontier = *window.leaves;
	const auto expected = reference_cost(window, true);
	ct::ExactOptimizer exact;
	exact.randomness = 0.;
	operations(outer).optimize(window, exact, window_cost(window), rand);
	require(window.available_nodes().empty(), "exact writeback must invalidate its own root cache");
	ct::TreeWindow fresh_window(tree, window.root, *window.leaves);
	initialize_counts(window);
	const auto& window_roots = operations(window).available_nodes(3);
	const auto& fresh_roots = operations(fresh_window).available_nodes(3);
	require(std::unordered_set<ct::TreeNode*>(window_roots.begin(), window_roots.end()) ==
	            std::unordered_set<ct::TreeNode*>(fresh_roots.begin(), fresh_roots.end()),
	        "exact root cache must rebuild from the new topology");
	near(internal_cost(window), expected, "coarse window exact differs from exhaustive reference");
	require(same_value(frozen->val, frozen_value) && *window.leaves == frontier,
	        "exact changed a frozen frontier subtree");
	require(same_value(tree.tree->val, ancestor), "exact updated an ancestor outside the window");
	check_local_values(window);
	operations(window).fix_cost();
	check_values(window);
	auto fresh = tree.global_window();
	initialize_counts(fresh);
	const auto& actual = operations(outer).available_nodes(3);
	const auto& wanted = operations(fresh).available_nodes(3);
	require(std::unordered_set<ct::TreeNode*>(actual.begin(), actual.end()) ==
	            std::unordered_set<ct::TreeNode*>(wanted.begin(), wanted.end()), "parent available roots are stale");
	operations(window).restore(backup);
	near(internal_cost(window), before, "restore failed to restore window-only cost");
	operations(window).rebuild_window(nestopt::PathBuilder<int>({3, 2, 1, 0}), rand);
	near(operations(window).fix_cost(), internal_cost(window), "repair must return the rebuilt window cost");
	operations(window).set_leaves({window.root});
	require(internal_cost(window) == ct::cost_domain::additive_zero(), "opaque singleton window must have zero cost");
	operations(window).set_leaves(frontier);
	near(operations(window).fix_cost(), internal_cost(window), "repair must use the new frontier");
	tree.validate();
}

void test_expansion_and_randomized_costs() {
	std::default_random_engine rand(77);
	TestTree tree(make_lat(10));
	tree.agent.build_tree(ct::NonPreprocess{}, nestopt::PathBuilder<std::string>(names(10)), rand);
	auto parent = tree.global_window();
	initialize_counts(parent);
	ct::RandomRootChooser chooser;
	ct::RandomExpander expander;
	ct::ExactOptimizer exact;
	exact.randomness = 0.5;
	// Expansion uses local merge costs, even when cumulative costs are stale.
	parent.root->val.contraction_cost = ct::cost_domain::cost_from_log(30.);
	auto [pair, pair_cost] = operations(parent).choose_sub_window(FixedRootChooser{parent.root}, expander, 2, rand);
	near(pair_cost, parent.root->val.this_cost, "expansion must exclude leaf subtree costs");
	require(parent.root->val.contraction_cost == ct::cost_domain::cost_from_log(30.),
	        "expansion must not repair aggregate costs");
	agent_of(pair).validate(pair);
	operations(parent).fix_cost();
	for (int i = 0; i < 40; ++i) {
		auto [sub, sub_cost] = operations(parent).choose_sub_window(chooser, expander, 3 + i % 4, rand);
		agent_of(sub).validate(sub);
		near(sub_cost, internal_cost(sub), "expand must populate window-only cost");
		const auto nodes = *sub.internal_nodes;
		operations(parent).optimize(sub, exact, sub_cost, rand);
		require(*sub.internal_nodes == nodes, "exact must preserve the expanded window's node list");
		check_local_values(sub);
		// Numerical caches inside and outside sub are explicitly repaired by the caller.
		operations(parent).fix_cost();
		ct::TreeWindow repaired(tree, sub.root, *sub.leaves);
		check_values(repaired);
		check_values(parent);
		tree.validate();
	}
}

void test_two_level_trials() {
	struct InnerOptimizer : ct::CountedOptimizer {
		nestopt::RandomBuilder builder{};
		ct::RandomRootChooser chooser;
		ct::RandomExpander expander;
		ct::ExactOptimizer exact;

		bool run(ct::Agent<net::Network<double, double>>& agent, double, std::default_random_engine& rand) {
			auto& window = *agent.view();
			agent.rebuild_window(builder, rand);
			for (int step = 0; step < 12; ++step) {
				auto [sub, sub_cost] = agent.choose_sub_window(chooser, expander, 4, rand);
				agent.optimize(sub, exact, sub_cost, rand);
			}
			agent.fix_cost();
			return true;
		}
	};
	std::default_random_engine rand(902);
	TestTree tree(make_lat(12));
	InnerOptimizer inner;
	tree.agent.build_tree(ct::NonPreprocess{}, inner.builder, rand);
	auto global = tree.global_window();
	initialize_counts(global);
	for (int step = 0; step < 4; ++step) {
		auto [window, window_cost] = operations(global).choose_sub_window(inner.chooser, inner.expander, 8, rand);
		const auto saved = agent_of(window).back_up(window);
		const auto nodes = *window.internal_nodes;
		std::vector<ct::TreeNode> originals;
		for (auto* node : nodes)
			originals.push_back(*node);
		const double before = internal_cost(global);
		const double window_before = window_cost;
		for (int trial = 0; trial < 3; ++trial) {
			operations(global).optimize(window, inner, window_cost, rand);
			// Inner explicitly repaired its batch; return only restores global counts.
			agent_of(window).fix_ancestors(window);
			operations(global).fix_cost();
			check_values(window);
			check_values(global);
			// Force both rollback and retention paths, independent of random acceptance.
			if (trial != 2) {
				operations(global).restore(window, saved);
				operations(global).fix_cost();
				near(internal_cost(global), before, "outer rejection failed to restore global cost");
				near(internal_cost(window), window_before, "outer rejection failed to restore window cost");
				for (std::size_t i = 0; i < nodes.size(); ++i) {
					const auto& old = originals[i];
					const auto* node = nodes[i];
					require(node->parent == old.parent && node->left_child == old.left_child &&
					            node->right_child == old.right_child && same_value(node->val, old.val),
					        "outer rejection failed to restore original nodes");
				}
			}
			auto fresh = tree.global_window();
			initialize_counts(fresh);
			const auto& actual = operations(global).available_nodes(8);
			const auto& wanted = operations(fresh).available_nodes(8);
			require(std::unordered_set<ct::TreeNode*>(actual.begin(), actual.end()) ==
			            std::unordered_set<ct::TreeNode*>(wanted.begin(), wanted.end()),
			        "outer trial left stale available roots");
			check_values(global);
			tree.validate();
		}
	}
}

std::size_t count_frontier_leaves(ct::TreeNode* node, const ct::TreeWindow<net::Network<double, double>>& parent) {
	if (parent.is_leaf(node))
		return 1;
	return count_frontier_leaves(node->left_child, parent) +
	       count_frontier_leaves(node->right_child, parent);
}

void test_deferred_exact_aggregates() {
	std::default_random_engine rand(729);
	TestTree tree(make_lat(16));
	tree.agent.build_tree(ct::NonPreprocess{}, nestopt::RandomBuilder{}, rand);
	auto parent = tree.global_window();
	initialize_counts(parent);
	ct::RandomRootChooser chooser;
	ct::RandomExpander expander;
	ct::ExactOptimizer exact;
	exact.randomness = 0.5;
	const auto stale_cost = ct::cost_domain::cost_from_log(30.);
	const auto stale_weight = ct::cost_domain::weight_from_log(30.);
	for (auto* node : *parent.internal_nodes) {
		node->val.contraction_cost = stale_cost;
		node->val.hist_max_weight = stale_weight;
	}
	int successes = 0;
	for (int step = 0; step < 40; ++step) {
		auto [sub, sub_cost] = operations(parent).choose_sub_window(chooser, expander, 4 + step % 3, rand);
		near(sub_cost, internal_cost(sub), "expansion must ignore stale aggregate caches");
		successes += operations(parent).optimize(sub, exact, sub_cost, rand);
		check_local_values(sub);
		for (auto* node : *parent.internal_nodes) {
			require(node->val.contraction_cost == stale_cost && node->val.hist_max_weight == stale_weight,
			        "exact batches must not read or overwrite node aggregate caches");
			require(node->val.leaf_num == count_frontier_leaves(node, parent),
			        "exact batches still maintain counts for the next window");
		}
	}
	require(successes > 0, "deferred-cache batch must include successful exact updates");
	operations(parent).fix_cost();
	check_values(parent);
	tree.validate();
}

void test_exact_leaf_counts() {
	struct InspectExact : ct::ExactOptimizer {
		int calls = 0;
		bool run(ct::Agent<net::Network<double, double>>& agent, double cost, std::default_random_engine& rand) {
			auto& window = *agent.view();
			require(window.root->val.leaf_num > window.leaves->size(),
			        "exact init must retain the larger caller-relative count");
			std::vector<std::size_t> counts;
			for (auto* leaf : *window.leaves)
				counts.push_back(leaf->val.leaf_num);
			const bool success = ct::ExactOptimizer::run(agent, cost, rand);
			for (std::size_t i = 0; i < counts.size(); ++i)
				require((*window.leaves)[i]->val.leaf_num == counts[i],
				        "exact must not rewrite frontier counts");
			++calls;
			return success;
		}
	};
	std::default_random_engine rand(319);
	TestTree tree(make_lat(10));
	tree.agent.build_tree(ct::NonPreprocess{}, nestopt::PathBuilder<std::string>(names(10)), rand);
	auto parent = tree.global_window();
	initialize_counts(parent);
	auto* pair = tree.leaves[0]->parent;
	auto frontier = *parent.leaves;
	std::erase(frontier, pair->left_child);
	std::erase(frontier, pair->right_child);
	frontier.push_back(pair);
	operations(parent).set_leaves(frontier);
	initialize_counts(parent);
	operations(parent).available_nodes(4);
	ct::RandomExpander expander;
	ct::ExactOptimizer exact;
	InspectExact inspect_exact;
	{
		auto [pair_window, pair_window_cost] = operations(parent).choose_sub_window(FixedRootChooser{parent.root}, expander, 2, rand);
		parent.root->val.leaf_num = 999;
		require(operations(parent).optimize(pair_window, exact, pair_window_cost, rand), "two-leaf exact is a valid no-op");
		require(parent.root->val.leaf_num == frontier.size(), "two-leaf exact must maintain scratch counts");
	}
	for (int i = 0; i < 30; ++i) {
		// Use a small exact window whose leaves represent more than six parent leaves.
		auto [sub, sub_cost] = operations(parent).choose_sub_window(FixedRootChooser{parent.root}, expander, 6, rand);
		const auto saved = agent_of(sub).back_up(sub);
		// Restore parent counts on return from a nested view, not before each exact.
		operations(parent).optimize(sub, PrepareRootsOptimizer{}, sub_cost, rand);
		for (auto* node : *sub.internal_nodes)
			require(node->val.leaf_num == count_frontier_leaves(node, parent),
			        "exact requires current caller-relative counts before writeback");
		const auto nodes = *sub.internal_nodes;
		require(operations(parent).optimize(sub, inspect_exact, sub_cost, rand), "exact leaf-count test must produce a candidate");
		// Scratch below an opaque sub-window leaf was not updated by this operation.
		for (auto* node : *sub.internal_nodes)
			require(node->val.leaf_num == count_frontier_leaves(node, parent),
			        "exact writeback must sum caller-relative leaf counts");
		require(sub.root->val.leaf_num == frontier.size() &&
		            sub.root->val.children_num == tree.leaves.size(),
		        "relative leaf count must differ from physical children_num");
		require(*sub.internal_nodes == nodes, "count maintenance must not reorder the node pool");
		auto fresh = ct::TreeWindow(tree, parent.root, *parent.leaves);
		const auto& actual = operations(parent).available_nodes(4);
		const auto& wanted = operations(fresh).available_nodes(4);
		require(std::unordered_set<ct::TreeNode*>(actual.begin(), actual.end()) ==
		            std::unordered_set<ct::TreeNode*>(wanted.begin(), wanted.end()),
		        "direct count update must match a full root-cache rebuild");
		if (i % 3 == 0)
			operations(parent).restore(sub, saved);
		operations(parent).fix_cost();
	}
	require(inspect_exact.calls == 30, "all exact windows use caller-relative counts throughout");
	tree.validate();
}

void test_nested_leaf_count_scope() {
	struct Inner : ct::CountedOptimizer {
		ct::ExactOptimizer exact;
		ct::RandomExpander expander;
		bool success = true;

		bool run(ct::Agent<net::Network<double, double>>& agent, double, std::default_random_engine& rand) {
			auto& window = *agent.view();
			require(window.root->val.leaf_num == window.leaves->size(),
			        "nested optimizer enters with child-relative counts before choosing a root");
			for (auto* leaf : *window.leaves)
				require(leaf->val.leaf_num == 1, "nested optimizer starts at its own frontier");
			for (int step = 0; step < 6; ++step) {
				auto [sub, sub_cost] = agent.choose_sub_window(FixedRootChooser{window.root}, expander, 4, rand);
				agent.optimize(sub, exact, sub_cost, rand);
				for (auto* node : *window.internal_nodes)
					require(node->val.leaf_num == count_frontier_leaves(node, window),
					        "inner exact batch must preserve inner-relative counts");
			}
			// Counts still identify the active frontier; summaries can be stale
			// after a batch that deliberately skips ancestor repair.
			for (auto* node : *window.internal_nodes) {
				node->val.contraction_cost = ct::cost_domain::additive_zero();
				node->val.hist_max_weight = ct::cost_domain::weight_identity();
				node->val.leaf_num = 999;
			}
			return success;
		}
	};
	std::default_random_engine rand(410);
	TestTree tree(make_lat(16));
	tree.agent.build_tree(ct::NonPreprocess{}, nestopt::PathBuilder<std::string>(names(16)), rand);
	auto parent = tree.global_window();
	initialize_counts(parent);
	Inner inner;
	auto [sub, sub_cost] = operations(parent).choose_sub_window(FixedRootChooser{parent.root->left_child}, inner.expander, 6, rand);
	const auto saved = agent_of(sub).back_up(sub);
	std::unordered_set<ct::TreeNode*> affected(sub.internal_nodes->begin(), sub.internal_nodes->end());
	affected.insert(sub.leaves->begin(), sub.leaves->end());
	std::vector<std::pair<ct::TreeNode*, std::size_t>> outside;
	std::vector<ct::NodeValue> frontier_values;
	for (auto* leaf : *sub.leaves)
		frontier_values.push_back(leaf->val);
	for (auto* node : *parent.internal_nodes)
		if (!affected.contains(node))
			outside.emplace_back(node, node->val.leaf_num);
	for (auto* leaf : *parent.leaves)
		if (!affected.contains(leaf))
			outside.emplace_back(leaf, leaf->val.leaf_num);
	for (int step = 0; step < 6; ++step) {
		inner.success = step % 2 == 0;
		require(operations(parent).optimize(sub, inner, window_cost(sub), rand) == inner.success,
		        "nested optimize must forward success and failure");
		require(sub.available_nodes().empty(), "returning to parent must invalidate child root cache");
		for (auto* node : *sub.internal_nodes)
			require(node->val.contraction_cost == ct::cost_domain::additive_zero() &&
			            node->val.hist_max_weight == ct::cost_domain::weight_identity(),
			        "cross-layer count restoration must not repair numerical caches");
		for (std::size_t i = 0; i < sub.leaves->size(); ++i)
			require(same_value((*sub.leaves)[i]->val, frontier_values[i]),
			        "restoring a leaf count greater than one must not descend into its subtree");
		for (auto* node : *parent.internal_nodes)
			require(node->val.leaf_num == count_frontier_leaves(node, parent),
			        "returning from inner must restore parent-relative counts");
		for (const auto& [node, count] : outside)
			require(node->val.leaf_num == count, "return must leave counts outside the region unchanged");
		operations(parent).fix_cost();
		check_values(parent);
		ct::TreeWindow repaired(tree, sub.root, *sub.leaves);
		check_values(repaired);
		if (!inner.success)
			operations(parent).restore(sub, saved);
	}
	for (int step = 0; step < 20; ++step) {
		auto [exact_window, exact_window_cost] = operations(parent).choose_sub_window(FixedRootChooser{parent.root}, inner.expander, 6, rand);
		operations(parent).optimize(exact_window, inner.exact, exact_window_cost, rand);
		for (auto* node : *parent.internal_nodes)
			require(node->val.leaf_num == count_frontier_leaves(node, parent),
			        "parent exact batch must restore caller counts on return");
	}
	auto fresh = tree.global_window();
	initialize_counts(fresh);
	const auto& actual = operations(parent).available_nodes(6);
	const auto& wanted = operations(fresh).available_nodes(6);
	require(std::unordered_set<ct::TreeNode*>(actual.begin(), actual.end()) ==
	            std::unordered_set<ct::TreeNode*>(wanted.begin(), wanted.end()),
	        "nested updates must match a full root-cache rebuild");
	tree.validate();
}

} // namespace

int main() {
	for (const auto& [name, test] : {
	         std::pair{"exact_minimum", &test_exact_minimum},
	         std::pair{"merge_record_values", &test_merge_record_values},
	         std::pair{"reordered_node_pool", &test_reordered_node_pool},
	         std::pair{"unchanged_subtrees", &test_unchanged_subtrees},
	         std::pair{"failure_and_trivial", &test_failure_and_trivial},
	         std::pair{"debug_validation", &test_debug_validation},
	         std::pair{"coarse_window_and_restore", &test_coarse_window_and_restore},
	         std::pair{"expansion_and_randomized_costs", &test_expansion_and_randomized_costs},
	         std::pair{"two_level_trials", &test_two_level_trials},
	         std::pair{"deferred_exact_aggregates", &test_deferred_exact_aggregates},
	         std::pair{"exact_leaf_counts", &test_exact_leaf_counts},
	         std::pair{"nested_leaf_count_scope", &test_nested_leaf_count_scope}}) {
		try {
			test();
		} catch (const std::exception& error) {
			std::cerr << name << ": " << error.what() << '\n';
			return 1;
		}
	}
	std::cout << "tree exact optimizer tests passed ("
	          << (ct::cost_domain::is_linear ? "LINEAR" : "LOG") << ")\n";
}
