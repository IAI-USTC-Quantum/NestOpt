#include "tree_test_support.hpp"
#include "nestopt/window/window.hpp"
#include "nestopt/window/root_choosers/random.hpp"
#include "nestopt/window/root_choosers/balance.hpp"
#include "nestopt/window/expanders/random.hpp"
#include "nestopt/builders/path.hpp"
#include "nestopt/builders/random.hpp"
#include "nestopt/builders/random_cluster.hpp"
#include "nestopt/builders/random_partition.hpp"
#include "nestopt/preprocess/preprocess.hpp"

#include <array>
#include <cmath>
#include <iostream>
#include <iterator>
#include <memory>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <unordered_set>

namespace ct = nestopt;

bool tree_window_peer_check(const ct::TreeWindow<net::Network<double, double>>& window);

namespace {

void require(bool value, const std::string& message) {
	if (!value)
		throw std::runtime_error(message);
}

template <typename Action> void expect_invalid(Action action) {
	bool threw = false;
	try {
		action();
	} catch (const std::invalid_argument&) {
		threw = true;
	}
	require(threw, "expected invalid_argument");
}

template <typename Action> void expect_logic_error(Action action) {
	bool threw = false;
	try {
		action();
	} catch (const std::logic_error&) {
		threw = true;
	}
	require(threw, "expected logic_error");
}

bool same_value(const ct::NodeValue& a, const ct::NodeValue& b) {
	return a.tensor_id == b.tensor_id && a.flat_inds == b.flat_inds &&
	       a.this_weight == b.this_weight && a.this_cost == b.this_cost &&
	       a.hist_max_weight == b.hist_max_weight && a.contraction_cost == b.contraction_cost &&
	       a.children_num == b.children_num;
}

void recontract(ct::TreeNode* node, ct::TreeNode* left, ct::TreeNode* right,
                const ct::FlatEdges& edges) {
	std::unique_ptr<ct::TreeNode> result(ct::contract(left, right, edges));
	node->replace_by(*result);
}

// Keep test allocations alive until the complete tree is installed.
struct PendingTree {
	std::vector<std::unique_ptr<ct::TreeNode>> nodes;

	ct::TreeNode* join(ct::TreeNode* left, ct::TreeNode* right) {
		auto node = std::make_unique<ct::TreeNode>();
		node->set_children(left, right);
		node->val.children_num = left->val.children_num + right->val.children_num;
		std::set_symmetric_difference(left->val.flat_inds.begin(), left->val.flat_inds.end(),
		                              right->val.flat_inds.begin(), right->val.flat_inds.end(),
		                              std::back_inserter(node->val.flat_inds));
		auto* result = node.get();
		nodes.push_back(std::move(node));
		return result;
	}

	void release() {
		for (auto& node : nodes)
			node.release();
		nodes.clear();
	}
};

struct Fixture {
	static net::Network<double, double> make_lat() {
		net::Network<double, double> lat;
		lat.add("a", std::log10(4.));
		lat.add("b", std::log10(32.));
		lat.add("c", std::log10(16.));
		lat.add("d", std::log10(2.));
		lat.add_edge("a", "b", "right", "left", std::log10(4.));
		lat.add_edge("b", "c", "right", "left", std::log10(8.));
		lat.add_edge("c", "d", "right", "left", std::log10(2.));
		return lat;
	}

	TestTree<> tree{make_lat()};
	ct::TreeNode *a, *b, *c, *d, *left, *right, *root;

	Fixture() {
		// Structural window tests deliberately exercise outer-product trees too.
		tree.agent.set_require_connected_output(false);
		PendingTree pending;
		a = tree.working_lat.at("a").val;
		b = tree.working_lat.at("b").val;
		c = tree.working_lat.at("c").val;
		d = tree.working_lat.at("d").val;
		left = pending.join(a, b);
		right = pending.join(c, d);
		root = pending.join(left, right);
		tree.tree = root;
		tree.built = true;
		pending.release();
	}
};

net::Network<double, double> make_isolated_lat(int size) {
	net::Network<double, double> lat;
	for (int i = 0; i < size; ++i)
		lat.add(std::to_string(i), 0.);
	return lat;
}

void test_defaults_and_edges() {
	static_assert(std::is_same_v<ct::TreeNode, tree::raw_tree<ct::NodeValue>>);
	static_assert(!std::is_default_constructible_v<ct::Tree<net::Network<double, double>>>);
	static_assert(!std::is_constructible_v<ct::Tree<net::Network<double, double>>, ct::FlatEdges>);
	static_assert(!std::is_constructible_v<ct::Tree<net::Network<double, double>>, ct::TreeNode*, ct::FlatEdges>);
	static_assert(!std::is_copy_constructible_v<ct::Tree<net::Network<double, double>>>);
	static_assert(!std::is_move_constructible_v<ct::Tree<net::Network<double, double>>>);
	static_assert(std::is_copy_constructible_v<ct::TreeWindow<net::Network<double, double>>>);
	ct::TreeNode node;
	require(node.is_leaf() && !node.parent, "default node links");
	require(node.val.this_cost == ct::cost_domain::additive_zero(), "default cost domain");
	require(node.val.this_weight == ct::cost_domain::weight_identity(), "default weight domain");
	auto edges = ct::FlatEdges::from_log10({0., 1., 2.});
	const double expected = ct::cost_domain::is_linear ? 10. : 2.;
	require(std::abs(edges.edge_weight[2] - expected) < 1e-12, "edge unit conversion");
	require(edges.edge_tag == std::vector<int>(3, 0), "scratch initialization");
	edges.edge_tag.pop_back();
	expect_invalid([&] { edges.validate(); });
	expect_invalid([&] { TestTree empty(make_isolated_lat(0)); });
	TestTree unbuilt(make_isolated_lat(1));
	bool unbuilt_cost_threw = false;
	try {
		unbuilt.contraction_cost();
	} catch (const std::logic_error&) {
		unbuilt_cost_threw = true;
	}
	require(unbuilt_cost_threw, "unbuilt tree has no root cost");
	TestTree single(make_isolated_lat(1));
	single.tree = single.working_lat.at("0").val;
	single.built = true;
	single.validate();
	auto singleton = single.global_window();
	initialize_counts(singleton);
	require(singleton.root == single.tree, "public tree assignment");
	const auto& const_single = single;
	require(const_single.contraction_cost() == ct::cost_domain::additive_zero(), "singleton tree cost");
	single.tree->val.contraction_cost = ct::cost_domain::cost_from_log(2.);
	require(const_single.contraction_cost() == single.tree->val.contraction_cost,
	        "tree cost reads the current root cache without recomputing or storing another copy");
}

net::Network<double, double> make_input_network() {
	net::Network<double, double> lat;
	lat.add("a", std::log10(30.));
	lat.add("b", std::log10(42.));
	lat.add("c", std::log10(7.));
	lat.add("isolated", 0.);
	lat.add_edge("a", "b", "z", "left_z", std::log10(2.));
	lat.add_edge("a", "b", "a", "left_a", std::log10(3.));
	lat.add_edge("b", "c", "right", "left", std::log10(7.));
	lat.add_ind("a", "external", std::log10(5.));
	return lat;
}

struct ThrowingBuilder {
	template <typename Net, typename Absorb, typename Contract>
	typename Net::NodeValType run(Net& lat, Absorb&& absorb, Contract&& contract,
	                              std::default_random_engine&) {
		const auto first = lat.begin()->first;
		const auto second = std::next(lat.begin())->first;
		lat.absorb(first, second, absorb, contract);
		throw std::runtime_error("test builder failure");
	}
};

void test_failed_build(TestTree<>& tree) {
	const auto leaves = tree.leaves;
	bool threw = false;
	try {
		std::default_random_engine rand(42);
		tree.agent.build_tree(ct::NonPreprocess{}, ThrowingBuilder{}, rand);
	} catch (const std::runtime_error& error) {
		threw = std::string(error.what()) == "test builder failure";
	}
	require(threw && !tree.tree && tree.leaves == leaves, "failed builder must preserve tree state");
	for (const auto& [key, node] : tree.working_lat)
		require(!node.val->parent, "failed builder must restore preprocessed frontier parents");
	tree.validate();
	std::ostringstream diagnosis;
	require(tree.working_lat.consistency(diagnosis), "failed builder must preserve network");
}

struct CountingPreprocessor {
	int calls = 0;
	template <typename Net, typename Absorb, typename Contract>
	void run(Net&, Absorb&&, Contract&&) { ++calls; }
};

struct TrialBuilder {
	std::vector<std::vector<std::string>> paths;
	std::vector<double> costs;
	std::vector<ct::TreeNode*> roots;
	int calls = 0;
	int fail_on = -1;

	template <typename Net, typename Absorb, typename Contract>
	typename Net::NodeValType run(Net& lat, Absorb&& absorb, Contract&& contract,
	                              std::default_random_engine& rand) {
		for (const auto& [key, node] : lat)
			require(!node.val->parent, "each trial starts from detached input subtrees");
		const int trial = calls++;
		if (trial == fail_on)
			return ThrowingBuilder{}.run(lat, absorb, contract, rand);
		auto* result = ct::PathBuilder<std::string>(paths.at(trial)).run(lat, absorb, contract, rand);
		costs.push_back(result->val.contraction_cost);
		roots.push_back(result);
		return result;
	}
};

void test_build_trials() {
	const std::vector<std::string> best_path{"b", "c", "a", "isolated"};
	std::vector<std::vector<std::string>> paths{
	    best_path, {"a", "b", "c", "isolated"}, {"a", "c", "b", "isolated"}};
	std::default_random_engine rand(123);
	for (int order = 0; order < 3; ++order) {
		TestTree tree(make_input_network());
		const auto leaves = tree.leaves;
		const auto weights = tree.flat_edges.edge_weight;
		CountingPreprocessor preprocess;
		TrialBuilder builder{paths};
		builder.paths.push_back(best_path);
		tree.agent.build_tree(preprocess, builder, rand, 4);
		const auto best = std::min_element(builder.costs.begin(), builder.costs.end()) - builder.costs.begin();
		require(preprocess.calls == 1 && builder.calls == 4, "preprocess once, then run every build trial");
		require(tree.tree == builder.roots[best] && tree.contraction_cost() == builder.costs[best],
		        "retain the cheapest trial and the earlier tree on ties");
		require(tree.leaves == leaves && tree.flat_edges.edge_weight == weights && tree.working_lat.size() == 4,
		        "build trials preserve input nodes and the working network");
		require(tree.agent.state() == ct::Agent<net::Network<double, double>>::State::idle,
		        "build trials return the Agent to idle");
		tree.validate();
		auto window = tree.global_window();
		tree.agent.validate(window);
		std::rotate(paths.begin(), paths.begin() + 1, paths.end());
	}

	TestTree failed(make_input_network());
	CountingPreprocessor preprocess;
	TrialBuilder builder{paths};
	builder.fail_on = 1;
	bool threw = false;
	try {
		failed.agent.build_tree(preprocess, builder, rand, 3);
	} catch (const std::runtime_error& error) {
		threw = std::string(error.what()) == "test builder failure";
	}
	require(threw && !failed.built && !failed.tree && preprocess.calls == 1 && builder.calls == 2,
	        "later trial failure must not install an earlier candidate");
	for (const auto& [key, node] : failed.working_lat)
		require(!node.val->parent, "later trial failure must detach the shared input subtrees");
	failed.validate();
	failed.agent.build_tree(ct::NonPreprocess{}, ct::RandomBuilder{}, rand, 2);
	failed.validate();

	TestTree unbuilt(make_input_network());
	CountingPreprocessor unused;
	for (const int trials : {0, -1})
		expect_invalid([&] { unbuilt.agent.build_tree(unused, ct::RandomBuilder{}, rand, trials); });
	require(unused.calls == 0 && !unbuilt.built && !unbuilt.tree, "reject invalid trials before preprocessing");
	TestTree single(make_isolated_lat(1));
	single.agent.build_tree(unused, ThrowingBuilder{}, rand, 4);
	require(single.built && unused.calls == 1, "one leaf needs preprocessing but no builder trials");
	single.validate();
}

void test_build() {
	std::default_random_engine rand(123);
	TestTree tree(make_input_network());
	test_failed_build(tree);
	const auto leaves = tree.leaves;
	const auto weights = tree.flat_edges.edge_weight;
	bool threw = false;
	try {
		tree.agent.build_tree(ct::NonPreprocess{}, nestopt::PathBuilder<std::string>({"a", "b"}), rand);
	} catch (const std::logic_error&) {
		threw = true;
	}
	require(threw && !tree.tree, "incomplete builder must not install a partial tree");
	tree.validate();
	nestopt::PathBuilder<std::string> path({"a", "b", "c", "isolated"});
	tree.agent.build_tree(ct::NonPreprocess{}, path, rand);
	tree.validate();
	ct::TreeWindow window(tree);
	require(*window.leaves == leaves && window.internal_nodes->size() == 3, "build reuses all leaves");
	require(tree.tree->val.children_num == 4, "built physical leaf count");
	require(tree.flat_edges.edge_weight == weights, "build preserves flat edge numbering and weights");
	require(tree.working_lat.size() == 4 && tree.working_lat.edges.size() == 4,
	        "build must retain the working network");
	std::ostringstream diagnosis;
	require(tree.working_lat.consistency(diagnosis), "built working network consistency");
	for (const auto& [key, node] : tree.working_lat)
		require(std::find(leaves.begin(), leaves.end(), node.val) != leaves.end(), "network leaf identity");
	require(std::abs(ct::cost_domain::to_log(tree.contraction_cost()) - std::log10(250.)) < 1e-6,
	        "path builder cost includes parallel bonds and disconnected scalar");
	require(tree.tree->val.flat_inds.size() == 1 &&
	            std::abs(ct::cost_domain::weight_score_to_log(tree.tree->val.this_weight) - std::log10(5.)) < 1e-10,
	        "built boundary keeps dangling edge");
	auto* built = tree.tree;
	threw = false;
	try {
		tree.agent.build_tree(ct::NonPreprocess{}, path, rand);
	} catch (const std::logic_error&) {
		threw = true;
	}
	require(threw && tree.tree == built, "build must not overwrite an existing tree");

	// Exercise actual RCC/partition paths, not just their small-part exact fallback.
	using Lat = net::Network<double, double, int, std::pair<int, int>>;
	Lat grid;
	for (int i = 0; i < 16; ++i)
		grid.add(i, (2 + (i % 4 != 0 && i % 4 != 3) + (i / 4 != 0 && i / 4 != 3)) * std::log10(2.));
	for (int i = 0; i < 16; ++i) {
		if (i % 4 < 3)
			grid.add_edge(i, i + 1, {i, i + 1}, {i, i + 1}, std::log10(2.));
		if (i / 4 < 3)
			grid.add_edge(i, i + 4, {i, i + 4}, {i, i + 4}, std::log10(2.));
	}
	auto check_builder = [&](auto builder) {
		TestTree connected(grid);
		const auto before = connected.leaves;
		connected.agent.build_tree(ct::NonPreprocess{}, builder, rand);
		connected.validate();
		ct::TreeWindow w(connected);
		require(*w.leaves == before && w.internal_nodes->size() == 15, "legacy builder on connected network");
		require(connected.tree->val.flat_inds.empty() && connected.tree->val.children_num == 16,
		        "legacy builder full contraction");
		auto nested = w;
		const auto old_nodes = *w.internal_nodes;
		const auto old_root = connected.tree->val;
		const auto saved = agent_of(nested).back_up(nested);
		operations(nested).rebuild_window(builder, rand);
		agent_of(nested).validate(nested);
		agent_of(w).validate(w);
		require(*w.internal_nodes == old_nodes && *nested.leaves == before,
		        "window builder reuses nodes without invalidating outer lists");
		operations(nested).restore(saved);
		require(same_value(connected.tree->val, old_root), "restore after window builder");
		agent_of(w).validate(w);
		TestTree disconnected(make_input_network());
		disconnected.agent.set_require_connected_output(false);
		disconnected.agent.build_tree(ct::NonPreprocess{}, builder, rand);
		disconnected.validate();
		ct::TreeWindow dw(disconnected);
		require(dw.leaves->size() == 4 && dw.internal_nodes->size() == 3, "legacy builder joins components");
		operations(dw).rebuild_window(builder, rand);
		agent_of(dw).validate(dw);
		disconnected.validate();
		require(disconnected.tree->val.flat_inds.size() == 1, "window builder preserves dangling edges");
	};
	check_builder(nestopt::RandomBuilder{});
	check_builder(nestopt::RandomClusterCoarsenBuilder{});
	nestopt::RandomClusterCoarsenBuilder uniform_cluster;
	uniform_cluster.seed_beta = 0.;
	check_builder(uniform_cluster);
	check_builder(nestopt::RandomPartitionBuilder{});
	TestTree exact(make_input_network());
	exact.agent.set_require_connected_output(false);
	exact.agent.build_tree(ct::NonPreprocess{}, nestopt::ExactBuilder{}, rand);
	exact.validate();
	require(ct::TreeWindow(exact).internal_nodes->size() == 3, "exact builder returns tree, not node key");
	auto exact_window = exact.global_window();
	const auto exact_nodes = *exact_window.internal_nodes;
	operations(exact_window).rebuild_window(ct::ExactBuilder{}, rand);
	agent_of(exact_window).validate(exact_window);
	require(std::unordered_set(exact_window.internal_nodes->begin(), exact_window.internal_nodes->end()) ==
	            std::unordered_set(exact_nodes.begin(), exact_nodes.end()),
	        "exact builder reuses the original node pool across disconnected components");
	TestTree bipath(make_input_network());
	bipath.agent.build_tree(ct::NonPreprocess{}, nestopt::BiPathBuilder<std::string>({{"b", "c"}, {"a", "b"}, {"a", "isolated"}}), rand);
	bipath.validate();
	require(ct::TreeWindow(bipath).internal_nodes->size() == 3, "pair-path builder");
	TestTree cleared(make_isolated_lat(1));
	cleared.clear();
	expect_invalid([&] { cleared.agent.build_tree(ct::NonPreprocess{}, ThrowingBuilder{}, rand); });
	TestTree single(make_isolated_lat(1));
	single.agent.build_tree(ct::NonPreprocess{}, ThrowingBuilder{}, rand);
	require(single.tree == single.leaves.front() && single.tree->is_leaf(), "singleton build reuses leaf");
}

void test_exact_builder_contractions() {
	ct::breadth_first_workspace workspace;
	workspace.reset(4);
	workspace.left_child[12] = 8;
	workspace.right_child[12] = 4;
	workspace.left_child[3] = 2;
	workspace.right_child[3] = 1;
	workspace.left_child[15] = 12;
	workspace.right_child[15] = 3;
	std::vector<std::pair<int, int>> contractions;
	const int root = ct::emit_builder_contractions(contractions, workspace, 15);
	require(root == 3 && contractions == std::vector<std::pair<int, int>>{{3, 2}, {1, 0}, {3, 1}},
	        "builder records preserve traversal order and the left survivor, not the smaller id");
	contractions.clear();
	require(ct::emit_builder_contractions(contractions, workspace, 4) == 2 && contractions.empty(),
	        "a singleton result needs no contraction");
}

void test_network_construction() {
	const auto input = make_input_network();
	TestTree imported(input);
	require(!imported.tree, "network construction must not build a contraction tree");
	require(imported.working_lat.size() == input.size(), "working network node count");
	require(imported.working_lat.edges.size() == input.edges.size(), "working network edge count");
	require(imported.flat_edges.edge_weight.size() == input.edges.size(), "flat edge count");
	require(imported.flat_edges.edge_tag == std::vector<int>(input.edges.size(), 0), "flat scratch");
	std::ostringstream diagnosis;
	require(input.consistency(diagnosis), "input network links changed");
	require(imported.working_lat.consistency(diagnosis), "working network links");
	int tensor_id = 0;
	for (const auto& [key, node] : imported.working_lat) {
		const auto& original = input.at(key);
		const auto* leaf = node.val;
		require(imported.leaves[tensor_id] == leaf, "initial leaves match working network");
		require(leaf && leaf->is_leaf() && !leaf->parent, "initial tree leaf links");
		require(leaf->val.tensor_id == tensor_id++, "tensor ids");
		require(leaf->val.children_num == 1, "initial leaf count");
		require(leaf->val.this_weight == ct::cost_domain::weight_from_log(original.val), "tensor weight");
		require(leaf->val.hist_max_weight == leaf->val.this_weight, "initial max weight");
		require(leaf->val.this_cost == ct::cost_domain::additive_zero() &&
		            leaf->val.contraction_cost == ct::cost_domain::additive_zero(), "initial cost");
		require(leaf->val.flat_inds.size() == node.inds.size(), "leaf boundary size");
		require(std::is_sorted(leaf->val.flat_inds.begin(), leaf->val.flat_inds.end()), "sorted boundary");
		for (const auto& [ind_key, ind] : node.inds) {
			const auto& original_ind = original.inds.at(ind_key);
			require(ind.val == ct::cost_domain::weight_from_log(original_ind.val), "bond weight");
			require(ind.is_dangling() == original_ind.is_dangling(), "dangling index");
			if (!ind.is_dangling())
				require(ind.nb_key() == original_ind.nb_key() &&
				            ind.nb_edgekey() == original_ind.nb_edgekey(), "bond endpoints");
		}
	}
	int edge_id = 0;
	for (const auto& edge : imported.working_lat.edges) {
		for (const auto ind : edge) {
			const auto& boundary = ind->second.node_itr->second.val->val.flat_inds;
			require(std::binary_search(boundary.begin(), boundary.end(), edge_id), "shared edge id");
			require(ind->second.val == imported.flat_edges.edge_weight[edge_id], "shared edge weight");
		}
		++edge_id;
	}
	imported.validate();
	imported.clear();
	require(imported.leaves.empty(), "clear leaves");
	require(imported.working_lat.empty() && imported.working_lat.edges.empty(), "clear working network");
	require(imported.flat_edges.edge_weight.empty() && imported.flat_edges.edge_tag.empty(), "clear edges");
	imported.clear();

	// The input may die immediately. The working network owns its links.
	TestTree independent(make_input_network());
	require(independent.working_lat.consistency(diagnosis), "temporary input lifetime");
	PendingTree pending;
	auto* a = independent.working_lat.at("a").val;
	auto* b = independent.working_lat.at("b").val;
	auto* c = independent.working_lat.at("c").val;
	auto* isolated = independent.working_lat.at("isolated").val;
	auto* root = pending.join(pending.join(a, b), pending.join(c, isolated));
	independent.tree = root;
	independent.built = true;
	pending.release();
	ct::TreeWindow window(independent);
	require(*window.leaves == std::vector{a, b, c, isolated}, "working network leaves reused");
	require(tree_window_peer_check(window), "imported window edge reference");
	independent.clear(); // Leaves must not be deleted again through working_lat.
	independent.validate();

	{ TestTree unbuilt(make_input_network()); } // Destructor before any builder runs.
	const net::Network<double, double> empty_input;
	expect_invalid([&] { TestTree empty(empty_input); });
	using IntegerLat = net::Network<double, double, int, std::pair<int, int>>;
	IntegerLat integer_input;
	integer_input.add(17, 1.);
	integer_input.add_ind(17, {3, 7}, 1.);
	TestTree integer_tree(integer_input);
	static_assert(std::is_same_v<decltype(integer_tree), TestTree<IntegerLat>>);
	require(integer_tree.working_lat.at(17).inds.contains({3, 7}), "preserved integer/pair keys");
	integer_tree.tree = integer_tree.working_lat.at(17).val;
	integer_tree.built = true;
	auto integer_window = integer_tree.global_window();
	initialize_counts(integer_window);
	agent_of(integer_window).validate(integer_window);

	auto invalid = make_input_network();
	invalid.edges.new_edge();
	expect_invalid([&] { TestTree rejected(invalid); });
}

void test_preprocess() {
	nestopt::Preprocess<std::string> preprocessor;
	std::default_random_engine rand(42);
	net::Network<double, double> lat;
	lat.add("a", std::log10(64.));
	lat.add("b", std::log10(128.));
	lat.add("c", std::log10(2048.));
	lat.add("d", std::log10(1024.));
	lat.add_edge("a", "b", "ab", "ab", std::log10(16.));
	lat.add_edge("a", "c", "ac", "ac", std::log10(2.));
	lat.add_edge("b", "c", "bc", "bc", std::log10(2.));
	lat.add_edge("b", "d", "bd", "bd", std::log10(2.));
	lat.add_edge("c", "d", "cd", "cd", std::log10(2.));
	lat.add_ind("a", "a_external", std::log10(2.));
	lat.add_ind("b", "b_external", std::log10(2.));
	lat.add_ind("c", "c_external", std::log10(256.));
	lat.add_ind("d", "d_external", std::log10(256.));
	TestTree tree(lat);
	const auto physical_leaves = tree.leaves;
	const auto weights = tree.flat_edges.edge_weight;
	const auto scratch = tree.flat_edges.edge_tag;
	std::vector<int> expected_boundary;
	std::set_symmetric_difference(physical_leaves[0]->val.flat_inds.begin(),
	                              physical_leaves[0]->val.flat_inds.end(),
	                              physical_leaves[1]->val.flat_inds.begin(),
	                              physical_leaves[1]->val.flat_inds.end(),
	                              std::back_inserter(expected_boundary));
	TestTree untouched(lat);
	const auto untouched_leaves = untouched.leaves;
	untouched.agent.build_tree(ct::NonPreprocess{}, ct::RandomBuilder{}, rand);
	require(untouched.leaves == untouched_leaves && untouched.working_lat.size() == lat.size(),
	        "no-op preprocessor preserves the frontier");
	bool builder_failed = false;
	try {
		tree.agent.build_tree(preprocessor, ThrowingBuilder{}, rand);
	} catch (const std::runtime_error& error) {
		builder_failed = std::string(error.what()) == "test builder failure";
	}
	require(builder_failed, "builder runs after preprocessing and can fail independently");
	require(!tree.tree && tree.leaves == physical_leaves, "preprocess preserves original tensor leaves");
	require(tree.working_lat.size() == 3, "preprocess reduces the working network");
	auto* ab = tree.working_lat.at("a").val;
	require(ab->left_child == physical_leaves[0] && ab->right_child == physical_leaves[1],
	        "preprocess preserves physical leaves below their parent");
	const auto preprocessed_leaves = std::vector{ab, physical_leaves[2], physical_leaves[3]};
	require(ab->val.tensor_id == -1 && ab->val.children_num == 2, "merged node identity");
	require(ab->val.flat_inds == expected_boundary, "merged boundary includes dangling edges");
	require(std::abs(ct::cost_domain::weight_score_to_log(ab->val.this_weight) - std::log10(32.)) < 1e-10,
	        "merged boundary weight");
	require(std::abs(ct::cost_domain::to_log(ab->val.this_cost) - std::log10(512.)) < 1e-10,
	        "merge cost");
	require(std::abs(ct::cost_domain::to_log(ab->val.contraction_cost) - std::log10(512.)) < 1e-6,
	        "merged total cost");
	require(tree.flat_edges.edge_weight == weights && tree.flat_edges.edge_tag == scratch,
	        "preprocess must not renumber or remove flat edges");
	std::ostringstream diagnosis;
	require(tree.working_lat.consistency(diagnosis), "preprocessed network consistency");
	tree.validate();
	try {
		tree.agent.build_tree(preprocessor, ThrowingBuilder{}, rand);
	} catch (const std::runtime_error&) {}
	require(tree.leaves == physical_leaves && tree.working_lat.at("a").val == ab &&
	            tree.working_lat.size() == 3, "preprocess reaches a fixed point");

	// Building above the new leaves must not expose their physical children.
	test_failed_build(tree);
	tree.agent.build_tree(ct::NonPreprocess{}, nestopt::RandomBuilder{}, rand, 3);
	require(tree.working_lat.size() == 3 && tree.working_lat.at("a").val == ab,
	        "build retains preprocessed working network");
	auto global = tree.global_window();
	require(*global.leaves == physical_leaves && global.internal_nodes->size() == 3,
	        "global window always reaches the original tensors");
	auto window = tree.preprocessed_window();
	initialize_counts(window);
	require(*window.leaves == preprocessed_leaves && window.internal_nodes->size() == 2,
	        "whole window uses preprocessed leaves");
	require(std::find(window.internal_nodes->begin(), window.internal_nodes->end(), ab) == window.internal_nodes->end(),
	        "preprocess internal nodes remain frozen");
	operations(window).set_leaves(physical_leaves);
	require(window.internal_nodes->size() == 3, "physical leaves are still accessible");
	require(tree.leaves == physical_leaves, "window frontier does not change original tensor leaves");
	bool threw = false;
	try {
		tree.agent.build_tree(preprocessor, ThrowingBuilder{}, rand);
	} catch (const std::logic_error&) {
		threw = true;
	}
	require(threw && tree.leaves == physical_leaves, "preprocess must not overwrite a built tree");
	tree.clear();
	require(tree.leaves.empty(), "clear preprocessed tree leaves");

	TestTree skipped(lat);
	nestopt::Preprocess<std::string> skip_pair({"a", "b"});
	const auto skipped_leaves = skipped.leaves;
	skipped.agent.build_tree(skip_pair, ct::RandomBuilder{}, rand);
	require(skipped.leaves == skipped_leaves && skipped.working_lat.size() == lat.size(),
	        "preprocessor options control which tensors may be absorbed");
	skipped.validate();

	// Multiple absorbs keep the cost of earlier merges and work in both domains.
	net::Network<double, double> chain;
	chain.add("a", std::log10(4.));
	chain.add("b", std::log10(32.));
	chain.add("c", std::log10(8.));
	chain.add_edge("a", "b", "ab", "ab", std::log10(4.));
	chain.add_edge("b", "c", "bc", "bc", std::log10(8.));
	{
		TestTree reduced(chain);
		reduced.agent.build_tree(preprocessor, ThrowingBuilder{}, rand);
		require(reduced.leaves.size() == 3 && reduced.working_lat.size() == 1 &&
		            reduced.tree == reduced.working_lat.begin()->second.val,
		        "fully preprocessed frontier becomes the completed tree");
		const auto& value = reduced.tree->val;
		require(value.children_num == 3 && value.flat_inds.empty(), "fully preprocessed subtree");
		require(std::abs(ct::cost_domain::to_log(value.contraction_cost) - std::log10(40.)) < 1e-6,
		        "preprocess accumulates previous contraction costs");
		require(reduced.flat_edges.edge_weight.size() == 2 && reduced.working_lat.edges.empty(),
		        "original flat edges survive absorption");
		reduced.validate();
	} // No builder call is needed after preprocessing leaves a single node.
	TestTree reduced(chain);
	reduced.agent.build_tree(preprocessor, ThrowingBuilder{}, rand);
	auto* reduced_leaf = reduced.tree;
	const auto summary = reduced.preprocessing_summary();
	require(summary.contractions == 2 &&
	            std::abs(ct::cost_domain::to_log(summary.total_cost) - std::log10(40.)) < 1e-6,
	        "preprocessing summary counts and sums frozen contractions");
	require(reduced.tree == reduced_leaf && reduced.preprocessed_window().internal_nodes->empty() &&
	            reduced.global_window().internal_nodes->size() == 2,
	        "build uses fully preprocessed subtree without another contraction");
	TestTree isolated(make_isolated_lat(2));
	const auto before = isolated.leaves;
	isolated.agent.build_tree(preprocessor, ct::RandomBuilder{}, rand);
	require(isolated.leaves == before, "isolated nodes are not absorbed");

	net::Network<double, double> disjoint_pairs;
	for (const auto* node : {"a", "b"})
		disjoint_pairs.add(node, std::log10(2.));
	for (const auto* node : {"c", "d"})
		disjoint_pairs.add(node, std::log10(3.));
	disjoint_pairs.add_edge("a", "b", "ab", "ba", std::log10(2.));
	disjoint_pairs.add_edge("c", "d", "cd", "dc", std::log10(3.));
	TestTree disjoint(disjoint_pairs);
	disjoint.agent.build_tree(preprocessor, ct::RandomBuilder{}, rand);
	const auto disjoint_summary = disjoint.preprocessing_summary();
	require(disjoint.working_lat.size() == 2 && disjoint_summary.contractions == 2 &&
	            std::abs(ct::cost_domain::to_log(disjoint_summary.total_cost) - std::log10(5.)) < 1e-6,
	        "preprocessing summary sums disjoint frozen subtrees without double counting");
	expect_invalid([&] { TestTree empty(make_isolated_lat(0)); });
}

net::Network<double, double> make_bounded_preprocess_network(double p, double q, double open = 1.,
                                                              bool third_neighbor = false) {
	net::Network<double, double> lat;
	const double a_extra = 4.;
	const double b_extra = 4.;
	lat.add("a", std::log10(p * a_extra));
	lat.add("b", std::log10(q * b_extra));
	lat.add("g", std::log10(p * q * open * (third_neighbor ? 2. : 1.)));
	for (const auto* leaf : {"a1", "a2", "b1", "b2"})
		lat.add(leaf, std::log10(2.));
	lat.add_edge("a", "g", "ag", "ga", std::log10(p));
	lat.add_edge("g", "b", "gb", "bg", std::log10(q));
	lat.add_edge("a", "a1", "aa1", "a1a", std::log10(2.));
	lat.add_edge("a", "a2", "aa2", "a2a", std::log10(2.));
	lat.add_edge("b", "b1", "bb1", "b1b", std::log10(2.));
	lat.add_edge("b", "b2", "bb2", "b2b", std::log10(2.));
	if (open > 1.)
		lat.add_ind("g", "open", std::log10(open));
	if (third_neighbor) {
		lat.add("c", std::log10(2.));
		lat.add_edge("g", "c", "gc", "cg", std::log10(2.));
	}
	return lat;
}

void test_bounded_preprocess() {
	// Keep this two-neighbor test independent of the supported one-neighbor reductions.
	ct::Preprocess<std::string> bounded({"a1", "a2", "b1", "b2", "c"}, ct::PreprocessMode::bounded);
	require(ct::preprocess_mode_name(ct::parse_preprocess_mode("none")) == "none" &&
	            ct::preprocess_mode_name(ct::parse_preprocess_mode("bounded")) == "bounded" &&
	            ct::preprocess_mode_name(ct::parse_preprocess_mode("unbounded")) == "unbounded",
	        "preprocessing mode names round trip");
	require(ct::parse_preprocess_mode("aggressive") == ct::PreprocessMode::unbounded,
	        "old option files select unbounded preprocessing");
	expect_invalid([] { (void)ct::parse_preprocess_mode("safe"); });

	std::default_random_engine rand(17);
	{
		TestTree tree(make_bounded_preprocess_network(8., 4., 2.));
		auto* a = tree.working_lat.at("a").val;
		auto* g = tree.working_lat.at("g").val;
		tree.agent.build_tree(bounded,
		                      ct::RandomBuilder{}, rand);
		require(tree.working_lat.size() == 6 && tree.working_lat.contains("a") &&
		            !tree.working_lat.contains("g"),
		        "bounded preprocessing absorbs toward p when p equals q times dangling weight");
		auto* ag = tree.working_lat.at("a").val;
		require(ag->left_child == a && ag->right_child == g,
		        "bounded preprocessing retains the selected target node key");
		const auto summary = tree.preprocessing_summary();
		require(summary.contractions == 1 &&
		            std::abs(ct::cost_domain::to_log(summary.total_cost) - std::log10(256.)) < 1e-6,
		        "bounded preprocessing reports its forced contraction cost");
	}
	{
		TestTree tree(make_bounded_preprocess_network(8., 4., 3.));
		tree.agent.build_tree(bounded,
		                      ct::RandomBuilder{}, rand);
		require(tree.working_lat.size() == 7 && tree.preprocessing_summary().contractions == 0,
		        "bounded preprocessing rejects q times dangling weight greater than p");
	}
	{
		TestTree tree(make_bounded_preprocess_network(8., 4., 2. * (1. + 5e-8)));
		tree.agent.build_tree(bounded,
		                      ct::RandomBuilder{}, rand);
		require(tree.working_lat.size() == 6,
		        "bounded preprocessing accepts roundoff-sized excess within tolerance");
	}
	{
		TestTree tree(make_bounded_preprocess_network(4., 8.));
		tree.agent.build_tree(bounded,
		                      ct::RandomBuilder{}, rand);
		require(tree.working_lat.size() == 6 && tree.working_lat.contains("b") &&
		            !tree.working_lat.contains("g"),
		        "bounded preprocessing selects the larger opposite bond");
	}
	{
		TestTree tree(make_bounded_preprocess_network(8., 4., 1., true));
		tree.agent.build_tree(bounded,
		                      ct::RandomBuilder{}, rand);
		require(tree.working_lat.size() == 8 && tree.preprocessing_summary().contractions == 0,
		        "bounded preprocessing requires exactly two distinct tensor neighbors");
	}
	{
		TestTree tree(make_bounded_preprocess_network(8., 4., 2.));
		tree.agent.build_tree(ct::Preprocess<std::string>{ct::PreprocessMode::none},
		                      ct::RandomBuilder{}, rand);
		const auto summary = tree.preprocessing_summary();
		require(tree.working_lat.size() == 7 && summary.contractions == 0 &&
		            summary.total_cost == ct::cost_domain::additive_zero(),
		        "none mode leaves the network and preprocessing total unchanged");
	}
}

void test_windows() {
	Fixture f;
	ct::TreeWindow whole(f.tree);
	require(whole.root == f.root, "whole root identity");
	require(*whole.leaves == std::vector{f.a, f.b, f.c, f.d}, "physical frontier");
	require(*whole.internal_nodes == std::vector{f.left, f.right, f.root}, "postorder including root");
	require(tree_window_peer_check(whole), "edge table must be shared");
	ct::TreeWindow frozen(f.tree, f.root, {f.left, f.right});
	require(*frozen.internal_nodes == std::vector{f.root}, "opaque subtrees");
	ct::TreeWindow local(f.tree, f.left, {f.a, f.b});
	require(*local.internal_nodes == std::vector{f.left}, "local internal nodes");
	ct::TreeWindow singleton(f.tree, f.left, {f.left});
	require(singleton.internal_nodes->empty(), "singleton window");
	ct::TreeWindow copied = frozen;
	copied.leaves->pop_back();
	require(frozen.leaves->size() == 2, "window lists must not alias");
	expect_invalid([&] { agent_of(copied).validate(copied); });
	frozen.flat_edges.edge_tag[0] = 17;
	require(whole.flat_edges.edge_tag[0] == 17, "shared scratch table");
	operations(frozen).set_leaves({f.a, f.b, f.right});
	require(*frozen.internal_nodes == std::vector{f.left, f.root}, "release updates node list");
	operations(frozen).set_leaves({f.left, f.right});
	require(*frozen.internal_nodes == std::vector{f.root}, "freeze updates node list");
	require(whole.leaves->size() == 4, "independent frontiers");
	require(f.root->val.children_num == 4, "frontier does not overwrite physical leaf count");
	f.tree.validate();
}

void test_global_window() {
	Fixture f;
	auto whole = f.tree.global_window();
	initialize_counts(whole);
	require(whole.root == f.tree.tree && *whole.leaves == f.tree.leaves, "global window uses current tree and leaves");
	require(*whole.internal_nodes == std::vector{f.left, f.right, f.root}, "global internal nodes");
	require(&whole.flat_edges == &f.tree.flat_edges && &whole.owner() == &f.tree, "global window shares tree context");
	ct::TreeWindow coarse(f.tree, f.root, {f.left, f.right});
	initialize_counts(coarse);
	require(*coarse.leaves == std::vector{f.left, f.right} && *coarse.internal_nodes == std::vector{f.root},
	        "explicit coarse window stops at its own leaves");
	require(*whole.leaves == std::vector{f.a, f.b, f.c, f.d}, "existing window keeps its own frontier list");
	agent_of(coarse).validate(coarse);
	ct::TreeWindow single(f.tree, f.root, {f.root});
	initialize_counts(single);
	require(*single.leaves == std::vector{f.root} && single.internal_nodes->empty(), "singleton frontier");
	require(*f.tree.global_window().leaves == f.tree.leaves &&
	            *f.tree.preprocessed_window().leaves == f.tree.leaves,
	        "without preprocessing both whole-tree windows use original tensors");
}

void check_available_nodes(ct::TreeWindow<net::Network<double, double>>& window, std::size_t size) {
	const std::unordered_set<ct::TreeNode*> leaves(window.leaves->begin(), window.leaves->end());
	std::unordered_set<ct::TreeNode*> expected;
	const std::size_t min_size = size == 2 ? 2 : std::max(size * 4 / 5, std::size_t{3});
	auto count = [&](auto&& self, ct::TreeNode* node) -> std::size_t {
		if (leaves.contains(node))
			return 1;
		const auto n = self(self, node->left_child) + self(self, node->right_child);
		if (n >= min_size)
			expected.insert(node);
		return n;
	};
	require(count(count, window.root) == window.leaves->size(), "reference frontier count");
	const auto& actual = operations(window).available_nodes(size);
	require(actual.size() == expected.size() &&
	            std::unordered_set<ct::TreeNode*>(actual.begin(), actual.end()) == expected,
	        "incremental roots must match a fresh frontier traversal");
	const auto* data = actual.data();
	const auto order = actual;
	require(operations(window).available_nodes(size).data() == data && operations(window).available_nodes(size) == order,
	        "same-size lookup must reuse the existing candidate array");
}

struct FixedRootChooser {
	ct::TreeNode* node;

	ct::TreeNode* run(const ct::TreeWindow<net::Network<double, double>>&, std::default_random_engine&) const {
		return node;
	}
};

void test_agent_work_on() {
	static_assert(std::is_default_constructible_v<ct::Agent<net::Network<double, double>>>);
	static_assert(!std::is_constructible_v<ct::Agent<net::Network<double, double>>, ct::Tree<net::Network<double, double>>&>);
	ct::Tree first(make_input_network());
	ct::Tree second(make_isolated_lat(2));
	ct::Agent<net::Network<double, double>> agent;
	agent.set_require_connected_output(false);
	std::default_random_engine rand(31);
	require(!agent.has_tree() && !agent.view(), "unbound agent has neither a tree nor a view");
	expect_logic_error([&] { agent.tree(); });
	expect_logic_error([&] { agent.tree_cost(); });
	expect_logic_error([&] { agent.tree_memory(); });
	expect_logic_error([&] { agent.build_tree(ct::NonPreprocess{}, ThrowingBuilder{}, rand); });

	const auto leaves = first.leaves;
	agent.work_on(first);
	agent.work_on(first);
	require(agent.has_tree() && &agent.tree() == &first && !first.tree && first.leaves == leaves,
	        "binding, including repeated binding, does not build or mutate the Tree");
	{
		ct::Agent<net::Network<double, double>> other;
		other.work_on(second);
		expect_logic_error([&] { agent.work_on(second); });
		require(&agent.tree() == &first && &other.tree() == &second,
		        "failed binding preserves both agents' ownership");
		expect_logic_error([&] { other.work_on(first); });
	}

	agent.work_on(second);
	ct::Agent<net::Network<double, double>> replacement;
	replacement.work_on(first);
	require(&agent.tree() == &second && &replacement.tree() == &first,
	        "idle rebinding releases the previous Tree");
	agent.build_tree(ct::NonPreprocess{}, ct::RandomBuilder{}, rand);
	auto global = second.global_window();
	TestOptimizer action{[&](auto& current) {
		expect_logic_error([&] { current.work_on(first); });
		expect_logic_error([&] { current.work_on(second); });
		expect_logic_error([&] { current.build_tree(ct::NonPreprocess{}, ThrowingBuilder{}, rand); });
		require(&current.tree() == &second && current.view() == &global,
		        "rejected binding/build requests preserve the active optimizer view");
	}};
	agent.optimize(global, action, window_cost(global), rand);
	require(!agent.view(), "work_on guards do not disrupt normal optimizer return");
	second.validate();

	ct::Agent<net::Network<double, double>> surviving_agent;
	{
		ct::Tree temporary(make_isolated_lat(1));
		surviving_agent.work_on(temporary);
		require(surviving_agent.has_tree(), "binding is visible before Tree destruction");
	}
	require(!surviving_agent.has_tree(), "Tree destruction unbinds its surviving Agent");
	expect_logic_error([&] { surviving_agent.tree(); });
	expect_logic_error([&] { surviving_agent.tree_cost(); });
	expect_logic_error([&] { surviving_agent.tree_memory(); });
	expect_logic_error([&] { surviving_agent.build_tree(ct::NonPreprocess{}, ThrowingBuilder{}, rand); });
}

void test_agent_scopes_and_nested_calls() {
	static_assert(!std::is_copy_constructible_v<ct::Agent<net::Network<double, double>>>);
	static_assert(!std::is_move_constructible_v<ct::Agent<net::Network<double, double>>>);
	Fixture f;
	auto& agent = f.tree.agent;
	require(agent.view() == nullptr, "a new agent has no implicit view");
	bool duplicate = false;
	try {
		ct::Agent<net::Network<double, double>> second;
		second.work_on(f.tree);
	} catch (const std::logic_error&) {
		duplicate = true;
	}
	require(duplicate && agent.view() == nullptr, "a second agent cannot claim the same tree");
	{
		ct::Tree separate(make_isolated_lat(1));
		{ ct::Agent<net::Network<double, double>> first; first.work_on(separate); }
		ct::Agent<net::Network<double, double>> next;
		next.work_on(separate);
	}

	auto global = f.tree.global_window();
	ct::TreeWindow coarse(f.tree, f.root, {f.left, f.right});
	const auto cost = f.root->val.contraction_cost;
	const auto maximum = f.root->val.hist_max_weight;

	struct LeafCheck : ct::CountedOptimizer {
		ct::Agent<net::Network<double, double>>* expected_agent;
		ct::TreeWindow<net::Network<double, double>>* expected_view;
		double expected_cost;
		bool run(ct::Agent<net::Network<double, double>>& agent, double cost, std::default_random_engine&) const {
			require(cost == expected_cost, "nested optimize forwards its explicit cost without recomputing it");
			require(&agent == expected_agent && agent.view() == expected_view,
			        "nested optimizer receives the same agent with its own view");
			require(agent.view()->root->val.leaf_num == 1, "singleton entry sets its leaf count");
			return false;
		}
	};
	struct Inner : ct::CountedOptimizer {
		ct::TreeWindow<net::Network<double, double>>* expected_view;
		bool success;
		bool run(ct::Agent<net::Network<double, double>>& agent, double, std::default_random_engine& rand) const {
			require(agent.view() == expected_view && expected_view->root->val.leaf_num == 2,
			        "child view is established before calling the optimizer");
			ct::TreeWindow singleton(agent.tree(), expected_view->root, {expected_view->root});
			const double input_cost = ct::cost_domain::cost_from_log(4.);
			require(!agent.optimize(singleton, LeafCheck{{}, &agent, &singleton, input_cost}, input_cost, rand), "forward nested false");
			require(agent.view() == expected_view && expected_view->root->val.leaf_num == 2,
			        "nested false restores the caller view and counts");
			return success;
		}
	};
	std::default_random_engine rand(901);
	TestOptimizer outer{[&](ct::Agent<net::Network<double, double>>& current) {
		require(&current == &agent && current.view() == &global && f.root->val.leaf_num == 4,
		        "top-level optimize establishes its view without a separate entry call");
		const auto* candidates = agent.available_nodes(3).data();
		for (const bool success : {true, false}) {
			require(agent.optimize(coarse, Inner{{}, &coarse, success}, window_cost(coarse), rand) == success, "forward optimizer result");
			require(agent.view() == &global && f.root->val.leaf_num == 4 &&
			            f.left->val.leaf_num == 2 && f.right->val.leaf_num == 2,
			        "return restores global counts, including opaque child frontier nodes");
			require(agent.available_nodes(3).data() == candidates, "nested calls retain the parent's root table");
			require(f.root->val.contraction_cost == cost && f.root->val.hist_max_weight == maximum,
			        "switching views never repairs numerical caches");
		}
	}};
	agent.optimize(global, outer, window_cost(global), rand);
	require(agent.view() == nullptr, "top-level return releases its view");
	require(!agent.optimize(coarse, Inner{{}, &coarse, false}, window_cost(coarse), rand) && agent.view() == nullptr,
	        "a later top-level call can use a different window and forward false");
	agent.optimize(global, outer, window_cost(global), rand);
#ifndef NDEBUG
	expect_invalid([&] {
		Fixture other;
		auto foreign = other.tree.global_window();
		agent.optimize(foreign, outer, window_cost(foreign), rand);
	});
	require(agent.view() == nullptr, "failed foreign entry preserves idle state");
#endif
	TestOptimizer throwing{[](ct::Agent<net::Network<double, double>>&) { throw std::runtime_error("test agent failure"); }};
	try {
		agent.optimize(global, throwing, window_cost(global), rand);
	} catch (const std::runtime_error&) {}
	require(agent.view() == nullptr, "an exception also releases the top-level view");
}

void test_agent_cost_queries() {
	Fixture f;
	recontract(f.left, f.a, f.b, f.tree.flat_edges);
	recontract(f.right, f.c, f.d, f.tree.flat_edges);
	recontract(f.root, f.left, f.right, f.tree.flat_edges);
	auto global = f.tree.global_window();
	ct::TreeWindow coarse(f.tree, f.root, {f.left, f.c, f.d});
	ct::TreeWindow singleton(f.tree, f.left, {f.left});
	auto& agent = f.tree.agent;
	const auto& reader = agent;
	const double coarse_cost = ct::cost_domain::combine_cost(f.right->val.this_cost, f.root->val.this_cost);
	const double stale_tree_cost = ct::cost_domain::cost_from_log(30.);
	const double stale_tree_memory = ct::cost_domain::weight_from_log(31.);
	f.root->val.contraction_cost = stale_tree_cost;
	f.root->val.hist_max_weight = stale_tree_memory;
	f.root->val.leaf_num = 777;
	const auto root_value = f.root->val;
	const auto frozen_value = f.left->val;

	require(reader.view() == nullptr && reader.tree_cost() == stale_tree_cost,
	        "tree_cost reads the cached total even without an active view");
	require(std::abs(reader.tree_memory() / 1e31 - 1.) < 1e-12,
	        "tree_memory converts the cached maximum to an element count");
	require(global.window_cost() == window_cost(global) && coarse.window_cost() == coarse_cost,
	        "windows can compute their own cost without an active Agent view");
	require(singleton.window_cost() == ct::cost_domain::additive_zero(),
	        "a singleton excludes all contractions inside its frontier leaf");
	require(same_value(f.root->val, root_value) && f.root->val.leaf_num == 777 &&
	            same_value(f.left->val, frozen_value) && agent.view() == nullptr,
	        "cost queries do not repair node values, prepare counts or switch view");

	std::default_random_engine rand(72);
	TestOptimizer empty_query{[&](ct::Agent<net::Network<double, double>>& current) {
		require(current.view() == &singleton && current.window_cost() == ct::cost_domain::additive_zero(),
		        "singleton window cost is zero even when its subtree has a cost");
	}};
	TestOptimizer query{[&](ct::Agent<net::Network<double, double>>& current) {
		const auto count = f.root->val.leaf_num;
		f.root->val.leaf_num = 777;
		require(reader.window_cost() == coarse_cost, "window cost ignores counts and opaque leaf subtrees");
		require(same_value(f.root->val, root_value) && f.root->val.leaf_num == 777 &&
		            same_value(f.left->val, frozen_value) && current.view() == &coarse,
		        "window query changes neither node values, counts nor the active view");
		f.root->val.leaf_num = count;
		current.optimize(singleton, empty_query, ct::cost_domain::additive_zero(), rand);
		require(current.window_cost() == coarse_cost, "window query follows the restored caller view");
		f.root->val.this_cost = ct::cost_domain::cost_from_log(5.);
		const double updated = ct::cost_domain::combine_cost(f.right->val.this_cost, f.root->val.this_cost);
		require(updated != coarse_cost && current.window_cost() == updated && coarse.window_cost() == updated,
		        "every window query reads the latest this_cost");
		require(current.tree_cost() == stale_tree_cost, "window query does not implicitly repair tree cost");
		require(std::abs(current.tree_memory() / 1e31 - 1.) < 1e-12,
		        "window query does not implicitly repair tree memory");
		require(current.fix_cost() == updated, "repair and window query agree on window-only cost");
		require(current.tree_cost() == ct::cost_domain::combine_cost(
		            f.root->left_child->val.contraction_cost, f.root->right_child->val.contraction_cost,
		            f.root->val.this_cost), "tree_cost sees the explicitly repaired total");
		require(std::abs(std::log10(current.tree_memory()) - ct::cost_domain::weight_score_to_log(
		            std::max({f.root->left_child->val.hist_max_weight,
		                      f.root->right_child->val.hist_max_weight, f.root->val.this_weight}))) < 1e-12,
		        "tree_memory sees the explicitly repaired maximum");
	}};
	TestOptimizer outer{[&](ct::Agent<net::Network<double, double>>& current) {
		require(current.window_cost() == window_cost(global), "global query sums all local contractions");
		current.optimize(coarse, query, coarse_cost, rand);
		require(current.window_cost() == window_cost(global), "return switches window query back to global");
	}};
	agent.optimize(global, outer, window_cost(global), rand);
	require(reader.view() == nullptr, "cost queries do not extend the active view's lifetime");
	require(global.window_cost() == window_cost(global), "window query also works after optimization");

	TestTree unbuilt(make_isolated_lat(1));
	bool threw = false;
	try {
		unbuilt.agent.tree_memory();
	} catch (const std::logic_error&) {
		threw = true;
	}
	require(threw, "tree_memory requires a built tree");
}

void test_optimizer_lifecycle_hooks() {
	struct Optimizer : ct::CountedOptimizer {
		std::vector<int> events;
		bool fail_init = false;
		bool nested = false;

		void init(ct::Agent<net::Network<double, double>>& agent) {
			events.push_back(1);
			require(agent.view() != nullptr, "init sees the new view");
			if (fail_init)
				throw std::runtime_error("test init failure");
			ct::CountedOptimizer::init(agent);
		}
		bool run(ct::Agent<net::Network<double, double>>& agent, double cost, std::default_random_engine& rand) {
			events.push_back(2);
			require(agent.view()->root->val.leaf_num == agent.view()->leaves->size(),
			        "counted init runs before optimizer run");
			if (!nested) {
				nested = true;
				require(!agent.optimize(*agent.view(), *this, cost, rand), "same-view result is forwarded");
			}
			return false;
		}
		void finish(ct::Agent<net::Network<double, double>>& agent, ct::TreeWindow<net::Network<double, double>>* parent) {
			events.push_back(3);
			require(parent && agent.view() != parent, "finish sees the child view and its parent");
			ct::CountedOptimizer::finish(agent, parent);
			require(parent->root->val.leaf_num == parent->leaves->size(),
			        "finish restores parent counts before returning");
		}
	};
	Fixture f;
	auto global = f.tree.global_window();
	ct::TreeWindow child(f.tree, f.root, {f.left, f.right});
	std::default_random_engine rand(903);
	Optimizer optimizer;
	TestOptimizer outer{[&](ct::Agent<net::Network<double, double>>& agent) {
		require(!agent.optimize(child, optimizer, window_cost(child), rand), "false still finishes normally");
		require(optimizer.events == std::vector<int>{1, 2, 2, 3},
		        "same-view reentry must not duplicate lifecycle hooks");
		require(agent.view() == &global && f.root->val.leaf_num == 4,
		        "finish precedes the parent view restoration");
		optimizer.fail_init = true;
		optimizer.events.clear();
		bool threw = false;
		try {
			agent.optimize(child, optimizer, window_cost(child), rand);
		} catch (const std::runtime_error&) {
			threw = true;
		}
		require(threw && optimizer.events == std::vector<int>{1} && agent.view() == &global,
		        "init failure restores the view without running or finishing an incomplete operation");
	}};
	f.tree.agent.optimize(global, outer, window_cost(global), rand);
}

struct LastRootChooser {
	int calls = 0;
	const ct::TreeWindow<net::Network<double, double>>* seen_window = nullptr;
	std::size_t seen_leaf_count = 0;

	ct::TreeNode* run(const ct::TreeWindow<net::Network<double, double>>& window, std::default_random_engine&) {
		++calls;
		seen_window = &window;
		seen_leaf_count = window.leaves->size();
		return window.available_nodes().back();
	}
};

void test_available_nodes() {
	Fixture f;
	std::default_random_engine rand(37);
	ct::RandomRootChooser chooser;
	ct::RandomExpander expander;
	auto window = f.tree.global_window();
	initialize_counts(window);
	check_available_nodes(window, 2);
	require(operations(window).available_nodes(2).size() == 3, "all binary internal nodes can host size two");
	LastRootChooser last;
	require(operations(window).choose_sub_window(last, expander, 2, rand).first.root == operations(window).available_nodes(2).back() && last.calls == 1,
	        "chooser receives candidates and keeps its own state without a base class");
	require(last.seen_window == &window && last.seen_leaf_count == window.leaves->size(),
	        "chooser receives the calling window by const reference");
	require(operations(window).choose_sub_window(LastRootChooser{}, expander, 2, rand).first.root == operations(window).available_nodes(2).back(),
	        "temporary chooser follows the builder calling convention");
	struct LeafRootChooser {
		ct::TreeNode* run(const ct::TreeWindow<net::Network<double, double>>& view, std::default_random_engine&) {
			return view.leaves->front();
		}
	} invalid_chooser;
#ifndef NDEBUG
	expect_invalid([&] { operations(window).choose_sub_window(invalid_chooser, expander, 2, rand); });
#else
	require(operations(window).choose_sub_window(invalid_chooser, expander, 2, rand).first.root == window.leaves->front(),
	        "release trusts the chooser without a second membership lookup");
#endif
	check_available_nodes(window, 3);
	const auto [choice, choice_cost] = operations(window).choose_sub_window(chooser, expander, 3, rand);
	require(choice.root == f.root && choice.leaves->size() == 3, "selection expands to the requested size");
	expect_invalid([&] { operations(window).choose_sub_window(chooser, expander, 1, rand); });
	check_available_nodes(window, 5);
	require(operations(window).choose_sub_window(chooser, expander, 5, rand).first.root == f.root,
	        "four leaves satisfy 80 percent of target size five");
	check_available_nodes(window, 7);
	bool threw = false;
	try {
		operations(window).choose_sub_window(chooser, expander, 7, rand);
	} catch (const std::runtime_error&) {
		threw = true;
	}
	require(threw, "root request must fail below the 80-percent minimum");
	check_available_nodes(window, 3);
	auto edit = window;
	auto other_view = window;
	const auto saved = agent_of(edit).back_up(edit);
	operations(edit).rebuild_window(nestopt::PathBuilder<int>({2, 3, 0, 1}), rand);
	operations(window).update_available_nodes(edit);
	operations(other_view).update_available_nodes(edit);
	check_available_nodes(window, 3);
	check_available_nodes(other_view, 3);
	require(operations(window).available_nodes(3).size() == 2, "reused internal node becomes eligible");
	operations(window).restore(edit, saved);
	operations(other_view).update_available_nodes(edit);
	check_available_nodes(window, 3);
	check_available_nodes(other_view, 3);
	require(operations(window).available_nodes(3) == std::vector{f.root}, "restore removes ineligible node");

	// Counts are relative to each view, not the physical children_num field.
	ct::TreeWindow coarse(f.tree, f.root, {f.left, f.c, f.d});
	initialize_counts(coarse);
	check_available_nodes(coarse, 2);
	require(operations(coarse).choose_sub_window(last, expander, 2, rand).first.root == operations(coarse).available_nodes(2).back() &&
	            last.seen_window == &coarse && last.seen_leaf_count == 3,
	        "chooser sees the current coarse frontier, not the whole tree's leaves");
	require(operations(coarse).available_nodes(2).size() == 2, "coarse leaf is not an available internal node");
	check_available_nodes(coarse, 4);
	require(operations(coarse).available_nodes(4) == std::vector{f.root}, "three coarse leaves can host target size four");
	check_available_nodes(coarse, 5);
	require(operations(coarse).available_nodes(5).empty() && f.root->val.children_num == 4,
	        "eligibility uses coarse leaves rather than physical tensors");
	operations(coarse).set_leaves({f.left, f.right});
	initialize_counts(coarse);
	check_available_nodes(coarse, 2);
	require(operations(coarse).available_nodes(2) == std::vector{f.root}, "frontier change invalidates same-size cache");
#ifndef NDEBUG
	ct::TreeWindow hidden(f.tree, f.left, {f.a, f.b});
	expect_invalid([&] { operations(coarse).update_available_nodes(hidden); });
	check_available_nodes(coarse, 2);
	Fixture foreign;
	auto foreign_window = foreign.tree.global_window();
	initialize_counts(foreign_window);
	expect_invalid([&] { operations(window).update_available_nodes(foreign_window); });
	const auto foreign_saved = agent_of(foreign_window).back_up(foreign_window);
	expect_invalid([&] { operations(window).restore(foreign_window, foreign_saved); });
	expect_invalid([&] { operations(window).restore(edit, foreign_saved); });
	initialize_counts(window);
	check_available_nodes(window, 3);
#endif

	// A full-window rebuild invalidates its own cache; other views update explicitly.
	initialize_counts(window);
	operations(window).rebuild_window(nestopt::PathBuilder<int>({0, 1, 2, 3}), rand);
	check_available_nodes(window, 3);
	operations(window).restore(window, saved);
	check_available_nodes(window, 3);
	ct::TreeWindow singleton(f.tree, f.root, {f.root});
	require(operations(singleton).available_nodes(2).empty(), "singleton has no optimization roots");
}

std::size_t visible_node_count(const ct::TreeWindow<net::Network<double, double>>& window, ct::TreeNode* node, std::size_t depth) {
	if (depth == 1 || window.is_leaf(node))
		return 1;
	return 1 + visible_node_count(window, node->left_child, depth - 1) +
	       visible_node_count(window, node->right_child, depth - 1);
}

std::size_t window_leaf_count(const ct::TreeWindow<net::Network<double, double>>& window, ct::TreeNode* node) {
	if (window.is_leaf(node))
		return 1;
	return window_leaf_count(window, node->left_child) + window_leaf_count(window, node->right_child);
}

void check_balance_roots(ct::TreeWindow<net::Network<double, double>>& window, ct::BalanceRootChooser& chooser) {
	operations(window).call([&](ct::Agent<net::Network<double, double>>& agent) {
		for (const std::size_t size : {2, 3, 4, 5, 8}) {
			const auto roots = agent.available_nodes(size);
			require(window.sub_window_size() == size, "chooser can read the prepared target size");
			for (const bool local : {true, false}) {
				chooser.local_counts = local;
				for (const double floor : {0., 0.1}) {
					chooser.weight_floor = floor;
					std::vector<double> weights;
					for (auto* root : roots) {
						const double left = local ? visible_node_count(window, root->left_child, size / 2)
						                          : window_leaf_count(window, root->left_child);
						const double right = local ? visible_node_count(window, root->right_child, size / 2)
						                           : window_leaf_count(window, root->right_child);
						weights.push_back(4. * left * right / ((left + right) * (left + right)) + floor);
					}
					std::default_random_engine actual(72), expected(72);
					for (int draw = 0; draw < 128; ++draw) {
						auto* wanted = roots[std::discrete_distribution<std::size_t>(weights.begin(), weights.end())(expected)];
						require(chooser.run(window, actual) == wanted,
						        "balance sampling matches direct reference weights in candidate order");
					}
				}
			}
			require(agent.available_nodes() == roots, "balance chooser does not reorder candidates");
		}
		for (auto* node : *window.internal_nodes)
			require(node->val.leaf_num == window_leaf_count(window, node), "balance chooser leaves layer counts intact");
		for (auto* leaf : *window.leaves)
			require(leaf->val.leaf_num == 1, "balance chooser leaves frontier counts intact");
		agent.clear_available_nodes();
		require(window.sub_window_size() == 0, "clearing candidates clears the prepared size");
	});
}

void test_balance_roots() {
	TestTree tree(make_isolated_lat(12));
	tree.agent.set_require_connected_output(false);
	PendingTree pending;
	const auto& leaves = tree.leaves;
	auto* left = pending.join(pending.join(leaves[0], leaves[1]), pending.join(leaves[2], leaves[3]));
	auto* middle = pending.join(pending.join(pending.join(leaves[4], leaves[5]), leaves[6]), leaves[7]);
	auto* right = pending.join(pending.join(pending.join(leaves[8], leaves[9]), leaves[10]), leaves[11]);
	tree.tree = pending.join(pending.join(left, middle), right);
	tree.built = true;
	pending.release();
	auto window = tree.global_window();
	ct::BalanceRootChooser chooser;
	require(chooser.local_counts && chooser.weight_floor == 0., "balance defaults to local counts without a floor");
	check_balance_roots(window, chooser);
	std::reverse(window.internal_nodes->begin(), window.internal_nodes->end());
	check_balance_roots(window, chooser);

	std::vector<ct::TreeNode*> coarse_leaves{left};
	coarse_leaves.insert(coarse_leaves.end(), leaves.begin() + 4, leaves.end());
	ct::TreeWindow coarse(tree, tree.tree, coarse_leaves);
	check_balance_roots(coarse, chooser);
	require(visible_node_count(coarse, left, 50) == 1, "coarse leaves are opaque to local counts");
	require(visible_node_count(window, left, 2) == 3 && window_leaf_count(window, left) == 4,
	        "local counts are visible nodes, not capped leaf counts");

	std::default_random_engine rand(73);
	ct::RandomExpander expander;
	chooser.local_counts = true;
	chooser.weight_floor = 0.;
	operations(coarse).call([&](ct::Agent<net::Network<double, double>>& agent) {
		const auto before = *coarse.internal_nodes;
		for (int i = 0; i < 32; ++i) {
			auto [sub, cost] = agent.choose_sub_window(chooser, expander, 8, rand);
			agent.validate(sub);
			require(sub.leaves->size() == std::min(std::size_t{8}, sub.root->val.leaf_num),
			        "balance integrates with Agent's 80-percent window selection");
			require(cost == window_cost(sub), "balance selection retains expansion cost accounting");
		}
		require(*coarse.internal_nodes == before, "balance selection does not modify the tree or node pool");
	});

	// The same chooser must recompute weights after a build, a restore, or a view change.
	const auto saved = agent_of(window).back_up(window);
	operations(window).rebuild_window(nestopt::PathBuilder<int>({11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0}), rand);
	check_balance_roots(window, chooser);
	operations(window).restore(saved);
	check_balance_roots(coarse, chooser);
	check_balance_roots(window, chooser);
	tree.validate();
}

void test_unordered_incremental_roots() {
	Fixture f;
	recontract(f.left, f.a, f.b, f.tree.flat_edges);
	recontract(f.right, f.left, f.c, f.tree.flat_edges);
	recontract(f.root, f.right, f.d, f.tree.flat_edges);
	auto parent = f.tree.global_window();
	initialize_counts(parent);
	auto sub = parent;
	const auto nodes = *sub.internal_nodes;
	operations(parent).available_nodes(5);

	// Reuse the same nodes, but reverse the dependency between left and right.
	recontract(f.right, f.a, f.c, f.tree.flat_edges);
	recontract(f.left, f.right, f.b, f.tree.flat_edges);
	recontract(f.root, f.left, f.d, f.tree.flat_edges);
	operations(parent).update_available_nodes(sub);
	check_available_nodes(parent, 5);
	require(operations(parent).available_nodes(5) == std::vector{f.root}, "stale child counts must not add an extra root");
	require(*sub.internal_nodes == nodes && *parent.internal_nodes == nodes,
	        "incremental update must not rebuild or reorder node pools");

	for (const std::size_t size : {2, 3, 4, 5}) {
		operations(parent).available_nodes(size);
		std::reverse(sub.internal_nodes->begin(), sub.internal_nodes->end());
		operations(parent).update_available_nodes(sub);
		check_available_nodes(parent, size);
	}
	f.tree.validate();
}

void test_coarse_count_recovery() {
	struct Inner : ct::CountedOptimizer {
		bool prepare_roots;
		bool success;

		bool run(ct::Agent<net::Network<double, double>>& agent, double, std::default_random_engine&) {
			auto& window = *agent.view();
			require(window.root->val.leaf_num == 2 && window.leaves->back()->val.leaf_num == 1,
			        "optimize prepares child counts before run, without requiring a root lookup");
			if (prepare_roots)
				agent.available_nodes(2);
			window.leaves->back()->val.contraction_cost = ct::cost_domain::additive_zero();
			window.leaves->back()->val.hist_max_weight = ct::cost_domain::weight_identity();
			window.root->val.contraction_cost = ct::cost_domain::additive_zero();
			return success;
		}
	};
	Fixture f;
	std::default_random_engine rand(38);
	recontract(f.left, f.a, f.b, f.tree.flat_edges);
	recontract(f.right, f.c, f.d, f.tree.flat_edges);
	recontract(f.root, f.left, f.right, f.tree.flat_edges);
	ct::TreeWindow parent(f.tree, f.root, {f.left, f.c, f.d});
	ct::TreeWindow child(f.tree, f.root, {f.left, f.right});
	operations(parent).call([&](ct::Agent<net::Network<double, double>>& agent) {
		operations(parent).available_nodes(2);
		const auto candidates = parent.available_nodes();
		const auto frozen = f.left->val;
		const auto right = f.right->val;
		const auto saved = agent_of(child).back_up(child);
		// Hidden descendants are not leaves of the parent's count layer.
		f.a->val.leaf_num = 77;
		f.b->val.leaf_num = 88;
		for (int i = 0; i < 3; ++i) {
			const auto child_cost = window_cost(child);
			Inner inner{{}, i != 0, i % 2 == 0};
			require(operations(parent).optimize(child, inner, window_cost(child), rand) == inner.success,
			        "count restoration must not depend on success or child candidate initialization");
			require(f.root->val.leaf_num == 3 && f.right->val.leaf_num == 2 &&
			            f.left->val.leaf_num == 1 && f.c->val.leaf_num == 1 && f.d->val.leaf_num == 1,
			        "return restores child-frontier counts from their children");
			require(f.a->val.leaf_num == 77 && f.b->val.leaf_num == 88 &&
			            same_value(f.left->val, frozen),
			        "return restores counts without touching opaque parent leaves");
			require(f.root->val.contraction_cost == ct::cost_domain::additive_zero() &&
			            f.right->val.contraction_cost == ct::cost_domain::additive_zero() &&
			            f.right->val.hist_max_weight == ct::cost_domain::weight_identity() &&
			            window_cost(child) == child_cost,
			        "cross-layer return leaves cost and maximum repair to the caller");
			require(parent.available_nodes() == candidates && child.available_nodes().empty(),
			        "unchanged root keeps its candidate position and child cache is invalidated");
			operations(parent).fix_cost();
			require(same_value(f.left->val, frozen) && same_value(f.right->val, right) &&
			            f.root->val.contraction_cost == ct::cost_domain::combine_cost(
			                f.left->val.contraction_cost, f.right->val.contraction_cost, f.root->val.this_cost),
			        "explicit repair fixes parent internals while preserving its opaque leaves");
			// Restore also recounts on demand, without an active child count layer.
			operations(parent).restore(child, saved);
			check_available_nodes(parent, 2);
			require(f.root->val.leaf_num == 3 && f.right->val.leaf_num == 2 && f.left->val.leaf_num == 1,
			        "restore recovers counts without saved per-node count metadata");
		}
	});
}

void test_optimize_counts_without_candidates() {
	struct SingletonOptimizer : ct::CountedOptimizer {
		bool run(ct::Agent<net::Network<double, double>>& agent, double, std::default_random_engine&) const {
			auto& window = *agent.view();
			require(window.leaves->size() == 1 && window.root->val.leaf_num == 1,
			        "nested singleton starts with its own count");
			return false;
		}
	};
	struct Inner : ct::CountedOptimizer {
		bool success;

		bool run(ct::Agent<net::Network<double, double>>& agent, double, std::default_random_engine& rand) const {
			auto& window = *agent.view();
			require(window.root->val.leaf_num == 2 && window.available_nodes().empty(),
			        "child counts are ready before any candidate table exists");
			for (auto* leaf : *window.leaves)
				require(leaf->val.leaf_num == 1, "child frontier is ready on entry");
			ct::TreeWindow singleton(window.owner(), window.root, {window.root});
			require(!agent.optimize(singleton, SingletonOptimizer{}, window_cost(singleton), rand),
			        "nested false result is forwarded");
			require(window.root->val.leaf_num == 2,
			        "nested return restores its caller even without a candidate table");
			agent.rebuild_window(nestopt::PathBuilder<int>({1, 0}), rand);
			require(window.root->val.leaf_num == 2,
			        "builder keeps the current layer's counts");
			return success;
		}
	};
	Fixture f;
	std::default_random_engine rand(39);
	ct::TreeWindow parent(f.tree, f.root, {f.left, f.c, f.d});
	ct::TreeWindow child(f.tree, f.root, {f.left, f.right});
	initialize_counts(parent);
	f.a->val.leaf_num = 77;
	f.b->val.leaf_num = 88;
	for (const bool success : {true, false, true}) {
		require(operations(parent).optimize(child, Inner{{}, success}, window_cost(child), rand) == success,
		        "optimizer result does not control count restoration");
		require(f.root->val.leaf_num == 3 && f.left->val.leaf_num == 1 &&
		            f.right->val.leaf_num == 2 && f.c->val.leaf_num == 1 && f.d->val.leaf_num == 1,
		        "parent counts are restored without ever choosing a root");
		require(f.a->val.leaf_num == 77 && f.b->val.leaf_num == 88,
		        "count restoration never enters an opaque parent leaf");
		require(parent.available_nodes().empty() && child.available_nodes().empty(),
		        "count maintenance does not allocate candidate tables");
	}
	const auto saved = agent_of(child).back_up(child);
	operations(parent).optimize(child, Inner{{}, false}, window_cost(child), rand);
	operations(parent).restore(child, saved);
	require(f.root->val.leaf_num == 3 && f.right->val.leaf_num == 2,
	        "restore also maintains caller counts without a candidate table");
	check_available_nodes(parent, 2);
	f.tree.validate();
}

void test_frontier_membership() {
	Fixture f;
	{
		auto fine = f.tree.global_window();
		initialize_counts(fine);
		operations(fine).available_nodes(3);
		require(fine.is_leaf(f.a) && !fine.is_leaf(f.left), "fine frontier membership");
		ct::TreeWindow coarse(f.tree, f.root, {f.left, f.c, f.d});
		require(f.left->val.leaf_num == 2 && coarse.is_leaf(f.left) && !coarse.is_leaf(f.a),
		        "frontier membership is independent of parent-relative counts");
		initialize_counts(coarse);
		operations(coarse).available_nodes(3);
		require(f.left->val.leaf_num == 1 && fine.is_leaf(f.a) && !fine.is_leaf(f.left),
		        "another view's counts do not change membership");
		{
			auto copied = coarse;
			auto moved = std::move(copied);
			operations(moved).set_leaves({f.a, f.b, f.right});
			require(moved.is_leaf(f.right) && !moved.is_leaf(f.left), "moved view can change frontier");
			require(coarse.is_leaf(f.left) && !coarse.is_leaf(f.right), "changing copy preserves original frontier");
			operations(moved).clear_available_nodes();
			require(moved.is_leaf(f.right), "clearing candidates does not change the frontier");
			initialize_counts(coarse);
		}
		require(f.left->val.leaf_num == 1 && coarse.is_leaf(f.left),
		        "destroying a view leaves counts and other frontiers untouched");
		// Re-entering the fine layer must not mistake an old coarse leaf for a boundary.
		initialize_counts(fine);
		operations(fine).clear_available_nodes();
		operations(fine).available_nodes(3);
		require(f.left->val.leaf_num == 2 && f.root->val.leaf_num == 4,
		        "rebuild resets stale counts even when internal nodes previously had count one");
	}

	auto fine = f.tree.global_window();
	initialize_counts(fine);
	const auto saved = agent_of(fine).back_up(fine);
	ct::TreeWindow replacement(f.tree, f.root, {f.a, f.b, f.right});
	operations(fine).restore(saved);
	require(!replacement.is_leaf(f.left) && replacement.is_leaf(f.right),
	        "restore does not change another view's frontier");
	ct::TreeWindow opaque(f.tree, f.root, {f.root});
	std::default_random_engine rand(381);
	operations(fine).rebuild_window(nestopt::PathBuilder<int>({0, 1, 2, 3}), rand);
	require(opaque.is_leaf(f.root), "reusing a node in build preserves another view's frontier");

	// Views no longer consume a limited pool of node marker bits.
	Fixture many;
	std::vector<std::unique_ptr<ct::TreeWindow<net::Network<double, double>>>> windows;
	for (int i = 0; i < 80; ++i) {
		windows.push_back(std::make_unique<ct::TreeWindow<net::Network<double, double>>>(many.tree));
		require(windows.back()->is_leaf(many.a), "independent frontiers without marker allocation");
	}
}

void test_window_size_range() {
	std::default_random_engine rand(43);
	TestTree tree(make_isolated_lat(100));
	tree.agent.set_require_connected_output(false);
	std::vector<std::string> order;
	for (const auto& [key, node] : tree.working_lat)
		order.push_back(key);
	tree.agent.build_tree(ct::NonPreprocess{}, nestopt::PathBuilder<std::string>(order), rand);
	auto window = tree.global_window();
	initialize_counts(window);
	ct::RandomExpander expander;
	for (const auto [target, minimum] : std::vector<std::pair<std::size_t, std::size_t>>{
	         {2, 2}, {3, 3}, {4, 3}, {5, 4}, {6, 4}, {7, 5}, {8, 6}, {100, 80}}) {
		check_available_nodes(window, target);
		const auto nodes = operations(window).available_nodes(target);
		require(nodes.size() == 101 - minimum, "candidate count uses the rounded 80-percent threshold");
		std::unordered_set<std::size_t> sizes;
		for (auto* node : nodes) {
			auto [sub, sub_cost] = operations(window).choose_sub_window(FixedRootChooser{node}, expander, target, rand);
			require(sub.leaves->size() == std::min(target, static_cast<std::size_t>(node->val.children_num)),
			        "expansion reaches the target or the whole subtree frontier");
			sizes.insert(sub.leaves->size());
		}
		for (auto size = minimum; size <= target; ++size)
			require(sizes.contains(size), "all permitted window sizes must remain reachable");
	}
}

struct FixedExpander {
	std::vector<ct::TreeNode*> frontier;
	std::vector<ct::TreeNode*> internal_nodes;
	double contraction_cost = ct::cost_domain::additive_zero();
	int calls = 0;
	ct::TreeNode* seen_root = nullptr;
	std::size_t seen_size = 0;

	template <typename Window, typename RandomEngine>
	ct::WindowExpansion run(const Window&, ct::TreeNode* root, std::size_t size, RandomEngine&) {
		++calls;
		seen_root = root;
		seen_size = size;
		return {std::make_shared<std::vector<ct::TreeNode*>>(frontier),
		        std::make_shared<std::vector<ct::TreeNode*>>(internal_nodes), contraction_cost};
	}
};

void test_expander_buffer_reuse() {
	Fixture f;
	std::default_random_engine rand(59);
	auto window = f.tree.global_window();
	initialize_counts(window);
	ct::RandomExpander expander;
	ct::TreeNode** leaves_data;
	ct::TreeNode** internal_data;
	ct::TreeNode** expandable_data;
	{
		auto [sub, sub_cost] = operations(window).choose_sub_window(FixedRootChooser{f.root}, expander, 4, rand);
		leaves_data = sub.leaves->data();
		internal_data = sub.internal_nodes->data();
		expandable_data = expander.expandable.data();
		require(sub.leaves == expander.leaves && sub.internal_nodes == expander.internal_nodes,
		        "window and expander directly share the node lists");
		require(sub.is_leaf(f.a), "query frontier before releasing shared lists");
	}
	for (int repeat = 0; repeat < 20; ++repeat) {
		auto [sub, sub_cost] = operations(window).choose_sub_window(FixedRootChooser{f.root}, expander, 4, rand);
		require(sub.leaves->data() == leaves_data && sub.internal_nodes->data() == internal_data &&
		            expander.expandable.data() == expandable_data,
		        "all three expansion buffers are reused without reallocating");
		agent_of(sub).validate(sub);
		require(sub.is_leaf(f.a), "reused buffers preserve frontier membership");
	}
	{
		auto [first, first_cost] = operations(window).choose_sub_window(FixedRootChooser{f.root}, expander, 4, rand);
		auto copy = first;
		auto moved = std::move(first);
		require(moved.is_leaf(f.a) && copy.is_leaf(f.a), "copied and moved windows retain their leaves");
		const auto leaves = *moved.leaves;
		const auto nodes = *moved.internal_nodes;
		auto [second, second_cost] = operations(window).choose_sub_window(FixedRootChooser{f.root}, expander, 3, rand);
		require(second.leaves->data() != moved.leaves->data() &&
		            second.internal_nodes->data() != moved.internal_nodes->data(),
		        "live windows must not share writable expansion buffers");
		require(*moved.leaves == leaves && *copy.leaves == leaves &&
		            *moved.internal_nodes == nodes && *copy.internal_nodes == nodes,
		        "another expansion must not overwrite earlier windows");
		agent_of(moved).validate(moved);
		agent_of(copy).validate(copy);
		agent_of(second).validate(second);
		leaves_data = second.leaves->data();
		internal_data = second.internal_nodes->data();
	}
	{
		auto [sub, sub_cost] = operations(window).choose_sub_window(FixedRootChooser{f.root}, expander, 3, rand);
		require(sub.leaves->data() == leaves_data && sub.internal_nodes->data() == internal_data,
		        "reuse the latest lists once their window is gone");
	}
	auto [survivor, survivor_cost] = [&] {
		ct::RandomExpander temporary;
		return operations(window).choose_sub_window(FixedRootChooser{f.root}, temporary, 4, rand);
	}();
	agent_of(survivor).validate(survivor);
	require(survivor.is_leaf(f.a), "a window may outlive its expander");
}

void test_choose_sub_window() {
	Fixture f;
	std::default_random_engine rand(53);
	ct::RandomExpander expander;
	LastRootChooser chooser;
	auto window = f.tree.global_window();
	initialize_counts(window);
	const auto original_leaves = *window.leaves;
	const auto original_nodes = *window.internal_nodes;
	std::vector<ct::TreeNode*> nodes = original_leaves;
	nodes.insert(nodes.end(), original_nodes.begin(), original_nodes.end());
	std::vector<ct::TreeNode> copies;
	for (auto* node : nodes)
		copies.push_back(*node);
	const auto weights = f.tree.flat_edges.edge_weight;
	const auto tags = f.tree.flat_edges.edge_tag;

	// The combined entry point must preserve the chooser/expander sequence.
	auto reference_rand = rand;
	for (const std::size_t size : {2, 4, 3, 6, 2}) {
		operations(window).available_nodes(size);
		ct::RandomRootChooser random_chooser;
		auto* expected_root = random_chooser.run(std::as_const(window), reference_rand);
		ct::RandomExpander reference_expander;
		const auto expected = reference_expander.run(std::as_const(window), expected_root, size, reference_rand);
		auto [sub, sub_cost] = operations(window).choose_sub_window(random_chooser, expander, size, rand);
		require(sub.root == expected_root && *sub.leaves == *expected.leaves &&
		            *sub.internal_nodes == *expected.internal_nodes &&
		            sub_cost == expected.contraction_cost && rand == reference_rand,
		        "combined selection preserves the chosen root, expansion, cost and random draws");
		agent_of(sub).validate(sub);
	}

	for (std::size_t size = 2; size <= 4; ++size) {
		for (int repeat = 0; repeat < 20; ++repeat) {
			auto [sub, sub_cost] = operations(window).choose_sub_window(chooser, expander, size, rand);
			require(sub.root == window.available_nodes().back() && sub.leaves->size() == size &&
			            sub.internal_nodes->size() == size - 1, "complete expanded window");
			require(&sub.owner() == &window.owner() && &sub.flat_edges == &window.flat_edges,
			        "expanded window shares tree and edge table");
			agent_of(sub).validate(sub);
			if (size == 4)
				require(std::unordered_set<ct::TreeNode*>(sub.leaves->begin(), sub.leaves->end()) ==
				            std::unordered_set<ct::TreeNode*>(original_leaves.begin(), original_leaves.end()),
				        "full expansion reaches exactly the parent's frontier");
		}
	}
	for (std::size_t size : {5, 6}) {
		auto [sub, sub_cost] = operations(window).choose_sub_window(chooser, expander, size, rand);
		require(sub.leaves->size() == 4 && sub.internal_nodes->size() == 3,
		        "selection uses all available leaves when the target exceeds the root's size");
		agent_of(sub).validate(sub);
	}
	operations(window).available_nodes(2);
	auto [three, three_cost] = operations(window).choose_sub_window(chooser, ct::RandomExpander{}, 3, rand);
	require(three.leaves->size() == 3, "selection rebuilds candidates when the target size changes");
	FixedExpander fixed{{f.left, f.right}, {f.root}, ct::cost_domain::cost_from_log(2.)};
	auto [two, two_cost] = operations(window).choose_sub_window(chooser, fixed, 2, rand);
	require(fixed.calls == 1 && fixed.seen_root == f.root && fixed.seen_size == 2 &&
	            *two.leaves == fixed.frontier, "custom stateful expander receives selected root and size");
	require(*two.internal_nodes == fixed.internal_nodes && two_cost == fixed.contraction_cost,
	        "window uses the expander's node list and cost without recomputing them");
	FixedExpander unordered{{f.a, f.b, f.c, f.d}, {f.root, f.right, f.left}};
	auto [full, full_cost] = operations(window).choose_sub_window(FixedRootChooser{f.root}, unordered, 4, rand);
	agent_of(full).validate(full);
	require(*full.internal_nodes == unordered.internal_nodes,
	        "expansion accepts the root anywhere without reordering the node pool");

	ct::TreeWindow coarse(f.tree, f.root, {f.left, f.c, f.d});
	require(coarse.is_leaf(f.left) && !coarse.is_leaf(f.a), "frontier query before root cache exists");
	initialize_counts(coarse);
	auto [coarse_sub, coarse_sub_cost] = operations(coarse).choose_sub_window(chooser, expander, 4, rand);
	require(coarse.is_leaf(f.left) && !coarse.is_leaf(f.a), "cached frontier query");
	require(std::unordered_set<ct::TreeNode*>(coarse_sub.leaves->begin(), coarse_sub.leaves->end()) ==
	            std::unordered_set<ct::TreeNode*>{f.left, f.c, f.d}, "expansion stops at coarse leaves");
	require(std::unordered_set<ct::TreeNode*>(coarse_sub.internal_nodes->begin(), coarse_sub.internal_nodes->end()) ==
	            std::unordered_set<ct::TreeNode*>{f.right, f.root}, "opaque leaf internals stay outside node pool");

	initialize_counts(window);
	for (auto frontier : std::vector<std::vector<ct::TreeNode*>>{
	         {f.root}, {f.left, f.left}, {f.a, f.b}, {f.root, f.right}, {nullptr, f.right}}) {
		FixedExpander bad{frontier, {f.root}};
		expect_invalid([&] {
			auto [invalid, invalid_cost] = operations(window).choose_sub_window(FixedRootChooser{f.root}, bad, 2, rand);
			agent_of(invalid).validate(invalid);
		});
	}
#ifndef NDEBUG
	initialize_counts(coarse);
	FixedExpander hidden{{f.a, f.b, f.right}, {f.left, f.root}};
	expect_invalid([&] { operations(coarse).choose_sub_window(FixedRootChooser{f.root}, hidden, 4, rand); });
	initialize_counts(window);
	FixedExpander short_frontier{{f.left, f.c, f.d}, {f.right, f.root}};
	expect_invalid([&] { operations(window).choose_sub_window(FixedRootChooser{f.root}, short_frontier, 4, rand); });
	FixedExpander missing_internal{{f.left, f.right}, {}};
	expect_invalid([&] { operations(window).choose_sub_window(FixedRootChooser{f.root}, missing_internal, 2, rand); });
	FixedExpander wrong_root{{f.left, f.right}, {f.left}};
	expect_invalid([&] { operations(window).choose_sub_window(FixedRootChooser{f.root}, wrong_root, 2, rand); });
	FixedExpander hidden_internal{{f.left, f.c, f.d}, {f.left, f.root}};
	initialize_counts(coarse);
	expect_invalid([&] { operations(coarse).choose_sub_window(FixedRootChooser{f.root}, hidden_internal, 4, rand); });
#else
	// Release trusts the expander's lists; explicit validation remains available.
	FixedExpander short_frontier{{f.left, f.c, f.d}, {f.right, f.root}};
	auto [short_window, short_window_cost] = operations(window).choose_sub_window(FixedRootChooser{f.root}, short_frontier, 4, rand);
	require(*short_window.leaves == short_frontier.frontier,
	        "release expansion must not recheck the requested frontier size");
	FixedExpander missing_internal{{f.left, f.right}, {}};
	auto [unchecked, unchecked_cost] = operations(window).choose_sub_window(FixedRootChooser{f.root}, missing_internal, 2, rand);
	require(unchecked.internal_nodes->empty(), "release expansion must not recheck the node pool");
	expect_invalid([&] { agent_of(unchecked).validate(unchecked); });
#endif
	initialize_counts(window);
	expect_invalid([&] { operations(window).choose_sub_window(chooser, expander, 1, rand); });
#ifndef NDEBUG
	Fixture foreign;
	expect_invalid([&] { operations(window).choose_sub_window(FixedRootChooser{foreign.root}, expander, 2, rand); });
	expect_invalid([&] { operations(window).choose_sub_window(FixedRootChooser{nullptr}, expander, 2, rand); });
	operations(window).set_leaves({f.left, f.right});
	initialize_counts(window);
	expect_invalid([&] { operations(window).choose_sub_window(FixedRootChooser{f.left}, expander, 2, rand); });
	operations(window).set_leaves(original_leaves);
	initialize_counts(window);
#endif

	require(*window.leaves == original_leaves && *window.internal_nodes == original_nodes,
	        "expansion preserves the parent window's frontier and node list");
	for (std::size_t i = 0; i < nodes.size(); ++i)
		require(nodes[i]->parent == copies[i].parent && nodes[i]->left_child == copies[i].left_child &&
		            nodes[i]->right_child == copies[i].right_child && same_value(nodes[i]->val, copies[i].val),
		        "expansion must not mutate any live node");
	require(f.tree.flat_edges.edge_weight == weights && f.tree.flat_edges.edge_tag == tags,
	        "expansion must not mutate edge data");
	f.tree.validate();
}

struct TestWindowOptimizer : ct::CountedOptimizer {
	std::vector<int> path;
	bool restore = false;
	bool fail = false;
	int calls = 0;
	double last_cost = 0.;
	explicit TestWindowOptimizer(std::vector<int> path, bool restore = false, bool fail = false)
	    : path(std::move(path)), restore(restore), fail(fail) {}

	template <typename Agent>
	bool run(Agent& agent, double cost, std::default_random_engine& rand) {
		auto& window = *agent.view();
		last_cost = cost;
		++calls;
		require(window.root->val.leaf_num == window.leaves->size(),
		        "optimizer enters with its own leaf counts already prepared");
		for (auto* leaf : *window.leaves)
			require(leaf->val.leaf_num == 1, "optimizer frontier counts are one on entry");
		const auto saved = agent.back_up(window);
		agent.rebuild_window(nestopt::PathBuilder<int>(path), rand);
		if (restore)
			agent.restore(saved);
		if (fail)
			throw std::runtime_error("test optimizer failure");
		return !restore;
	}
};

struct TestDeferredCostOptimizer : ct::CountedOptimizer {
	bool success = true;

	template <typename Agent>
	bool run(Agent& agent, double, std::default_random_engine&) {
		auto& window = *agent.view();
		for (auto* node : *window.internal_nodes) {
			node->val.this_cost = ct::cost_domain::cost_from_log(4.);
			node->val.this_weight = ct::cost_domain::weight_from_log(5.);
			node->val.contraction_cost = ct::cost_domain::additive_zero();
			node->val.hist_max_weight = ct::cost_domain::weight_identity();
		}
		return success;
	}
};

void test_window_optimize() {
	Fixture f;
	std::default_random_engine rand(92);
	auto window = f.tree.global_window();
	initialize_counts(window);
	auto sub = f.tree.global_window();
	initialize_counts(sub);
	const auto* storage = operations(window).available_nodes(3).data();
	TestWindowOptimizer optimizer{{2, 3, 0, 1}};
	const double input_cost = ct::cost_domain::cost_from_log(7.);
	require(operations(window).optimize(sub, optimizer, input_cost, rand), "optimize forwards true from the optimizer");
	require(optimizer.last_cost == input_cost, "optimizer receives the supplied cost rather than reading node caches");
	require(optimizer.calls == 1, "optimize delegates once to the supplied optimizer");
	check_available_nodes(window, 3);
	require(operations(window).available_nodes(3).size() == 2 && operations(window).available_nodes(3).data() == storage,
	        "optimize updates the parent cache incrementally without an explicit caller update");
	const auto candidates = operations(window).available_nodes(3);
	TestWindowOptimizer rejected{{1, 0, 3, 2}, true};
	require(!operations(window).optimize(sub, rejected, window_cost(sub), rand), "optimize forwards false from the optimizer");
	check_available_nodes(window, 3);
	require(operations(window).available_nodes(3) == candidates, "optimizer's own restore is respected");
	operations(window).optimize(sub, TestWindowOptimizer{{0, 1, 2, 3}}, window_cost(sub), rand);
	check_available_nodes(window, 3);

#ifndef NDEBUG
	Fixture foreign;
	auto foreign_sub = foreign.tree.global_window();
	initialize_counts(foreign_sub);
	expect_invalid([&] { operations(window).optimize(foreign_sub, optimizer, window_cost(foreign_sub), rand); });
	require(optimizer.calls == 1, "foreign tree must be rejected before running optimizer");
#endif

	auto no_cache = f.tree.global_window();
	initialize_counts(no_cache);
	operations(no_cache).optimize(sub, optimizer, window_cost(sub), rand);
	require(no_cache.root->val.leaf_num == no_cache.leaves->size() && no_cache.available_nodes().empty(),
	        "optimize maintains counts even when the parent has never built candidates");
	check_available_nodes(no_cache, 3);

	Fixture failure;
	auto parent = failure.tree.global_window();
	initialize_counts(parent);
	auto edited = failure.tree.global_window();
	initialize_counts(edited);
	operations(parent).available_nodes(3);
	TestWindowOptimizer throwing{{2, 3, 0, 1}, false, true};
	bool threw = false;
	try {
		operations(parent).optimize(edited, throwing, window_cost(edited), rand);
	} catch (const std::runtime_error& error) {
		threw = std::string(error.what()) == "test optimizer failure";
	}
	require(threw && throwing.calls == 1, "optimizer exception propagates to the caller");
	check_available_nodes(parent, 3);
	require(operations(parent).available_nodes(3).size() == 2, "failure invalidates cache without silently undoing edits");
	failure.tree.validate();

	TestTree chain(make_input_network());
	chain.agent.set_require_connected_output(false);
	chain.agent.build_tree(ct::NonPreprocess{}, nestopt::PathBuilder<std::string>({"a", "b", "c", "isolated"}), rand);
	auto outer = chain.global_window();
	initialize_counts(outer);
	auto* abc = chain.tree->left_child;
	auto* ab = abc->left_child;
	ct::TreeWindow inner(chain, abc, {ab->left_child, ab->right_child, abc->right_child});
	std::reverse(inner.internal_nodes->begin(), inner.internal_nodes->end());
	const auto ancestor = chain.tree->val;
	std::vector<ct::NodeValue> leaf_values;
	for (auto* leaf : chain.leaves)
		leaf_values.push_back(leaf->val);
	operations(outer).available_nodes(2);
	require(operations(outer).optimize(inner, TestDeferredCostOptimizer{}, window_cost(inner), rand), "deferred cost optimizer succeeds");
	require(ab->val.contraction_cost == ct::cost_domain::additive_zero() &&
	            abc->val.contraction_cost == ct::cost_domain::additive_zero() &&
	            ab->val.hist_max_weight == ct::cost_domain::weight_identity() &&
	            abc->val.hist_max_weight == ct::cost_domain::weight_identity(),
	        "optimize leaves numerical caches as the optimizer left them");
	check_available_nodes(outer, 2);
	operations(inner).fix_cost();
	const auto ab_cost = ct::cost_domain::combine_cost(
	    ab->left_child->val.contraction_cost, ab->right_child->val.contraction_cost, ab->val.this_cost);
	const auto abc_cost = ct::cost_domain::combine_cost(
	    ab_cost, abc->right_child->val.contraction_cost, abc->val.this_cost);
	require(ab->val.contraction_cost == ab_cost && abc->val.contraction_cost == abc_cost,
	        "explicit repair fixes sub-window costs in dependency order");
	require(ab->val.hist_max_weight == ab->val.this_weight &&
	            abc->val.hist_max_weight == ab->val.this_weight,
	        "explicit repair fixes sub-window maximum weights");
	require(same_value(chain.tree->val, ancestor), "optimize does not repair ancestors outside its sub-window");
	for (std::size_t i = 0; i < chain.leaves.size(); ++i)
		require(same_value(chain.leaves[i]->val, leaf_values[i]),
		        "explicit cost repair preserves frontier leaves and outside siblings");
	check_available_nodes(outer, 2);
	require(!operations(outer).optimize(inner, TestDeferredCostOptimizer{{}, false}, window_cost(inner), rand),
	        "false is forwarded without automatically restoring the window");
	require(ab->val.contraction_cost == ct::cost_domain::additive_zero() &&
	            abc->val.contraction_cost == ct::cost_domain::additive_zero() &&
	            ab->val.hist_max_weight == ct::cost_domain::weight_identity() &&
	            abc->val.hist_max_weight == ct::cost_domain::weight_identity(),
	        "false result does not trigger numerical cache repair");
	operations(inner).fix_cost();
	require(ab->val.contraction_cost == ab_cost && abc->val.contraction_cost == abc_cost &&
	            abc->val.hist_max_weight == ab->val.this_weight,
	        "caller can explicitly repair after a false result");
	require(same_value(chain.tree->val, ancestor), "false result does not repair outside ancestors");
	check_available_nodes(outer, 2);
}

void test_fix_cost() {
	Fixture f;
	recontract(f.left, f.a, f.b, f.tree.flat_edges);
	recontract(f.right, f.c, f.d, f.tree.flat_edges);
	recontract(f.root, f.left, f.right, f.tree.flat_edges);
	auto window = f.tree.global_window();
	initialize_counts(window);
	const auto expected_left = f.left->val;
	const auto expected_right = f.right->val;
	const auto expected_root = f.root->val;
	const auto* candidates = operations(window).available_nodes(3).data();
	const auto weights = f.tree.flat_edges.edge_weight;
	const auto tags = f.tree.flat_edges.edge_tag;
	// A node pool may no longer be in traversal order after nested updates.
	std::reverse(window.internal_nodes->begin(), window.internal_nodes->end());
	const auto node_order = *window.internal_nodes;
	for (auto* node : *window.internal_nodes) {
		node->val.contraction_cost = ct::cost_domain::cost_from_log(8.);
		node->val.hist_max_weight = ct::cost_domain::weight_from_log(9.);
		node->val.leaf_num = 999;
	}
	operations(window).fix_cost();
	require(same_value(f.left->val, expected_left) && same_value(f.right->val, expected_right) &&
	            same_value(f.root->val, expected_root), "repair every internal aggregate in dependency order");
	require(f.left->val.leaf_num == 2 && f.right->val.leaf_num == 2 && f.root->val.leaf_num == 4,
	        "cost repair also rebuilds internal counts from the current leaf boundary");
	require(*window.internal_nodes == node_order && operations(window).available_nodes(3).data() == candidates,
	        "cost-only repair preserves node pool order and root cache");
	require(f.root->left_child == f.left && f.root->right_child == f.right &&
	            f.left->parent == f.root && f.right->parent == f.root,
	        "cost repair does not change topology");

	// New per-contraction values must propagate, including a new maximum weight.
	f.left->val.this_cost = ct::cost_domain::cost_from_log(4.);
	f.left->val.this_weight = ct::cost_domain::weight_from_log(5.);
	operations(window).fix_cost();
	const auto left_cost = ct::cost_domain::combine_cost(
	    f.a->val.contraction_cost, f.b->val.contraction_cost, f.left->val.this_cost);
	require(f.left->val.contraction_cost == left_cost &&
	            f.root->val.contraction_cost == ct::cost_domain::combine_cost(
	                left_cost, f.right->val.contraction_cost, f.root->val.this_cost),
	        "repair uses current this_cost values");
	require(f.root->val.hist_max_weight == f.left->val.this_weight,
	        "repair propagates current this_weight");

	// A frozen leaf's cached cost/maximum is authoritative; do not descend into it.
	ct::TreeWindow coarse(f.tree, f.root, {f.left, f.c, f.d});
	initialize_counts(coarse);
	const auto frozen_value = f.left->val;
	const auto coarse_root_value = f.root->val;
	f.a->val.contraction_cost = ct::cost_domain::cost_from_log(6.);
	f.a->val.hist_max_weight = ct::cost_domain::weight_from_log(7.);
	const auto hidden_value = f.a->val;
	f.right->val.contraction_cost = ct::cost_domain::additive_zero();
	f.right->val.hist_max_weight = ct::cost_domain::weight_identity();
	f.root->val.contraction_cost = ct::cost_domain::additive_zero();
	f.root->val.hist_max_weight = ct::cost_domain::weight_identity();
	const double coarse_cost = operations(coarse).fix_cost();
	require(coarse_cost == ct::cost_domain::combine_cost(f.right->val.this_cost, f.root->val.this_cost),
	        "repair returns window-only cost, excluding opaque leaf subtrees");
	require(f.left->val.leaf_num == 1 && f.root->val.leaf_num == 3,
	        "repair uses the existing count layer without a root-selection cache");
	require(same_value(f.left->val, frozen_value) && same_value(f.a->val, hidden_value),
	        "repair preserves frontier subtrees and their summaries");
	require(same_value(f.root->val, coarse_root_value) && same_value(f.right->val, expected_right),
	        "coarse repair uses frozen leaf summaries");

	ct::TreeWindow local(f.tree, f.left, {f.a, f.b});
	initialize_counts(local);
	const auto ancestor_value = f.root->val;
	f.left->val.contraction_cost = ct::cost_domain::additive_zero();
	f.left->val.hist_max_weight = ct::cost_domain::weight_identity();
	operations(local).fix_cost();
	require(f.left->val.contraction_cost == ct::cost_domain::combine_cost(
	            f.a->val.contraction_cost, f.b->val.contraction_cost, f.left->val.this_cost) &&
	            f.left->val.hist_max_weight == f.a->val.hist_max_weight,
	        "local repair includes its own root");
	require(same_value(f.root->val, ancestor_value) && same_value(f.right->val, expected_right),
	        "local repair leaves ancestors and siblings unchanged");
	const auto local_value = f.left->val;
	const double local_cost = window_cost(local);
	const auto* local_candidates = operations(local).available_nodes(2).data();
	agent_of(local).fix_ancestors(local);
	require(same_value(f.left->val, local_value) && window_cost(local) == local_cost &&
	            operations(local).available_nodes(2).data() == local_candidates,
	        "ancestor-only repair preserves the window root, its cost, and its root cache");
	const auto repaired_root = ct::cost_domain::combine_cost(
	    f.left->val.contraction_cost, f.right->val.contraction_cost, f.root->val.this_cost);
	require(f.root->val.contraction_cost == repaired_root &&
	            f.root->val.hist_max_weight == f.left->val.hist_max_weight &&
	            same_value(f.right->val, expected_right), "optional repair propagates to ancestors, not siblings");
	ct::TreeWindow singleton(f.tree, f.left, {f.left});
	initialize_counts(singleton);
	const auto singleton_value = f.left->val;
	require(operations(singleton).fix_cost() == ct::cost_domain::additive_zero(),
	        "singleton repair returns additive zero regardless of its subtree cost");
	require(same_value(f.left->val, singleton_value), "singleton cost repair is a no-op");
	f.root->val.contraction_cost = ct::cost_domain::additive_zero();
	f.root->val.hist_max_weight = ct::cost_domain::weight_identity();
	agent_of(singleton).fix_ancestors(singleton);
	require(same_value(f.left->val, singleton_value) && f.root->val.contraction_cost == repaired_root &&
	            f.root->val.hist_max_weight == f.left->val.hist_max_weight,
	        "singleton can repair ancestors without changing its opaque root");
	require(f.tree.flat_edges.edge_weight == weights && f.tree.flat_edges.edge_tag == tags,
	        "cost repair leaves edge weights and tags unchanged");
	f.tree.validate();

	// Visit every ancestor, not just the immediate parent of the window root.
	TestTree chain(make_input_network());
	chain.agent.set_require_connected_output(false);
	std::default_random_engine rand(17);
	chain.agent.build_tree(ct::NonPreprocess{}, nestopt::PathBuilder<std::string>({"a", "b", "c", "isolated"}), rand);
	auto* ab = chain.tree->left_child->left_child;
	auto* abc = ab->parent;
	ct::TreeWindow bottom(chain, ab, {ab->left_child, ab->right_child});
	initialize_counts(bottom);
	ab->val.this_cost = ct::cost_domain::cost_from_log(5.);
	ab->val.this_weight = ct::cost_domain::weight_from_log(6.);
	abc->val.contraction_cost = ct::cost_domain::additive_zero();
	abc->val.hist_max_weight = ct::cost_domain::weight_identity();
	chain.tree->val.contraction_cost = ct::cost_domain::additive_zero();
	chain.tree->val.hist_max_weight = ct::cost_domain::weight_identity();
	operations(bottom).fix_cost();
	agent_of(bottom).fix_ancestors(bottom);
	require(abc->val.contraction_cost == ct::cost_domain::combine_cost(
	            ab->val.contraction_cost, abc->right_child->val.contraction_cost, abc->val.this_cost) &&
	            chain.tree->val.contraction_cost == ct::cost_domain::combine_cost(
	                abc->val.contraction_cost, chain.tree->right_child->val.contraction_cost, chain.tree->val.this_cost),
	        "repair reaches the global root along a multi-level ancestor path");
	require(abc->val.hist_max_weight == ab->val.this_weight &&
	            chain.tree->val.hist_max_weight == ab->val.this_weight,
	        "maximum weight propagates through every ancestor");
	auto global = chain.global_window();
	initialize_counts(global);
	const auto global_value = chain.tree->val;
	agent_of(global).fix_ancestors(global);
	require(same_value(chain.tree->val, global_value), "global window has no ancestors to repair");
}

void test_incremental_roots() {
	std::default_random_engine rand(81);
	ct::RandomRootChooser chooser;
	ct::RandomExpander expander;
	TestTree tree(make_isolated_lat(32));
	tree.agent.set_require_connected_output(false);
	std::vector<std::string> order;
	for (const auto& [key, node] : tree.working_lat)
		order.push_back(key);
	tree.agent.build_tree(ct::NonPreprocess{}, nestopt::PathBuilder<std::string>(order), rand);
	auto parent = tree.global_window();
	initialize_counts(parent);
	// Freeze one physical pair to exercise mixed-scale frontier counts throughout.
	auto* frozen = tree.leaves[0]->parent;
	auto frontier = *parent.leaves;
	std::erase(frontier, frozen->left_child);
	std::erase(frontier, frozen->right_child);
	frontier.push_back(frozen);
	operations(parent).set_leaves(frontier);
	initialize_counts(parent);
	for (int iteration = 0; iteration < 200; ++iteration) {
		const std::size_t size = 2 + (iteration / 7) % 7;
		check_available_nodes(parent, size);
		auto [sub, sub_cost] = operations(parent).choose_sub_window(chooser, expander, size, rand);
		const std::size_t min_size = size == 2 ? 2 : std::max(size * 4 / 5, std::size_t{3});
		require(sub.leaves->size() >= min_size && sub.leaves->size() <= size &&
		            sub.internal_nodes->size() + 1 == sub.leaves->size(),
		        "expansion respects the size range and provides the complete reusable node pool");
		const auto saved = agent_of(sub).back_up(sub);
		std::vector<int> path;
		for (std::size_t i = 0; i < sub.leaves->size(); ++i)
			path.push_back(static_cast<int>(i));
		std::shuffle(path.begin(), path.end(), rand);
		TestWindowOptimizer optimizer{path};
		operations(parent).optimize(sub, optimizer, window_cost(sub), rand);
		check_available_nodes(parent, size);
		if (iteration % 3 == 0) {
			operations(parent).restore(sub, saved);
			check_available_nodes(parent, size);
		}
		agent_of(parent).validate(parent);
	}
	tree.validate();
}

void test_window_backup() {
	Fixture f;
	recontract(f.left, f.a, f.b, f.tree.flat_edges);
	recontract(f.right, f.c, f.d, f.tree.flat_edges);
	recontract(f.root, f.left, f.right, f.tree.flat_edges);
	auto window = f.tree.global_window();
	initialize_counts(window);
	auto outer = f.tree.global_window();
	initialize_counts(outer);
	const auto outer_nodes = *outer.internal_nodes;
	const auto left_value = f.left->val;
	const auto right_value = f.right->val;
	const auto root_value = f.root->val;
	const auto leaf_value = f.a->val;
	const auto saved = agent_of(window).back_up(window);
	auto saved_copy = saved;
	const auto weights = f.tree.flat_edges.edge_weight;
	std::fill(f.tree.flat_edges.edge_tag.begin(), f.tree.flat_edges.edge_tag.end(), 37);
	for (int repeat = 0; repeat < 3; ++repeat) {
		recontract(f.right, f.a, f.c, f.tree.flat_edges);
		recontract(f.left, f.right, f.b, f.tree.flat_edges);
		recontract(f.root, f.left, f.d, f.tree.flat_edges);
		agent_of(outer).validate(outer); // An accepted update must not invalidate other window lists.
		require(*outer.internal_nodes == outer_nodes, "outer node pool survives in-place update");
		std::reverse(window.leaves->begin(), window.leaves->end());
		std::reverse(window.internal_nodes->begin(), window.internal_nodes->end());
		const auto leaves = *window.leaves;
		const auto nodes = *window.internal_nodes;
		operations(window).restore(saved_copy);
		require(window.root == f.root && f.tree.tree == f.root && !f.root->parent, "restore preserves root address");
		require(f.root->left_child == f.left && f.root->right_child == f.right,
		        "restore writes each copy back to its original node address");
		require(f.root->left_child->left_child == f.a && f.root->left_child->right_child == f.b &&
		            f.root->right_child->left_child == f.c && f.root->right_child->right_child == f.d,
		        "restore topology after internal node reuse");
		require(same_value(f.root->left_child->val, left_value) &&
		            same_value(f.root->right_child->val, right_value) && same_value(f.root->val, root_value),
		        "restore all internal payload fields");
		require(same_value(f.a->val, leaf_value) && *window.leaves == leaves && *window.internal_nodes == nodes,
		        "restore preserves leaves and leaves both window lists untouched");
		agent_of(window).validate(window);
		agent_of(outer).validate(outer);
		require(*outer.internal_nodes == outer_nodes, "outer node pool survives restore");
		f.tree.validate();
	}
	require(f.tree.flat_edges.edge_weight == weights && f.tree.flat_edges.edge_tag == std::vector<int>(3, 37),
	        "backup must not restore edge scratch or copy edge weights");
	const std::array pool{f.left, f.right, f.root};
	std::array order{0, 1, 2};
	do {
		*window.internal_nodes = {pool[order[0]], pool[order[1]], pool[order[2]]};
		const auto unordered_saved = agent_of(window).back_up(window);
		recontract(f.right, f.a, f.c, f.tree.flat_edges);
		recontract(f.left, f.right, f.b, f.tree.flat_edges);
		recontract(f.root, f.left, f.d, f.tree.flat_edges);
		f.root->val.exact_free = !root_value.exact_free;
		f.root->val.leaf_num = 99;
		std::reverse(window.internal_nodes->begin(), window.internal_nodes->end());
		const auto nodes = *window.internal_nodes;
		operations(window).restore(unordered_saved);
		require(same_value(f.root->val, root_value) && same_value(f.left->val, left_value) &&
		            same_value(f.right->val, right_value) && f.root->val.leaf_num == root_value.leaf_num &&
		            f.root->val.exact_free == root_value.exact_free && *window.internal_nodes == nodes,
		        "restore writes all saved values by address, independent of either node order");
		require(f.root->left_child == f.left && f.root->right_child == f.right &&
		            f.left->left_child == f.a && f.left->right_child == f.b &&
		            f.right->left_child == f.c && f.right->right_child == f.d,
		        "all backup permutations restore the original topology");
		agent_of(window).validate(window);
	} while (std::next_permutation(order.begin(), order.end()));

#ifndef NDEBUG
	// Debug rejects a replaced node pool without dereferencing deleted nodes.
	{
		Fixture replaced;
		auto view = replaced.tree.global_window();
		initialize_counts(view);
		const auto old = agent_of(view).back_up(view);
		std::unique_ptr<ct::TreeNode> left(ct::contract(replaced.a, replaced.d, replaced.tree.flat_edges));
		std::unique_ptr<ct::TreeNode> right(ct::contract(replaced.b, replaced.c, replaced.tree.flat_edges));
		recontract(replaced.root, left.get(), right.get(), replaced.tree.flat_edges);
		left.release();
		right.release();
		delete replaced.left;
		delete replaced.right;
		const auto changed = replaced.root->val;
		// Directly replacing nodes requires refreshing the view's node pool.
		expect_invalid([&] { agent_of(view).validate(view); });
		operations(view).refresh_nodes();
		expect_invalid([&] { operations(view).restore(old); });
		require(same_value(replaced.root->val, changed) && replaced.root->left_child->right_child == replaced.d,
		        "rejected restore does not mutate live nodes");
		agent_of(view).validate(view);
	}
#endif
	auto other_view = window;
	operations(other_view).restore(saved);
	agent_of(other_view).validate(other_view);

#ifndef NDEBUG
	Fixture other;
	auto foreign = other.tree.global_window();
	initialize_counts(foreign);
	expect_invalid([&] { operations(foreign).restore(saved); });
	ct::TreeWindow different_root(f.tree, f.a, {f.a});
	expect_invalid([&] { operations(different_root).restore(saved); });
	operations(window).set_leaves({f.root->left_child, f.root->right_child});
	expect_invalid([&] { operations(window).restore(saved); });
	agent_of(window).validate(window);
	operations(window).set_leaves(f.tree.leaves);
	operations(window).restore(saved);
#endif
	agent_of(window).validate(window);
}

void test_local_window_restore() {
	TestTree tree(make_input_network());
	tree.agent.set_require_connected_output(false);
	std::default_random_engine rand(7);
	tree.agent.build_tree(ct::NonPreprocess{}, nestopt::PathBuilder<std::string>({"a", "b", "c", "isolated"}), rand);
	auto* a = tree.working_lat.at("a").val;
	auto* b = tree.working_lat.at("b").val;
	auto* c = tree.working_lat.at("c").val;
	auto* outside = tree.working_lat.at("isolated").val;
	auto* local_root = tree.tree->left_child;
	auto* inner = local_root->left_child;
	auto outer = tree.global_window();
	initialize_counts(outer);
	const auto outer_nodes = *outer.internal_nodes;
	ct::TreeWindow local(tree, local_root, {a, b, c});
	const auto local_value = local_root->val;
	const auto ancestor_value = tree.tree->val;
	const auto saved = agent_of(local).back_up(local);
	{
		const auto discarded = agent_of(local).back_up(local);
		recontract(inner, b, c, tree.flat_edges);
		recontract(local_root, a, inner, tree.flat_edges);
		recontract(tree.tree, local_root, outside, tree.flat_edges);
	} // Accepting an update only discards copies, never live nodes.
	agent_of(outer).validate(outer);
	require(*outer.internal_nodes == outer_nodes, "outer window remains valid before local restore");
	require(tree.contraction_cost() < ancestor_value.contraction_cost, "local edit changes global cost");
	const auto edited_ancestor = tree.tree->val;
	operations(local).restore(saved);
	require(local.root == local_root && local_root->parent == tree.tree && tree.tree->left_child == local_root,
	        "restore local root keeps parent attachment");
	require(local_root->left_child->left_child == a && local_root->left_child->right_child == b &&
	            local_root->right_child == c && same_value(local_root->val, local_value), "local restore");
	require(same_value(tree.tree->val, edited_ancestor), "restore leaves ancestor caches unchanged");
	agent_of(local).fix_ancestors(local);
	require(same_value(tree.tree->val, ancestor_value), "explicit ancestor repair restores cost and max weight");
	agent_of(outer).validate(outer);
	require(*outer.internal_nodes == outer_nodes && local_root->left_child == inner,
	        "local restore preserves internal node identities and outer lists");

	// Explicit ancestor repair must include a sibling's later changes.
	outside->val.contraction_cost = ct::cost_domain::cost_from_log(std::log10(123.));
	outside->val.hist_max_weight = ct::cost_domain::weight_from_log(5.);
	operations(outer).restore(local, saved);
	require(same_value(tree.tree->val, ancestor_value), "parent-mediated restore leaves ancestor caches unchanged");
	agent_of(local).fix_ancestors(local);
	const double expected = ct::cost_domain::combine_cost(
	    local_value.contraction_cost, outside->val.contraction_cost, ancestor_value.this_cost);
	require(tree.contraction_cost() == expected &&
	            tree.tree->val.hist_max_weight == outside->val.hist_max_weight, "keep unrelated sibling changes");
	agent_of(local).validate(local);
	tree.validate();

	// A frontier leaf is opaque, even when it is itself a nontrivial subtree.
	ct::TreeWindow frozen(tree, tree.tree, {local_root, outside});
	const auto frozen_saved = agent_of(frozen).back_up(frozen);
	std::swap(tree.tree->left_child, tree.tree->right_child);
	operations(frozen).restore(frozen_saved);
	require(tree.tree->left_child == local_root && same_value(local_root->val, local_value), "opaque leaf preserved");
	require(local_root->left_child->left_child == a, "opaque leaf descendants preserved");
	ct::TreeWindow singleton(tree, local_root, {local_root});
	const auto singleton_saved = agent_of(singleton).back_up(singleton);
	operations(singleton).restore(singleton_saved);
	require(singleton.internal_nodes->empty() && same_value(local_root->val, local_value), "singleton restore");
	agent_of(singleton).validate(singleton);
}

struct ThrowingWindowBuilder {
	template <typename Net, typename Absorb, typename Contract>
	typename Net::NodeValType run(Net& lat, Absorb&& absorb, Contract&& contract,
	                              std::default_random_engine&) {
		lat.absorb(1, 2, absorb, contract);
		throw std::runtime_error("test window rebuild failure");
	}
};

void test_agent_exception_restore() {
	TestTree tree(make_input_network());
	tree.agent.set_require_connected_output(false);
	std::default_random_engine rand(907);
	tree.agent.build_tree(ct::NonPreprocess{}, nestopt::PathBuilder<std::string>({"a", "b", "c", "isolated"}), rand);
	auto global = tree.global_window();
	auto& agent = tree.agent;
	auto* root = tree.tree->left_child;
	ct::TreeWindow child(tree, root, {root->left_child->left_child, root->left_child->right_child, root->right_child});
	const auto saved = agent.back_up(child);
	const auto original = root->val;
	TestOptimizer failing{[&](ct::Agent<net::Network<double, double>>& current) { current.rebuild_window(ThrowingWindowBuilder{}, rand); }};
	TestOptimizer outer{[&](ct::Agent<net::Network<double, double>>& current) {
		current.available_nodes(3);
		bool threw = false;
		try {
			current.optimize(child, failing, window_cost(child), rand);
		} catch (const std::runtime_error&) {
			threw = true;
		}
		require(threw && current.view() == &global, "nested exception restores the caller's view pointer");
		current.restore(child, saved);
		require(current.view() == &global && global.root->val.leaf_num == 4 && child.root->val.leaf_num == 3,
		        "restore repairs counts after a partially completed nested build");
		require(same_value(child.root->val, original), "exception restore keeps saved values");
		current.validate();
		check_available_nodes(global, 3);
	}};
	agent.optimize(global, outer, window_cost(global), rand);
	require(agent.view() == nullptr, "restored nested failure does not leave a dangling view");
	bool threw = false;
	try {
		agent.optimize(child, failing, window_cost(child), rand);
	} catch (const std::runtime_error&) {
		threw = true;
	}
	require(threw && agent.view() == nullptr, "top-level failure releases its view");
	agent.restore(child, saved);
	agent.validate(child);
	agent.optimize(global, outer, window_cost(global), rand);
}

void test_window_build() {
	TestTree tree(make_input_network());
	tree.agent.set_require_connected_output(false);
	std::default_random_engine rand(27);
	tree.agent.build_tree(ct::NonPreprocess{}, nestopt::PathBuilder<std::string>({"a", "b", "c", "isolated"}), rand);
	auto outer = tree.global_window();
	initialize_counts(outer);
	const auto outer_nodes = *outer.internal_nodes;
	auto* root = tree.tree->left_child;
	auto* inner = root->left_child;
	auto* a = tree.working_lat.at("a").val;
	auto* b = tree.working_lat.at("b").val;
	auto* c = tree.working_lat.at("c").val;
	ct::TreeWindow window(tree, root, {a, b, c});
	const auto saved = agent_of(window).back_up(window);
	const auto original_ancestor = tree.tree->val;
	std::reverse(window.internal_nodes->begin(), window.internal_nodes->end());
	operations(window).rebuild_window(nestopt::PathBuilder<int>({1, 2, 0}), rand);
	require(window.root == root && tree.tree->left_child == root && root->left_child == inner &&
	            inner->left_child == b && inner->right_child == c && root->right_child == a,
	        "window builder consumes internal nodes and keeps original root for final merge");
	require(same_value(tree.tree->val, original_ancestor), "window build leaves ancestor caches unchanged");
	agent_of(window).fix_ancestors(window);
	require(std::abs(ct::cost_domain::to_log(tree.contraction_cost()) - std::log10(77.)) < 1e-6,
	        "explicit ancestor repair incorporates the rebuilt window cost");
	require(*outer.internal_nodes == outer_nodes, "accepted window build preserves outer node list");
	agent_of(outer).validate(outer);
	tree.validate();

	const auto rebuilt_ancestor = tree.tree->val;
	operations(window).restore(saved);
	require(inner->left_child == a && inner->right_child == b && root->right_child == c,
	        "window build rollback restores original topology");
	require(same_value(tree.tree->val, rebuilt_ancestor), "rollback does not repair stale ancestor caches");
	const auto value = root->val;
	const auto ancestor = tree.tree->val;
	bool threw = false;
	operations(window).available_nodes(2);
	try {
		operations(window).rebuild_window(ThrowingWindowBuilder{}, rand);
	} catch (const std::runtime_error&) {
		threw = true;
	}
	const bool kept_partial_build = inner->left_child == b && inner->right_child == c;
	const bool cleared_candidates = window.available_nodes().empty();
	operations(window).restore(saved);
	require(threw && kept_partial_build && cleared_candidates,
	        "builder propagates failure without rollback and invalidates available roots");
	require(same_value(root->val, value) && same_value(tree.tree->val, ancestor),
	        "caller restores the window without changing ancestor values");
	require(inner->left_child == a && inner->right_child == b && root->right_child == c,
	        "caller can restore links after a partially completed build");
#ifndef NDEBUG
	threw = false;
	try {
		operations(window).rebuild_window(nestopt::PathBuilder<int>({1, 2}), rand);
	} catch (const std::logic_error&) {
		threw = true;
	}
	const bool kept_incomplete_build = inner->left_child == b && inner->right_child == c;
	operations(window).restore(saved);
	require(threw && same_value(root->val, value) && same_value(tree.tree->val, ancestor),
	        "caller restores an incomplete builder result");
	require(kept_incomplete_build, "build does not automatically restore an incomplete result");
#endif
	agent_of(window).validate(window);
	agent_of(outer).validate(outer);
	operations(window).rebuild_window(nestopt::ExactBuilder{}, rand);
	agent_of(window).validate(window);
	agent_of(outer).validate(outer);
	ct::TreeWindow singleton(tree, root, {root});
	operations(singleton).rebuild_window(ThrowingBuilder{}, rand);
	agent_of(singleton).validate(singleton);
}

void test_invalid_windows() {
	Fixture f;
	Fixture other;
	for (const std::vector<ct::TreeNode*>& frontier : std::vector<std::vector<ct::TreeNode*>>{
	         {}, {nullptr}, {f.a, f.a, f.right}, {f.left, f.a, f.right}, {f.a, f.right},
	         {f.a, f.d}, {other.left, other.right}}) {
		ct::TreeWindow invalid(f.tree);
		*invalid.leaves = frontier;
		expect_invalid([&] { agent_of(invalid).validate(invalid); });
	}
	ct::TreeWindow foreign(other.tree);
	foreign.root = f.root;
	expect_invalid([&] { agent_of(foreign).validate(foreign); });
	ct::TreeWindow no_root(f.tree);
	no_root.root = nullptr;
	expect_invalid([&] { agent_of(no_root).validate(no_root); });
	ct::TreeWindow w(f.tree, f.root, {f.left, f.right});
	w.internal_nodes->clear();
	expect_invalid([&] { agent_of(w).validate(w); });
	operations(w).refresh_nodes();
	agent_of(w).validate(w);
	w.internal_nodes->push_back(f.root);
	expect_invalid([&] { agent_of(w).validate(w); });
}

void test_reordered_nodes() {
	Fixture f;
	ct::TreeWindow w(f.tree);
	std::swap(f.root->left_child, f.root->right_child);
	agent_of(w).validate(w); // Membership is valid even if traversal order changed.
	operations(w).refresh_nodes();
	require(*w.internal_nodes == std::vector{f.right, f.left, f.root}, "refresh traversal order");
	require(*w.leaves == std::vector{f.a, f.b, f.c, f.d}, "refresh preserves explicit leaf order");
	require(w.root == f.root && !f.root->parent, "refresh preserves root");
}

void test_invalid_tree_data() {
	Fixture f;
	auto* parent = f.a->parent;
	f.a->parent = f.right;
	expect_invalid([&] { f.tree.validate(); });
	f.a->parent = parent;
	f.a->val.flat_inds = {0, 0};
	expect_invalid([&] { f.tree.validate(); });
	f.a->val.flat_inds = {3};
	expect_invalid([&] { f.tree.validate(); });
	f.a->val.flat_inds = {0};
	f.b->val.tensor_id = 0;
	expect_invalid([&] { f.tree.validate(); });
	f.b->val.tensor_id = 1;
	auto* right = f.root->right_child;
	f.root->right_child = nullptr;
	expect_invalid([&] { f.tree.validate(); });
	f.root->right_child = right;
	f.root->right_child = f.root->left_child;
	expect_invalid([&] { f.tree.validate(); });
	f.root->right_child = right;
	f.tree.validate();
}

void test_random_frontiers() {
	std::mt19937 rand(19);
	for (int n = 1; n <= 64; ++n) {
		TestTree tree(make_isolated_lat(n));
		tree.agent.set_require_connected_output(false);
		PendingTree pending;
		std::vector<ct::TreeNode*> active;
		for (int i = 0; i < n; ++i)
			active.push_back(tree.working_lat.at(std::to_string(i)).val);
		while (active.size() > 1) {
			std::shuffle(active.begin(), active.end(), rand);
			auto* a = active.back();
			active.pop_back();
			auto* b = active.back();
			active.pop_back();
			active.push_back(pending.join(a, b));
		}
		tree.tree = active.front();
		tree.built = true;
		pending.release();
		ct::TreeWindow window(tree, tree.tree, {tree.tree});
		for (int iteration = 1; iteration < n; ++iteration) {
			auto leaves = *window.leaves;
			std::shuffle(leaves.begin(), leaves.end(), rand);
			auto it = std::find_if(leaves.begin(), leaves.end(), [](auto* p) { return !p->is_leaf(); });
			require(it != leaves.end(), "missing expandable frontier node");
			auto* node = *it;
			*it = node->left_child;
			leaves.push_back(node->right_child);
			operations(window).set_leaves(std::move(leaves));
			agent_of(window).validate(window);
			require(window.internal_nodes->size() + 1 == window.leaves->size(), "binary window count");
		}
		require(window.leaves->size() == static_cast<std::size_t>(n), "complete release");
		tree.validate();
	}
}

void test_deep_tree_lifetime() {
	TestTree tree(make_isolated_lat(10000));
	tree.agent.set_require_connected_output(false);
	PendingTree pending;
	auto* root = tree.working_lat.at("0").val;
	for (int i = 1; i < 10000; ++i)
		root = pending.join(root, tree.working_lat.at(std::to_string(i)).val);
	tree.tree = root;
	tree.built = true;
	pending.release();
	ct::TreeWindow whole(tree);
	initialize_counts(whole);
	require(whole.leaves->size() == 10000 && whole.internal_nodes->size() == 9999, "deep tree");
	const auto roots = operations(whole).available_nodes(6);
	std::reverse(whole.internal_nodes->begin(), whole.internal_nodes->end());
	const auto nodes = *whole.internal_nodes;
	operations(whole).clear_available_nodes();
	const auto reordered_roots = operations(whole).available_nodes(6);
	require(std::unordered_set<ct::TreeNode*>(reordered_roots.begin(), reordered_roots.end()) ==
	            std::unordered_set<ct::TreeNode*>(roots.begin(), roots.end()),
	        "rebuild reads counts regardless of node pool order");
	operations(whole).fix_cost();
	require(*whole.internal_nodes == nodes, "recursive repair must not reorder the node pool");
	operations(whole).update_available_nodes(whole);
	require(operations(whole).available_nodes(6) == reordered_roots, "update preserves existing candidate order");
	const auto saved = agent_of(whole).back_up(whole);
	auto* left = root->left_child;
	std::swap(root->left_child, root->right_child);
	operations(whole).restore(saved);
	require(root->left_child == left, "restore on deep tree");
	agent_of(whole).validate(whole);
	tree.clear();
	require(!tree.tree, "clear did not reset tree");
	tree.clear();
	// The window is intentionally not used after clear; its destructor owns no nodes.
}

} // namespace

int main() {
	try {
		const auto run = [](const char* name, auto test) {
			try { test(); }
			catch (const std::exception& error) { throw std::runtime_error(std::string(name) + ": " + error.what()); }
		};
		run("defaults_and_edges", test_defaults_and_edges);
		run("network_construction", test_network_construction);
		run("build", test_build);
		run("build_trials", test_build_trials);
		run("exact_builder_contractions", test_exact_builder_contractions);
		run("preprocess", test_preprocess);
		run("bounded_preprocess", test_bounded_preprocess);
		run("windows", test_windows);
		run("global_window", test_global_window);
		run("agent_work_on", test_agent_work_on);
		run("agent_scopes_and_nested_calls", test_agent_scopes_and_nested_calls);
		run("optimizer_lifecycle_hooks", test_optimizer_lifecycle_hooks);
		run("agent_cost_queries", test_agent_cost_queries);
		run("available_nodes", test_available_nodes);
		run("balance_roots", test_balance_roots);
		run("coarse_count_recovery", test_coarse_count_recovery);
		run("optimize_counts_without_candidates", test_optimize_counts_without_candidates);
		run("unordered_incremental_roots", test_unordered_incremental_roots);
		run("frontier_membership", test_frontier_membership);
		run("window_size_range", test_window_size_range);
		run("expander_buffer_reuse", test_expander_buffer_reuse);
		run("choose_sub_window", test_choose_sub_window);
		run("window_optimize", test_window_optimize);
		run("fix_cost", test_fix_cost);
		run("incremental_roots", test_incremental_roots);
		run("window_backup", test_window_backup);
		run("local_window_restore", test_local_window_restore);
		run("window_build", test_window_build);
		run("agent_exception_restore", test_agent_exception_restore);
		run("invalid_windows", test_invalid_windows);
		run("reordered_nodes", test_reordered_nodes);
		run("invalid_tree_data", test_invalid_tree_data);
		run("random_frontiers", test_random_frontiers);
		run("deep_tree_lifetime", test_deep_tree_lifetime);
		std::cout << "tree/window tests passed ("
		          << (ct::cost_domain::is_linear ? "LINEAR" : "LOG") << ")\n";
	} catch (const std::exception& error) {
		std::cerr << error.what() << '\n';
		return 1;
	}
}
