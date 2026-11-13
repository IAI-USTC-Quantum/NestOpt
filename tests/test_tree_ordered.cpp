#include "nestopt/optimizers/ordered.hpp"
#include "tree_test_support.hpp"
#include "nestopt/builders/path.hpp"

#include <cmath>
#include <iostream>
#include <iterator>

namespace ct = nestopt;

namespace {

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

bool same_value(const ct::NodeValue& a, const ct::NodeValue& b) {
	return a.tensor_id == b.tensor_id && a.flat_inds == b.flat_inds &&
	       a.this_cost == b.this_cost && a.this_weight == b.this_weight &&
	       a.contraction_cost == b.contraction_cost && a.hist_max_weight == b.hist_max_weight &&
	       a.children_num == b.children_num && a.leaf_num == b.leaf_num;
}

void check_local_values(const ct::TreeWindow<net::Network<double, double>>& window) {
	for (auto* node : *window.internal_nodes) {
		const auto expected = ct::contract_value(node->left_child->val, node->right_child->val, window.flat_edges);
		require(node->val.flat_inds == expected.flat_inds && node->val.children_num == expected.children_num &&
		            node->val.leaf_num == expected.leaf_num, "ordered writeback indices/count mismatch");
		near(node->val.this_cost, expected.this_cost, "ordered writeback local cost mismatch");
		near(node->val.this_weight, expected.this_weight, "ordered writeback weight mismatch");
	}
}

void check_aggregate_values(ct::TreeNode* node, const ct::FlatEdges& edges) {
	if (!node->left_child)
		return;
	check_aggregate_values(node->left_child, edges);
	check_aggregate_values(node->right_child, edges);
	const auto expected = ct::contract_value(node->left_child->val, node->right_child->val, edges);
	near(node->val.contraction_cost, expected.contraction_cost, "explicit fix did not repair aggregate cost");
	near(node->val.hist_max_weight, expected.hist_max_weight, "explicit fix did not repair aggregate memory");
}

struct Reference {
	std::vector<int> inds;
	long double cost = 0.;
};

// Enumerate all ordered trees using physical edge dimensions, independently of
// the interval DP's weight recurrence and approximate cost arithmetic.
std::vector<Reference> enumerate(const std::vector<ct::TreeNode*>& order, int first, int last,
                                 const ct::FlatEdges& edges, bool connected) {
	if (first == last)
		return {{order[first]->val.flat_inds, 0.}};
	std::vector<Reference> result;
	for (int split = first; split < last; ++split) {
		const auto left = enumerate(order, first, split, edges, connected);
		const auto right = enumerate(order, split + 1, last, edges, connected);
		for (const auto& a : left) {
			for (const auto& b : right) {
				std::vector<int> shared, all;
				std::set_intersection(a.inds.begin(), a.inds.end(), b.inds.begin(), b.inds.end(),
				                      std::back_inserter(shared));
				if (connected && shared.empty())
					continue;
				std::set_union(a.inds.begin(), a.inds.end(), b.inds.begin(), b.inds.end(),
				               std::back_inserter(all));
				long double cost = 1.;
				for (int edge : all) {
					const long double w = edges.edge_weight[edge];
					if constexpr (ct::cost_domain::is_linear)
						cost *= w * w;
					else
						cost *= std::pow(10.L, w);
				}
				Reference candidate;
				std::set_symmetric_difference(a.inds.begin(), a.inds.end(), b.inds.begin(), b.inds.end(),
				                              std::back_inserter(candidate.inds));
				candidate.cost = a.cost + b.cost + cost;
				result.push_back(std::move(candidate));
			}
		}
	}
	return result;
}

void collect_reference_order(ct::TreeNode* node, std::unordered_set<ct::TreeNode*>& remaining,
                             std::vector<ct::TreeNode*>& order, std::default_random_engine& rand) {
	if (remaining.erase(node)) {
		order.push_back(node);
		return;
	}
	require(node && node->left_child && node->right_child, "reference frontier must cover a binary tree");
	auto* left = node->left_child;
	auto* right = node->right_child;
	if (std::bernoulli_distribution(0.5)(rand))
		std::swap(left, right);
	collect_reference_order(left, remaining, order, rand);
	collect_reference_order(right, remaining, order, rand);
}

double reference_cost(const ct::TreeWindow<net::Network<double, double>>& window, std::default_random_engine& rand, bool connected) {
	std::unordered_set<ct::TreeNode*> remaining(window.leaves->begin(), window.leaves->end());
	std::vector<ct::TreeNode*> order;
	collect_reference_order(window.root, remaining, order, rand);
	require(remaining.empty(), "reference frontier must be fully visited");
	const auto candidates = enumerate(order, 0, static_cast<int>(order.size()) - 1, window.flat_edges, connected);
	require(!candidates.empty(), "reference must have a legal tree");
	long double best = candidates.front().cost;
	for (const auto& candidate : candidates)
		best = std::min(best, candidate.cost);
	if constexpr (ct::cost_domain::is_linear)
		return static_cast<double>(best);
	else
		return static_cast<double>(std::log10(best));
}

void test_ordered_minimum() {
	ct::OrderedOptimizer ordered;
	int improvements = 0;
	for (bool connected : {true, false}) {
		ordered.connected = connected;
		for (int size = 2; size <= 8; ++size) {
			for (int seed = 1; seed <= 4; ++seed) {
				std::default_random_engine rand(seed);
				TestTree tree(make_lat(size));
				tree.agent.build_tree(ct::NonPreprocess{}, nestopt::PathBuilder<std::string>(names(size)), rand);
				tree.agent.set_require_connected_output(connected);
				auto window = tree.global_window();
				initialize_counts(window);
				std::reverse(window.internal_nodes->begin(), window.internal_nodes->end());
				std::reverse(window.leaves->begin(), window.leaves->end());
				const auto nodes = *window.internal_nodes;
				const auto leaves = *window.leaves;
				const auto* root_inds = window.root->val.flat_inds.data();
				const double before = window_cost(window);
				auto reference_rand = rand;
				const double expected = reference_cost(window, reference_rand, connected);
				std::vector<std::pair<double, double>> caches;
				for (std::size_t i = 0; i < nodes.size(); ++i) {
					nodes[i]->val.contraction_cost = ct::cost_domain::cost_from_log(40. + i);
					nodes[i]->val.hist_max_weight = ct::cost_domain::weight_from_log(30. + i);
					caches.emplace_back(nodes[i]->val.contraction_cost, nodes[i]->val.hist_max_weight);
				}
				// Ordered ignores the protocol's cap, and must not consult stale aggregate caches.
				require(tree.agent.optimize(window, ordered, ct::cost_domain::additive_zero(), rand),
				        "ordered optimization should succeed");
				near(window_cost(window), expected, "ordered result differs from exhaustive reference");
				require(rand == reference_rand, "order generation differs from the existing algorithm");
				require(window_cost(window) <= before * (ct::cost_domain::is_linear ? 1.00000001 : 1.) + 1e-7,
				        "compatible-order optimization worsened a legal input tree");
				improvements += window_cost(window) < before;
				require(*window.leaves == leaves && *window.internal_nodes == nodes && window.root == tree.tree &&
				            window.root->val.flat_inds.data() == root_inds, "ordered changed the window or root indices buffer");
				for (std::size_t i = 0; i < nodes.size(); ++i) {
					require(nodes[i]->val.contraction_cost == caches[i].first &&
					            nodes[i]->val.hist_max_weight == caches[i].second,
					        "ordered must leave aggregate repair to the caller");
				}
				check_local_values(window);
				operations(window).fix_cost();
				check_aggregate_values(window.root, window.flat_edges);
				tree.validate();
			}
		}
	}
	require(improvements > 0, "tests must exercise changed topologies");
}

void test_opaque_nested_window() {
	std::default_random_engine rand(818);
	TestTree tree(make_lat(14));
	tree.agent.build_tree(ct::NonPreprocess{}, nestopt::PathBuilder<std::string>(names(14)), rand);
	auto global = tree.global_window();
	ct::OrderedOptimizer ordered;
	TestOptimizer outer{[&](auto& agent) {
		auto* root = global.root->left_child;
		std::vector<ct::TreeNode*> frontier{root};
		while (frontier.size() < 6) {
			auto* node = frontier.front();
			frontier.front() = node->left_child;
			frontier.push_back(node->right_child);
		}
		ct::TreeWindow sub(tree, root, frontier);
		const auto pool = *sub.internal_nodes;
		const auto global_before = *global.root;
		require(frontier.front()->val.leaf_num > 1, "test requires an opaque multi-leaf subtree");
		std::vector<ct::TreeNode*> frozen = frontier;
		for (std::size_t i = 0; i < frozen.size(); ++i) {
			if (frozen[i]->left_child) {
				frozen.push_back(frozen[i]->left_child);
				frozen.push_back(frozen[i]->right_child);
			}
		}
		std::vector<ct::TreeNode> frozen_before;
		for (auto* node : frozen)
			frozen_before.push_back(*node);
		agent.available_nodes(5);
		const auto saved = agent.back_up(sub);
		for (int step = 0; step < 12; ++step) {
			auto reference_rand = rand;
			const double expected = reference_cost(sub, reference_rand, true);
			require(agent.optimize(sub, ordered, window_cost(sub), rand), "nested ordered failed");
			near(window_cost(sub), expected, "opaque leaves changed the ordered objective");
			require(agent.view() == &global && *sub.internal_nodes == pool && sub.root == root,
			        "nested ordered changed caller view or node pool");
			check_local_values(global);
			std::unordered_set<ct::TreeNode*> expected_roots, actual_roots;
			for (auto* node : *global.internal_nodes)
				if (node->val.leaf_num >= 4)
					expected_roots.insert(node);
			for (auto* node : agent.available_nodes(5))
				actual_roots.insert(node);
			require(expected_roots == actual_roots, "ordered did not update parent available roots");
		}
		for (std::size_t i = 0; i < frozen.size(); ++i) {
			require(frozen[i]->left_child == frozen_before[i].left_child &&
			            frozen[i]->right_child == frozen_before[i].right_child &&
			            same_value(frozen[i]->val, frozen_before[i].val), "ordered changed a frontier subtree");
			if (i >= frontier.size())
				require(frozen[i]->parent == frozen_before[i].parent, "ordered changed a frontier descendant's parent");
		}
		require(same_value(global.root->val, global_before.val) && root->parent == global.root,
		        "ordered must not repair ancestors");
		agent.restore(sub, saved);
		agent.fix_cost();
		check_aggregate_values(global.root, global.flat_edges);
		tree.validate();
	}};
	tree.agent.optimize(global, outer, window_cost(global), rand);
	require(tree.agent.view() == nullptr, "outer view was not released");
}

void test_disconnected_and_singleton() {
	std::default_random_engine rand(25);
	ct::OrderedOptimizer ordered;
	for (int size : {2, 5}) {
		TestTree tree(make_lat(size, true));
		tree.agent.set_require_connected_output(false);
		tree.agent.build_tree(ct::NonPreprocess{}, nestopt::PathBuilder<std::string>(names(size)), rand);
		auto window = tree.global_window();
		initialize_counts(window);
		std::vector<ct::TreeNode> saved;
		for (auto* node : *window.internal_nodes)
			saved.push_back(*node);
		ordered.connected = true;
		bool rejected = false;
		try { tree.agent.optimize(window, ordered, window_cost(window), rand); }
		catch (const std::invalid_argument&) { rejected = true; }
		require(rejected, "connected Ordered must reject a false window tag");
		for (std::size_t i = 0; i < saved.size(); ++i) {
			auto* node = (*window.internal_nodes)[i];
			require(node->parent == saved[i].parent && node->left_child == saved[i].left_child &&
			            node->right_child == saved[i].right_child && same_value(node->val, saved[i].val),
			        "failed ordered optimization changed the tree");
		}
		ordered.connected = false;
		tree.agent.set_require_connected_output(false);
		require(tree.agent.optimize(window, ordered, window_cost(window), rand), "unrestricted window should succeed");
		check_local_values(window);
		operations(window).fix_cost();
		tree.validate();
	}
	TestTree tree(make_lat(1));
	tree.agent.build_tree(ct::NonPreprocess{}, nestopt::PathBuilder<std::string>(names(1)), rand);
	auto window = tree.global_window();
	const auto before = window.root->val;
	const auto rng = rand;
	ordered.connected = true;
	require(tree.agent.optimize(window, ordered, window_cost(window), rand), "singleton should succeed");
	require(same_value(window.root->val, before) && rand == rng, "singleton must be unchanged");
}

void test_repeated_large_window() {
	std::default_random_engine rand(701);
	TestTree tree(make_lat(48));
	tree.agent.build_tree(ct::NonPreprocess{}, nestopt::PathBuilder<std::string>(names(48)), rand);
	auto window = tree.global_window();
	initialize_counts(window);
	const auto leaves = *window.leaves;
	const auto nodes = *window.internal_nodes;
	ct::OrderedOptimizer ordered;
	for (int step = 0; step < 12; ++step) {
		const double before = window_cost(window);
		require(tree.agent.optimize(window, ordered, before, rand), "large ordered window failed");
		require(window_cost(window) <= before * (ct::cost_domain::is_linear ? 1.00000001 : 1.) + 1e-7,
		        "repeated ordered pass worsened cost");
		check_local_values(window);
		require(*window.leaves == leaves && *window.internal_nodes == nodes, "large ordered window replaced node pool");
		tree.agent.validate(window);
	}
	operations(window).fix_cost();
	check_aggregate_values(window.root, window.flat_edges);
	tree.validate();
}

} // namespace

int main() {
	try {
		test_ordered_minimum();
		test_opaque_nested_window();
		test_disconnected_and_singleton();
		test_repeated_large_window();
		std::cout << "tree ordered tests passed\n";
		return 0;
	} catch (const std::exception& error) {
		std::cerr << error.what() << '\n';
		return 1;
	}
}
