#include "nestopt/window/root_choosers/flops.hpp"
#include "nestopt/window/root_choosers/size.hpp"
#include "nestopt/window/expanders/bfs.hpp"
#include "nestopt/window/expanders/dfs.hpp"
#include "nestopt/builders/path.hpp"
#include "tree_test_support.hpp"

#include <array>
#include <iostream>
#include <unordered_set>

namespace ct = nestopt;

namespace {

void require(bool condition, const char* message) {
	if (!condition)
		throw std::runtime_error(message);
}

struct Candidates {
	std::vector<ct::TreeNode*> nodes;
	const auto& available_nodes() const { return nodes; }
};

template <typename Chooser, ct::RootWeight Weight> void test_weighted_chooser() {
	std::array<ct::TreeNode, 4> nodes;
	Candidates view;
	for (auto& node : nodes)
		view.nodes.push_back(&node);
	Chooser chooser;
	std::default_random_engine actual(37), expected(37);
	for (double power : {0.5, 1., 2., 4.}) {
		chooser.weight_power = power;
		// Recompute after cost changes, candidate reordering and candidate filtering.
		for (int epoch = 0; epoch < 3; ++epoch) {
			std::array<double, 4> log_scores;
			for (std::size_t i = 0; i < nodes.size(); ++i) {
				const double flops = 2. * ((i + epoch) % nodes.size());
				const double size = 3. * ((nodes.size() - i + epoch) % nodes.size());
				nodes[i].val.this_cost = ct::cost_domain::cost_from_log(flops);
				nodes[i].val.this_weight = ct::cost_domain::weight_from_log(size);
				log_scores[i] = Weight == ct::RootWeight::flops ? flops : size;
			}
			view.nodes.clear();
			for (std::size_t i = epoch == 2 ? 1 : 0; i < nodes.size(); ++i)
				view.nodes.push_back(&nodes[i]);
			if (epoch == 1)
				std::reverse(view.nodes.begin(), view.nodes.end());
			const auto original = view.nodes;
			std::vector<double> weights;
			for (auto* node : view.nodes)
				weights.push_back(std::pow(10., log_scores[node - nodes.data()] / power));
			std::discrete_distribution<std::size_t> distribution(weights.begin(), weights.end());
			for (int draw = 0; draw < 128; ++draw) {
				auto* selected = draw % 2 ? chooser.run(view, actual) : chooser.run(view.nodes, actual);
				require(selected == view.nodes[distribution(expected)], "weighted chooser differs from physical-score probabilities");
			}
			require(view.nodes == original && actual == expected, "chooser changed candidates or RNG draw count");
			for (std::size_t i = 0; i < nodes.size(); ++i) {
				const double log_score = Weight == ct::RootWeight::flops ? ct::cost_domain::to_log(nodes[i].val.this_cost) :
				                                                        ct::cost_domain::weight_score_to_log(nodes[i].val.this_weight);
				require(std::abs(log_score - log_scores[i]) < 1e-12, "chooser changed node scores");
			}
		}
	}
	// Large common scales must not overflow when taking score^(1 / power).
	chooser.weight_power = 0.5;
	view.nodes = {&nodes[0], &nodes[1]};
	for (std::size_t i = 0; i < 2; ++i) {
		nodes[i].val.this_cost = ct::cost_domain::cost_from_log(298. + i);
		nodes[i].val.this_weight = ct::cost_domain::weight_from_log(298. + i);
	}
	std::discrete_distribution<std::size_t> large({1., 100.});
	for (int draw = 0; draw < 128; ++draw)
		require(chooser.run(view, actual) == view.nodes[large(expected)], "large-score normalization changed probabilities");
	view.nodes = {&nodes[1]};
	require(chooser.run(view, actual) == &nodes[1], "singleton candidate was not selected");
	auto copy = chooser;
	copy.weight_power = 4.;
	require(chooser.weight_power == 0.5, "copied chooser shared its configuration");
}

struct Fixture {
	static ct::TensorNetwork network() {
		ct::TensorNetwork tn;
		tn.node_indices.resize(9);
		for (int i = 0; i < 8; ++i) {
			tn.bond_dimensions.push_back(2 + i % 3);
			tn.node_indices[i].push_back(i);
			tn.node_indices[i + 1].push_back(i);
		}
		return tn;
	}
	TestTree<ct::TensorNetwork> tree{network()};
	Fixture() {
		std::default_random_engine rand(1);
		ct::BiPathBuilder<int> builder({{0, 1}, {2, 3}, {0, 2}, {4, 5}, {6, 7}, {6, 8}, {4, 6}, {0, 4}});
		tree.agent.build_tree(ct::NonPreprocess{}, builder, rand);
	}
};

// Reference the former application traversal, including frontier order and ties.
std::vector<ct::TreeNode*> reference_frontier(ct::TreeNode* root, std::size_t size, ct::TraversalOrder order) {
	std::vector<ct::TreeNode*> leaves, queue{root};
	while (leaves.size() + queue.size() < size && !queue.empty()) {
		const std::size_t pos = order == ct::TraversalOrder::dfs ? queue.size() - 1 : 0;
		auto* node = queue[pos];
		queue.erase(queue.begin() + pos);
		if (node->val.leaf_num == 1) {
			leaves.push_back(node);
			continue;
		}
		auto* left = node->left_child;
		auto* right = node->right_child;
		if (left->val.leaf_num < right->val.leaf_num)
			std::swap(left, right);
		queue.push_back(right);
		queue.push_back(left);
	}
	leaves.insert(leaves.end(), queue.begin(), queue.end());
	return leaves;
}

template <typename Expander, ct::TraversalOrder Order, typename Window> void check_expansion(Window& window) {
	Expander expander;
	std::default_random_engine rand(23);
	const auto original_rand = rand;
	operations(window).call([&](auto& agent) {
		agent.fix_cost();
		auto roots = *window.internal_nodes;
		roots.insert(roots.end(), window.leaves->begin(), window.leaves->end());
		for (auto* root : roots)
			for (std::size_t size = 1; size <= 12; ++size) {
				auto expanded = expander.run(window, root, size, rand);
				require(*expanded.leaves == reference_frontier(root, size, Order), "traversal changed frontier order");
				require(expanded.leaves->size() == std::min(size, root->val.leaf_num), "traversal returned wrong frontier size");
				Window sub(agent.tree(), root, *expanded.leaves);
				const std::unordered_set<ct::TreeNode*> expected(sub.internal_nodes->begin(), sub.internal_nodes->end());
				const std::unordered_set<ct::TreeNode*> actual(expanded.internal_nodes->begin(), expanded.internal_nodes->end());
				require(actual == expected && actual.size() == expanded.internal_nodes->size(), "incorrect expanded internal nodes");
				require(std::abs(ct::cost_domain::to_log(expanded.contraction_cost) -
				                 ct::cost_domain::to_log(sub.window_cost())) < 3e-7, "incorrect expansion cost");
				agent.validate(sub);
			}
	});
	require(rand == original_rand, "deterministic expansion consumed random numbers");
}

template <typename Expander, ct::TraversalOrder Order> void test_expander() {
	Fixture fixture;
	auto& tree = fixture.tree;
	auto window = tree.global_window();
	const auto original = tree.agent.compact_tree().contractions;
	check_expansion<Expander, Order>(window);
	// Freeze one nontrivial branch as an effective tensor.
	std::vector<ct::TreeNode*> frontier{tree.tree->left_child};
	for (auto* leaf : tree.leaves)
		if (leaf->is_weak_descendent_of(tree.tree->right_child))
			frontier.push_back(leaf);
	ct::TreeWindow<ct::TensorNetwork> coarse(tree, tree.tree, frontier);
	check_expansion<Expander, Order>(coarse);
	require(tree.agent.compact_tree().contractions == original, "expansion changed the contraction tree");

	Expander expander;
	ct::FlopsRootChooser chooser;
	std::default_random_engine rand(59);
	ct::TreeNode** leaves_data;
	ct::TreeNode** internal_data;
	{
		auto [sub, cost] = operations(window).choose_sub_window(chooser, expander, 9, rand);
		leaves_data = sub.leaves->data();
		internal_data = sub.internal_nodes->data();
	}
	{
		auto [first, cost] = operations(window).choose_sub_window(chooser, expander, 9, rand);
		require(first.leaves->data() == leaves_data && first.internal_nodes->data() == internal_data,
		        "expander failed to reuse released buffers");
		const auto leaves = *first.leaves;
		const auto nodes = *first.internal_nodes;
		auto copied = expander;
		auto [second, cost2] = operations(window).choose_sub_window(chooser, expander, 3, rand);
		auto [third, cost3] = operations(window).choose_sub_window(chooser, copied, 4, rand);
		require(*first.leaves == leaves && *first.internal_nodes == nodes, "later or copied expander overwrote a live window");
		require(second.leaves != third.leaves && second.internal_nodes != third.internal_nodes,
		        "copied expanders share writable buffers");
		tree.agent.validate(first);
		tree.agent.validate(second);
		tree.agent.validate(third);
	}
	auto [survivor, cost] = [&] {
		Expander temporary;
		ct::SizeRootChooser size_chooser;
		return operations(coarse).choose_sub_window(size_chooser, temporary, 4, rand);
	}();
	tree.agent.validate(survivor);
}

} // namespace

int main() {
	try {
		test_weighted_chooser<ct::FlopsRootChooser, ct::RootWeight::flops>();
		test_weighted_chooser<ct::SizeRootChooser, ct::RootWeight::size>();
		test_expander<ct::BFSExpander, ct::TraversalOrder::bfs>();
		test_expander<ct::DFSExpander, ct::TraversalOrder::dfs>();
		std::cout << "Window strategy tests passed.\n";
	} catch (const std::exception& error) {
		std::cerr << "window strategies: " << error.what() << '\n';
		return 1;
	}
}
