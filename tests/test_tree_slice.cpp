#include "tree_test_support.hpp"
#include "nestopt/builders/random.hpp"
#include "nestopt/optimizers/exact.hpp"

#include <cmath>
#include <functional>
#include <iostream>
#include <limits>
#include <sstream>

namespace ct = nestopt;
using State = ct::Agent<net::Network<double, double>>::State;

namespace {

void require(bool condition, const char* message) {
	if (!condition)
		throw std::runtime_error(message);
}

template <typename Action> void rejects(Action action) {
	bool failed = false;
	try { action(); } catch (const std::logic_error&) { failed = true; }
	require(failed, "operation must reject an invalid Agent/Tree state");
}

void near(double a, double b) {
	const double tolerance = ct::cost_domain::is_linear ? 1e-10 * std::max(1., std::abs(b)) : 2e-6;
	require(std::abs(a - b) <= tolerance, "slice values disagree with independent reconstruction");
}

net::Network<double, double> network() {
	net::Network<double, double> lat;
	for (const auto* key : {"a", "b", "c", "d"})
		lat.add(key, 0.);
	int next = 0;
	for (const auto& [a, b, dimension] : std::vector<std::tuple<std::string, std::string, double>>{
	         {"a", "b", 2.}, {"a", "b", 3.}, {"b", "c", 11.}, {"c", "d", 5.}, {"a", "d", 1.}}) {
		const auto key = std::to_string(next++);
		const auto log_d = std::log10(dimension);
		lat.add_edge(a, b, key, key, log_d);
		lat.at(a).val += log_d;
		lat.at(b).val += log_d;
	}
	lat.add_ind("c", "open", std::log10(7.));
	lat.at("c").val += std::log10(7.);
	return lat;
}

// Recontract a hypothetical sliced tree from its physical leaves, without using
// the slice implementation or any cumulative caches in the source tree.
ct::NodeValue reference(const ct::TreeNode* node, const ct::FlatEdges& edges, int removed) {
	if (!node->is_leaf())
		return ct::contract_value(reference(node->left_child, edges, removed),
		                          reference(node->right_child, edges, removed), edges);
	auto value = node->val;
	const auto pos = std::find(value.flat_inds.begin(), value.flat_inds.end(), removed);
	if (pos != value.flat_inds.end()) {
		ct::cost_domain::remove_weight(value.this_weight, edges.edge_weight[removed]);
		value.flat_inds.erase(pos);
	}
	value.contraction_cost = ct::cost_domain::additive_zero();
	value.hist_max_weight = value.this_weight;
	return value;
}

void check_nodes(ct::TreeNode* node, const ct::FlatEdges& edges) {
	const auto expected = reference(node, edges, -1);
	require(node->val.flat_inds == expected.flat_inds, "all indices must match reconstruction");
	near(node->val.this_weight, expected.this_weight);
	near(node->val.this_cost, expected.this_cost);
	near(node->val.contraction_cost, expected.contraction_cost);
	near(node->val.hist_max_weight, expected.hist_max_weight);
	if (!node->is_leaf()) {
		check_nodes(node->left_child, edges);
		check_nodes(node->right_child, edges);
	}
}

struct ObserverPreprocessor {
	std::function<void()> observe;
	template <typename... Args> void run(Args&&...) { observe(); }
};

struct ObserverBuilder {
	std::function<void()> observe;
	template <typename Lat, typename Absorb, typename Contract, typename Random>
	auto run(Lat& lat, Absorb&& absorb, Contract&& contract, Random& rand) {
		observe();
		return ct::RandomBuilder{}.run(lat, absorb, contract, rand);
	}
};

struct HookOptimizer {
	std::function<void()> on_init, on_run, on_finish;
	template <typename Agent> void init(Agent&) { on_init(); }
	template <typename Agent, typename Random> bool run(Agent&, double, Random&) { on_run(); return true; }
	template <typename Agent, typename Window> void finish(Agent&, Window*) { on_finish(); }
};

void test_states() {
	TestTree tree(network());
	auto& agent = tree.agent;
	std::default_random_engine rand(7);
	require(!tree.built && agent.state() == State::idle, "initial states");
	rejects([&] { agent.slice(); });
	ObserverPreprocessor pre{[&] {
		require(agent.state() == State::build && !tree.built, "preprocessor runs in build state");
		rejects([&] { agent.work_on(tree); });
		rejects([&] { agent.slice(); });
		rejects([&] { agent.build_tree(ct::NonPreprocess{}, ct::RandomBuilder{}, rand); });
	}};
	ObserverBuilder builder{[&] {
		require(agent.state() == State::build && !tree.built, "builder runs before built becomes true");
		throw std::runtime_error("builder failure");
	}};
	try { agent.build_tree(pre, builder, rand); } catch (const std::runtime_error&) {}
	require(agent.state() == State::idle && !tree.built && !tree.tree, "failed build restores idle and stays unbuilt");
	builder.observe = [&] { require(agent.state() == State::build, "retry build state"); };
	agent.build_tree(pre, builder, rand);
	require(tree.built && agent.state() == State::idle, "successful build installs built state");
	auto global = tree.global_window();
	const auto check_busy = [&] {
		require(agent.state() == State::optimize, "all optimizer hooks run in optimize state");
		rejects([&] { agent.slice(); });
		rejects([&] { agent.build_tree(ct::NonPreprocess{}, ct::RandomBuilder{}, rand); });
		rejects([&] { agent.work_on(tree); });
	};
	HookOptimizer hooks{check_busy, check_busy, check_busy};
	tree.built = false;
	rejects([&] { agent.optimize(global, hooks, 0., rand); });
	tree.built = true;
	for (int failing_hook = 0; failing_hook != 3; ++failing_hook) {
		auto failure = hooks;
		auto thrower = [&] { check_busy(); throw std::runtime_error("hook failure"); };
		if (failing_hook == 0) failure.on_init = thrower;
		if (failing_hook == 1) failure.on_run = thrower;
		if (failing_hook == 2) failure.on_finish = thrower;
		try { agent.optimize(global, failure, 0., rand); } catch (const std::runtime_error&) {}
		require(agent.state() == State::idle && !agent.view(), "throwing optimizer restores idle/view");
	}
	auto sub = global;
	HookOptimizer outer{check_busy, [&] {
		agent.optimize(sub, hooks, 0., rand);
		require(agent.state() == State::optimize && agent.view() == &global, "nested optimizer restores parent state");
	}, check_busy};
	agent.optimize(global, outer, 0., rand);
	require(agent.state() == State::idle, "normal optimize returns to idle");
	tree.clear();
	require(!tree.built, "clear resets built");
	rejects([&] { agent.slice(); });

	bool empty_rejected = false;
	try { TestTree empty(net::Network<double, double>{}); }
	catch (const std::invalid_argument&) { empty_rejected = true; }
	require(empty_rejected, "empty networks cannot create a sliceable Tree");
}

template <typename Preprocessor> void test_slices(Preprocessor pre, unsigned seed) {
	TestTree tree(network());
	std::default_random_engine rand(seed);
	tree.agent.build_tree(pre, ct::RandomBuilder{}, rand);
	const auto nodes = ct::slice_nodes(tree.tree);
	std::vector<std::tuple<ct::TreeNode*, ct::TreeNode*, ct::TreeNode*, std::size_t, std::size_t>> links;
	for (auto* node : nodes) {
		links.emplace_back(node->parent, node->left_child, node->right_child, node->val.leaf_num, node->val.children_num);
		// Cumulative caches need not be current before slicing.
		node->val.contraction_cost = 123.;
		node->val.hist_max_weight = 456.;
	}
	const auto leaves = tree.leaves;
	for (int iteration = 0; iteration < 5; ++iteration) {
		std::vector<double> scores(tree.flat_edges.edge_weight.size(), 1e300);
		for (std::size_t edge = 0; edge < scores.size(); ++edge) {
			const double weight = tree.flat_edges.edge_weight[edge];
			if (weight <= ct::cost_domain::weight_identity()) continue;
			const auto after = reference(tree.tree, tree.flat_edges, edge);
			scores[edge] = ct::cost_domain::to_log(after.contraction_cost) + ct::cost_domain::weight_score_to_log(weight);
		}
		const auto sliced = tree.agent.slice();
		require(scores[sliced.edge] <= *std::min_element(scores.begin(), scores.end()) + 2e-6,
		        "selected edge must minimize dimension times complete per-slice cost");
		require(tree.slices.size() == static_cast<std::size_t>(iteration + 1) &&
		            tree.slices.back().edge == sliced.edge && sliced.log_dimension > 0., "slice history");
		require(tree.flat_edges.edge_weight[sliced.edge] == ct::cost_domain::weight_identity(), "edge slot retired without renumbering");
		for (std::size_t i = 0; i < nodes.size(); ++i) {
			const auto* node = nodes[i];
			require(std::find(node->val.flat_inds.begin(), node->val.flat_inds.end(), sliced.edge) == node->val.flat_inds.end(),
			        "sliced edge must disappear from every node, including physical leaves");
			require(links[i] == std::make_tuple(node->parent, node->left_child, node->right_child, node->val.leaf_num, node->val.children_num),
			        "slicing preserves topology and both kinds of counts");
		}
		for (const auto& [key, node] : tree.working_lat) {
			std::vector<double> network_weights, tree_weights;
			for (const auto& [ind_key, ind] : node.inds) network_weights.push_back(ind.val);
			for (int edge : node.val->val.flat_inds) tree_weights.push_back(tree.flat_edges.edge_weight[edge]);
			std::sort(network_weights.begin(), network_weights.end());
			std::sort(tree_weights.begin(), tree_weights.end());
			require(network_weights == tree_weights, "working TN indices must match tree frontier indices");
		}
		check_nodes(tree.tree, tree.flat_edges);
		require(tree.leaves == leaves && tree.built && tree.agent.state() == State::idle, "slice preserves leaves/built and restores idle");
		std::ostringstream diagnosis;
		require(tree.working_lat.consistency(diagnosis), "working TN remains consistent after deleting both endpoints");
		tree.validate();
	}
	bool no_edge = false;
	try { tree.agent.slice(); } catch (const std::runtime_error&) { no_edge = true; }
	require(no_edge && tree.agent.state() == State::idle, "dimension-one edges are not sliced again");
	auto global = tree.global_window();
	ct::ExactOptimizer exact;
	exact.connected = false;
	tree.agent.set_require_connected_output(false);
	tree.agent.optimize(global, exact, window_cost(global), rand);
	for (auto* node : nodes)
		for (const auto& sliced : tree.slices)
			require(!ct::contains_edge(node, sliced.edge), "later optimization must not reintroduce sliced edges");
	tree.clear();
	require(tree.slices.empty() && !tree.built, "clear discards slice history");
}

void test_singleton_slice() {
	net::Network<double, double> lat;
	lat.add("a", 2.);
	lat.add_ind("a", "open", 2.);
	TestTree tree(lat);
	std::default_random_engine rand(1);
	tree.agent.build_tree(ct::NonPreprocess{}, ct::RandomBuilder{}, rand);
	const auto saved = tree.agent.duplicate_tree();
	const auto result = tree.agent.slice();
	require(result.log_dimension == 2. && tree.tree->val.flat_inds.empty() && tree.working_lat.edges.empty(), "singleton dangling edge removed");
	near(tree.agent.tree_memory(), 1.);
	std::unique_ptr<ct::Tree<decltype(lat)>> loaded;
	ct::Agent<decltype(lat)> loader;
	loaded = load_tree(loader, *saved);
	require(loaded->built && loaded->slices.empty() && loaded->tree->val.flat_inds.size() == 1 && loaded->working_lat.edges.size() == 1,
	        "snapshot must restore a legacy-key singleton and its dangling edge");
	const auto again = loader.slice();
	require(again.edge == result.edge && again.log_dimension == result.log_dimension,
	        "restored working edge must retain its flat id and dimension");
}

} // namespace

int main() {
	try {
		test_states();
		for (unsigned seed = 0; seed < 12; ++seed) {
			test_slices(ct::NonPreprocess{}, seed);
			test_slices(ct::Preprocess<std::string>{}, seed);
		}
		test_singleton_slice();
		std::cout << "tree slice/state tests passed\n";
	} catch (const std::exception& e) {
		std::cerr << e.what() << '\n';
		return 1;
	}
}
