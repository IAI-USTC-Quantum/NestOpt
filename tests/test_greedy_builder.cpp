#include "nestopt/builders/greedy.hpp"
#include "nestopt/optimizers/exact.hpp"
#include "tree_test_support.hpp"

#include <iostream>
#include <limits>
#include <set>
#include <sstream>

namespace ct = nestopt;

namespace {

using Pair = std::pair<int, int>;
using Path = std::vector<Pair>;
using Indices = std::set<int>;

void require(bool condition, const char* message) {
	if (!condition)
		throw std::runtime_error(message);
}

void add_bond(ct::TensorNetwork& tn, int a, int b, int dimension) {
	const int edge = tn.bond_dimensions.size();
	tn.bond_dimensions.push_back(dimension);
	tn.node_indices[a].push_back(edge);
	if (b >= 0)
		tn.node_indices[b].push_back(edge);
}

ct::TensorNetwork fixture(int size, bool disconnected = false) {
	ct::TensorNetwork tn;
	tn.node_indices.resize(size);
	const int end = size - (disconnected ? 2 : 0);
	for (int a = 0; a < end; ++a)
		for (int b = a + 1; b < end; ++b)
			if (b == a + 1 || (a * b + a + b) % 3 == 0)
				add_bond(tn, a, b, 2 + (3 * a + 7 * b) % 9);
	if (end >= 2) {
		add_bond(tn, 0, 1, 5);
		add_bond(tn, 0, 1, 1);
	}
	for (int a = 0; a < size; a += 2)
		add_bond(tn, a, -1, 3 + a % 7);
	return tn;
}

// Record the actual execution order, not a postorder serialization of the tree.
Path build_path(const ct::TensorNetwork& tn, const ct::GreedyBuilder& builder,
                std::default_random_engine& rand) {
	net::Network<int, double, int, int> lat;
	for (int i = 0; i < static_cast<int>(tn.node_indices.size()); ++i)
		lat.emplace(i, decltype(lat)::NodeType(i, i));
	for (int edge = 0; edge < static_cast<int>(tn.bond_dimensions.size()); ++edge) {
		std::vector<int> ends;
		for (int i = 0; i < static_cast<int>(tn.node_indices.size()); ++i)
			if (std::ranges::find(tn.node_indices[i], edge) != tn.node_indices[i].end())
				ends.push_back(i);
		const double weight = ct::cost_domain::weight_from_log(std::log10(tn.bond_dimensions[edge]));
		if (ends.size() == 1)
			lat.add_ind(ends[0], edge, weight);
		else
			lat.add_edge(ends[0], ends[1], edge, edge, weight);
	}
	Path path;
	const auto result = builder.run(lat, net::no_absorb(), [&](int a, int b, const auto&) {
		path.emplace_back(a, b);
		return a;
	}, rand);
	require(lat.size() == 1 && result == 0 && path.size() + 1 == tn.node_indices.size(),
	        "greedy did not join every input exactly once");
	return path;
}

// Independent reference: physical element counts and explicit boundary sets.
struct Reference {
	const ct::TensorNetwork& tn;
	std::vector<Indices> legs;
	std::vector<bool> alive;
	long double cost = 0.;
	explicit Reference(const ct::TensorNetwork& input) : tn(input), alive(input.node_count(), true) {
		for (const auto& indices : tn.node_indices)
			legs.emplace_back(indices.begin(), indices.end());
	}
	long double size(const Indices& indices) const {
		long double result = 1.;
		for (int edge : indices)
			result *= tn.bond_dimensions[edge];
		return result;
	}
	Indices output(int a, int b) const {
		Indices result;
		std::set_symmetric_difference(legs[a].begin(), legs[a].end(), legs[b].begin(), legs[b].end(),
		                              std::inserter(result, result.end()));
		return result;
	}
	bool connected(int a, int b) const {
		return std::ranges::any_of(legs[a], [&](int edge) {
			return tn.bond_dimensions[edge] > 1 && legs[b].contains(edge);
		});
	}
	long double score(int a, int b, double costmod) const {
		return size(output(a, b)) / costmod - costmod * (size(legs[a]) + size(legs[b]));
	}
	void merge(int a, int b) {
		require(a != b && alive[a] && alive[b], "path contracted an inactive or repeated input");
		Indices involved;
		std::set_union(legs[a].begin(), legs[a].end(), legs[b].begin(), legs[b].end(),
		               std::inserter(involved, involved.end()));
		cost += size(involved);
		legs[a] = output(a, b);
		alive[b] = false;
	}
};

void check_cold_path(const ct::TensorNetwork& tn, const Path& path, double costmod) {
	Reference ref(tn);
	for (const auto [a, b] : path) {
		long double best = std::numeric_limits<long double>::max();
		bool connected = false;
		std::vector<std::pair<long double, int>> outputs;
		for (int i = 0; i < static_cast<int>(ref.legs.size()); ++i) {
			if (!ref.alive[i])
				continue;
			outputs.emplace_back(ref.size(ref.legs[i]), i);
			for (int j = i + 1; j < static_cast<int>(ref.legs.size()); ++j)
				if (ref.alive[j] && ref.connected(i, j)) {
					best = std::min(best, ref.score(i, j, costmod));
					connected = true;
				}
		}
		if (connected) {
			require(ref.connected(a, b), "greedy used an outer product before completing components");
			const auto actual = ref.score(a, b, costmod);
			require(std::abs(actual - best) <= 1e-10L * std::max(1.L, std::abs(best)),
			        "greedy did not select a minimum-score connected pair");
		} else {
			std::sort(outputs.begin(), outputs.end());
			require(Pair{a, b} == std::minmax(outputs[0].second, outputs[1].second),
			        "disconnected outputs were not combined smallest-first");
		}
		ref.merge(a, b);
	}
}

Path random_reference(const ct::TensorNetwork& tn, const ct::GreedyBuilder& builder,
                      std::default_random_engine& rand) {
	Reference ref(tn);
	struct Candidate { double score; int a, b; };
	std::vector<Candidate> candidates;
	auto add = [&](int a, int b) {
		if (!ref.connected(a, b))
			return;
		const long double s = ref.score(a, b, builder.costmod);
		const double h = s > 0. ? std::log(s) : (s < 0. ? -std::log(-s) : 0.);
		double u;
		do { u = std::uniform_real_distribution<double>(0., 1.)(rand); } while (u <= 0. || u >= 1.);
		candidates.push_back({h + builder.temperature * std::log(-std::log(u)), a, b});
	};
	for (int a = 0; a < tn.node_count(); ++a)
		for (int b = a + 1; b < tn.node_count(); ++b)
			for (int edge : ref.legs[a])
				if (tn.bond_dimensions[edge] > 1 && ref.legs[b].contains(edge))
					add(a, b);
	Path path;
	while (!candidates.empty()) {
		const auto chosen = *std::min_element(candidates.begin(), candidates.end(),
		    [](const auto& a, const auto& b) { return a.score < b.score; });
		const auto [a, b] = std::minmax(chosen.a, chosen.b);
		path.emplace_back(a, b);
		std::erase_if(candidates, [&](const auto& c) { return c.a == a || c.b == a || c.a == b || c.b == b; });
		ref.merge(a, b);
		for (int j = 0; j < tn.node_count(); ++j)
			if (ref.alive[j] && j != a)
				add(a, j);
	}
	require(path.size() + 1 == tn.node_count(), "random reference fixture must be connected");
	return path;
}

void test_scores_and_randomness() {
	for (int size : {3, 5, 9, 12})
		for (bool disconnected : {false, true}) {
			const auto tn = fixture(size, disconnected);
			for (double costmod : {0.1, 0.75, 1., 1.7, 4.}) {
				ct::GreedyBuilder builder{costmod, 0.};
				std::default_random_engine rand(71), other(1234);
				const auto original = rand;
				const auto path = build_path(tn, builder, rand);
				check_cold_path(tn, path, costmod);
				require(rand == original && path == build_path(tn, builder, other),
				        "zero-temperature greedy consumed randomness or depended on its seed");
			}
		}
	std::set<Path> paths;
	for (double costmod : {0.7, 1., 1.3})
		for (unsigned seed = 0; seed < 20; ++seed) {
			const auto tn = fixture(9);
			ct::GreedyBuilder builder{costmod, 1.5};
			std::default_random_engine actual(seed), expected(seed), repeat(seed);
			const auto path = build_path(tn, builder, actual);
			require(path == random_reference(tn, builder, expected) && actual == expected,
			        "random greedy differs from independently computed cached Gumbel priorities");
			require(path == build_path(tn, builder, repeat) && actual == repeat,
			        "random greedy is not reproducible");
			paths.insert(path);
		}
	require(paths.size() > 1, "positive temperature did not explore different trees");
	for (int dimension : {2, 3, 5, 7, 11, 31}) {
		ct::TensorNetwork zero_score;
		zero_score.node_indices.resize(3);
		add_bond(zero_score, 0, 1, dimension);
		add_bond(zero_score, 0, 2, 2 * dimension);
		add_bond(zero_score, 1, -1, 2 * dimension);
		for (unsigned seed = 0; seed < 100; ++seed) {
			std::default_random_engine actual(seed), expected(seed);
			const ct::GreedyBuilder builder{1., 5.};
			require(build_path(zero_score, builder, actual) == random_reference(zero_score, builder, expected),
			        "roundoff changed the random priority of an exactly zero score");
		}
	}
	ct::TensorNetwork ones;
	ones.node_indices.resize(4);
	for (int i = 0; i < 3; ++i)
		add_bond(ones, i, i + 1, 1);
	std::default_random_engine rand(1);
	const auto ones_path = build_path(ones, ct::GreedyBuilder{}, rand);
	check_cold_path(ones, ones_path, 1.);
	ct::TensorNetwork equal_scores;
	equal_scores.node_indices.resize(4);
	for (int i = 0; i < 3; ++i)
		add_bond(equal_scores, i, i + 1, 2);
	add_bond(equal_scores, 0, -1, 2);
	add_bond(equal_scores, 3, -1, 2);
	const auto ties = build_path(equal_scores, ct::GreedyBuilder{}, rand);
	require(ties == Path{{0, 1}, {2, 3}, {0, 2}}, "exact ties must retain candidate insertion order");
	check_cold_path(equal_scores, ties, 1.);
	ct::TensorNetwork scalar;
	scalar.node_indices.resize(1);
	require(build_path(scalar, ct::GreedyBuilder{}, rand).empty(), "single scalar needs no contractions");
}

void check_cost(const ct::TensorNetwork& tn, const TestTree<ct::TensorNetwork>& tree) {
	Reference ref(tn);
	for (const auto [a, b] : tree.agent.compact_tree().contractions)
		ref.merge(a, b);
	require(std::abs(ct::cost_domain::to_log(tree.agent.tree_cost()) - std::log10(ref.cost)) < 3e-7,
	        "tree cost differs from independent FLOP evaluation");
	tree.validate();
}

void test_agent_integration() {
	const auto tn = fixture(12, true);
	const ct::GreedyBuilder builder{1., 0.5};
	std::default_random_engine manual(91), batched(91);
	double best = std::numeric_limits<double>::max();
	Path best_path;
	for (int trial = 0; trial < 8; ++trial) {
		TestTree tree(tn);
		tree.agent.build_tree(ct::NonPreprocess{}, builder, manual);
		check_cost(tn, tree);
		if (tree.agent.tree_cost() < best) {
			best = tree.agent.tree_cost();
			best_path = tree.agent.compact_tree().contractions;
		}
	}
	TestTree tree(tn);
	tree.agent.set_require_connected_output(false);
	tree.agent.build_tree(ct::NonPreprocess{}, builder, batched, 8);
	require(tree.agent.tree_cost() == best && tree.agent.compact_tree().contractions == best_path && manual == batched,
	        "build_trials did not retain the best of the same individual builds");
	check_cost(tn, tree);
	std::stringstream encoded;
	tree.agent.save_tree(encoded);
	ct::Agent<> reader;
	auto saved = load_tree(reader, encoded);
	require(reader.compact_tree().contractions == best_path, "snapshot changed greedy tree");
	TestTree reloaded(tn);
	load_tree(reloaded.agent, tree.agent.compact_tree());
	check_cost(tn, reloaded);

	auto global = tree.global_window();
	const auto root = global.root;
	const auto leaves = *global.leaves;
	const std::set<ct::TreeNode*> nodes(global.internal_nodes->begin(), global.internal_nodes->end());
	operations(global).rebuild_window(builder, batched);
	require(global.root == root && *global.leaves == leaves &&
	            std::set<ct::TreeNode*>(global.internal_nodes->begin(), global.internal_nodes->end()) == nodes,
	        "greedy rebuild changed the window root, leaves or node pool");
	check_cost(tn, tree);
	std::vector<ct::TreeNode*> frontier{root->left_child};
	for (auto* leaf : leaves)
		if (leaf->is_weak_descendent_of(root->right_child))
			frontier.push_back(leaf);
	ct::TreeWindow<ct::TensorNetwork> coarse(tree, root, frontier);
	const auto frozen = frontier[0]->val;
	operations(coarse).rebuild_window(builder, batched);
	require(frontier[0]->val.flat_inds == frozen.flat_inds && frontier[0]->val.contraction_cost == frozen.contraction_cost,
	        "greedy changed a frozen effective leaf");
	check_cost(tn, tree);
	for (auto mode : {ct::PreprocessMode::bounded, ct::PreprocessMode::aggressive}) {
		TestTree preprocessed(tn);
		preprocessed.agent.build_tree(ct::Preprocess<int>{mode}, builder, batched, 3);
		check_cost(tn, preprocessed);
	}
}

void test_unit_bond_components() {
	ct::TensorNetwork tn;
	tn.node_indices.resize(3);
	add_bond(tn, 0, 1, 1);
	add_bond(tn, 0, -1, 100);
	add_bond(tn, 1, -1, 100);
	add_bond(tn, 2, -1, 2);
	std::default_random_engine rng(71);
	TestTree tree(tn);
	tree.agent.build_tree(ct::NonPreprocess{}, ct::GreedyBuilder{}, rng);
	require(std::abs(ct::cost_domain::to_log(tree.agent.tree_cost()) - std::log10(20200.)) < 1e-7,
	        "unit bond prevented smallest-first output merging");
	require(tree.is_component_separated() && tree.component_windows().size() == 3,
	        "unit bond incorrectly joined effective components");
	require(!tree.agent.is_connected(tree.tree) && !ct::connected_tensor_subnetwork(tree.tree, tree.flat_edges),
	        "unit bond incorrectly made an outer product connected");
	tree.agent.validate_connected_tree();
	check_cost(tn, tree);

	ct::TensorNetwork pair;
	pair.node_indices.resize(4);
	add_bond(pair, 0, 1, 2);
	add_bond(pair, 1, 2, 1);
	add_bond(pair, 2, 3, 3);
	TestTree separated(pair);
	separated.agent.build_tree(ct::NonPreprocess{}, ct::GreedyBuilder{}, rng);
	auto components = separated.component_windows();
	require(components.size() == 2 && separated.is_component_separated(), "unit bridge changed component boundaries");
	for (auto& component : components) {
		require(separated.agent.is_connected(component.root), "nonunit bond lost its connectivity");
		ct::ExactOptimizer exact;
		exact.randomness = 0.;
		separated.agent.optimize(component, exact, component.window_cost(), rng);
	}
	check_cost(pair, separated);
}

void test_large_logs_and_validation() {
	if constexpr (!ct::cost_domain::is_linear) {
		ct::TensorNetwork tn;
		tn.type = ct::TensorNetwork::Scale::log;
		tn.log_bond_dimensions = {1000., 1800., 2500., 800.};
		tn.node_indices = {{0}, {0, 1}, {1, 2}, {2, 3}, {3}};
		for (double temperature : {0., 0.5}) {
			TestTree tree(tn);
			std::default_random_engine rand(17);
			tree.agent.build_tree(ct::NonPreprocess{}, ct::GreedyBuilder{1., temperature}, rand);
			require(std::isfinite(tree.agent.tree_cost()) && tree.agent.tree_cost() > 2500.,
			        "greedy overflowed on log-domain tensor sizes");
			tree.validate();
		}
	}
	std::vector<std::pair<double, double>> invalid{{0., 0.}, {-1., 0.}, {1., -1.}};
#ifndef __FAST_MATH__
	invalid.emplace_back(std::numeric_limits<double>::infinity(), 0.);
	invalid.emplace_back(1., std::numeric_limits<double>::quiet_NaN());
#endif
	for (const auto [costmod, temperature] : invalid) {
		std::default_random_engine rand(0);
		bool rejected = false;
		try { build_path(fixture(3), ct::GreedyBuilder{costmod, temperature}, rand); }
		catch (const std::invalid_argument&) { rejected = true; }
		require(rejected, "invalid greedy parameter was accepted");
	}
}

} // namespace

int main() {
	try {
		test_scores_and_randomness();
		test_agent_integration();
		test_unit_bond_components();
		test_large_logs_and_validation();
		std::cout << "Greedy builder tests passed.\n";
	} catch (const std::exception& error) {
		std::cerr << "greedy builder: " << error.what() << '\n';
		return 1;
	}
}
