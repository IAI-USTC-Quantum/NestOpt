#include "tree_test_support.hpp"
#include "../source/search_history.hpp"
#include "nestopt/builders/common.hpp"
#include "nestopt/builders/random.hpp"
#include "nestopt/optimizers/exact.hpp"
#include "nestopt/optimizers/ordered.hpp"
#include <ref_io/reference_io.hpp>

#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>

namespace ct = nestopt;

namespace {

void require(bool condition, const char* message) {
	if (!condition)
		throw std::runtime_error(message);
}

void near(double a, double b) {
	require(std::abs(a - b) < 2e-6 * std::max(1., std::abs(b)), "numerical values disagree");
}

ct::TensorNetwork sample() {
	return {ct::TensorNetwork::Scale::linear, {2, 3, 5, 7, 1, 11}, {},
	        {{4, 1, 0}, {2, 0, 1}, {5, 3, 2}, {4, 3}, {}}};
}

ct::TensorNetwork as_log(ct::TensorNetwork tn) {
	tn.type = ct::TensorNetwork::Scale::log;
	for (const int dimension : tn.bond_dimensions)
		tn.log_bond_dimensions.push_back(std::log10(static_cast<double>(dimension)));
	tn.bond_dimensions.clear();
	return tn;
}

void check_roundtrip(const ct::TensorNetwork& tn) {
	std::stringstream io;
	io << std::scientific << std::setprecision(3);
	const auto flags = io.flags();
	io << tn;
	require(io.flags() == flags && io.precision() == 3, "writing must restore formatting");
	ct::TensorNetwork restored = sample();
	io >> restored;
	require(static_cast<bool>(io), "roundtrip read failed");
	require(restored.type == tn.type && restored.bond_dimensions == tn.bond_dimensions &&
	            restored.log_bond_dimensions == tn.log_bond_dimensions && restored.node_indices == tn.node_indices &&
	            restored.output_indices == tn.output_indices,
	        "roundtrip must preserve type, dimensions, index order and outputs");
}

void test_io() {
	check_roundtrip(sample());
	check_roundtrip(as_log(sample()));
	check_roundtrip({ct::TensorNetwork::Scale::linear, {}, {}, {{}}});
	check_roundtrip({ct::TensorNetwork::Scale::log, {}, {}, {{}}});
	const ct::TensorNetwork tn{ct::TensorNetwork::Scale::linear, {4, 8, 2}, {}, {{0, 2}, {0, 1}, {1}, {}}};
	std::ostringstream output;
	output << tn;
	require(output.str() == "linear scale\n3\n4\n8\n2\n4\n2 0 2\n2 0 1\n1 1\n0\n", "multiline layout");
	// The payload remains compatible with ref_io vector lengths and whitespace parsing.
	std::istringstream payload("3 4 8 2 4 2 0 2 2 0 1 1 1 0");
	std::vector<int> dimensions;
	std::vector<std::vector<int>> indices;
	ref_io::read_text(ref_io::read_text(payload, dimensions), indices);
	require(dimensions == tn.bond_dimensions && indices == tn.node_indices, "ref_io compatibility");
	for (const auto* text : {"", "linear scale 0 0", "log scale 0 0", "log dimension 0 0", "linear scale -1", "log scale 1 -0.1 1 1 0",
	                         "linear scale 1 0 1 1 0", "linear scale 1 2 0", "linear scale 1 2 1 1 1",
	                         "linear scale 2 2 3 1 2 0 0",
	                         "linear scale 1 2 1 -1", "linear scale 2 2", "linear scale 1 2 1 1",
	                         "linear scale 1 2 2 1 0 1 0 bad 1 0",
	                         "linear scale 1 2 2 1 0 1 0 outputs 2 0 0",
	                         "linear scale 1 2 2 1 0 1 0 outputs 1 1"}) {
		const auto original = sample();
		auto parsed = original;
		std::istringstream input(text);
		input >> parsed;
		require(input.fail(), "bad input must fail");
		require(parsed.bond_dimensions == original.bond_dimensions && parsed.node_indices == original.node_indices,
		        "failed read must preserve destination");
	}
#if !defined(__FINITE_MATH_ONLY__) || __FINITE_MATH_ONLY__ == 0
	for (double dimension : {std::numeric_limits<double>::infinity(),
	                         std::numeric_limits<double>::quiet_NaN()}) {
		auto invalid = as_log(sample());
		invalid.log_bond_dimensions[0] = dimension;
		bool rejected = false;
		try { invalid.validate(); } catch (const std::invalid_argument&) { rejected = true; }
		require(rejected, "nonfinite dimensions must fail validation");
	}
#endif
}

void test_tree_order_output() {
	const ct::CompactTree compact_tree{{{2, 0}, {3, 1}, {2, 3}}, {{12, 1.25}, {15, 2.}}};
	std::ostringstream output;
	output << std::hex << std::scientific << std::setprecision(3);
	const auto flags = output.flags();
	require(&(output << compact_tree) == &output, "CompactTree output must return the stream");
	require(output.str() == "3\n2 0\n3 1\n2 3\n2\n12 1.25\n15 2\n", "CompactTree multiline output");
	require(output.flags() == flags && output.precision() == 3, "CompactTree output must restore formatting");
	std::ostringstream empty;
	empty << ct::CompactTree{};
	require(empty.str() == "0\n0\n", "empty CompactTree output must contain both counts");
	std::ostringstream unsliced;
	unsliced << ct::CompactTree{{{0, 1}}, {}};
	require(unsliced.str() == "1\n0 1\n0\n", "unsliced CompactTree output");

	const double dimension = std::log10(7.);
	std::stringstream precise;
	precise << std::fixed << std::setprecision(2) << ct::CompactTree{{}, {{19, dimension}}};
	int pairs, slices, edge;
	double restored;
	precise >> pairs >> slices >> edge >> restored;
	require(precise && pairs == 0 && slices == 1 && edge == 19 && restored == dimension,
	        "CompactTree output must preserve full sliced dimension precision");
}

void test_tree_order_input() {
	const std::vector<std::pair<int, int>> pairs{{2, 0}, {3, 1}, {2, 3}};
	for (const auto* ending : {"", "\n", " \n\t", "\n0", "\n0\n"}) {
		ct::CompactTree parsed{{}, {{9, 1.}}};
		std::istringstream input(std::string("3\n2 0\n3 1\n2 3") + ending);
		input >> parsed;
		require(input && parsed.contractions == pairs && parsed.slices.empty(),
		        "pair-only tree must load with or without trailing whitespace");
	}
	for (const auto* text : {"0", "0\n", "0\n0\n"}) {
		ct::CompactTree parsed;
		std::istringstream input(text);
		input >> parsed;
		require(input && parsed.contractions.empty() && parsed.slices.empty(), "empty tree must load");
	}
	ct::CompactTree original{pairs, {{12, std::log10(7.)}, {15, 2.}}};
	std::stringstream file;
	file << original;
	ct::CompactTree parsed;
	file >> parsed;
	require(file && parsed.contractions == pairs && parsed.slices.size() == 2 &&
	            parsed.slices[0].edge == 12 && parsed.slices[0].log_dimension == original.slices[0].log_dimension &&
	            parsed.slices[1].edge == 15 && parsed.slices[1].log_dimension == 2., "tree roundtrip must preserve slices");
	for (const auto* text : {"", "-1", "1 0", "2 0 1", "1 0 1 -1", "1 0 1 bad", "1 0 1 1", "1 0 1 1 5"}) {
		parsed = original;
		std::istringstream input(text);
		input >> parsed;
		require(input.fail() && parsed.contractions == pairs && parsed.slices.size() == original.slices.size(),
		        "truncated pairs or declared slices must fail without changing destination");
	}
}

void check_input(const ct::TensorNetwork& tn, const ct::Tree<>& tree) {
	require(tree.leaves.size() == tn.node_count() && tree.flat_edges.edge_weight.size() == tn.bond_count(),
	        "tree counts must match input");
	for (std::size_t id = 0; id < tn.node_count(); ++id) {
		const auto* leaf = tree.leaves[id];
		auto indices = tn.node_indices[id];
		std::sort(indices.begin(), indices.end());
		require(leaf->val.tensor_id == static_cast<int>(id) && leaf->val.flat_inds == indices,
		        "tensor and bond ids must remain input array indices");
		double log_size = 0.;
		for (const int bond : indices) {
			const double log_d = tn.type == ct::TensorNetwork::Scale::linear ?
			                         std::log10(static_cast<double>(tn.bond_dimensions[bond])) : tn.log_bond_dimensions[bond];
			log_size += log_d;
			near(ct::cost_domain::weight_score_to_log(tree.flat_edges.edge_weight[bond]), log_d);
			near(tree.working_lat.at(static_cast<int>(id)).inds.at(bond).val, tree.flat_edges.edge_weight[bond]);
		}
		near(ct::cost_domain::weight_score_to_log(leaf->val.this_weight), log_size);
	}
	tree.validate();
}

ct::NodeValue reconstruct(const ct::TreeNode* node, const ct::FlatEdges& edges) {
	if (node->is_leaf()) {
		near(node->val.contraction_cost, ct::cost_domain::additive_zero());
		near(node->val.hist_max_weight, node->val.this_weight);
		return node->val;
	}
	const auto expected = ct::contract_value(reconstruct(node->left_child, edges),
	                                         reconstruct(node->right_child, edges), edges);
	require(node->val.flat_inds == expected.flat_inds, "tree indices disagree with contractions");
	near(node->val.this_weight, expected.this_weight);
	near(node->val.this_cost, expected.this_cost);
	near(node->val.contraction_cost, expected.contraction_cost);
	near(node->val.hist_max_weight, expected.hist_max_weight);
	return expected;
}

void check_structure(const ct::Agent<>& agent, std::vector<ct::TreeNode*> tensors) {
	const auto count = tensors.size();
	const auto state = agent.state();
	const auto* view = agent.view();
	const auto structure = agent.compact_tree();
	require(structure.contractions.size() == (count ? count - 1 : 0), "export must include all original tensors");
	require(structure.slices.size() == agent.tree().slices.size(), "export must include all slices");
	for (std::size_t i = 0; i < structure.slices.size(); ++i) {
		require(structure.slices[i].edge == agent.tree().slices[i].edge &&
		            structure.slices[i].log_dimension == agent.tree().slices[i].log_dimension,
		        "export must preserve sliced bond ids and original log dimensions");
	}
	for (const auto [a, b] : structure.contractions) {
		require(a >= 0 && b >= 0 && a != b && static_cast<std::size_t>(a) < count &&
		            static_cast<std::size_t>(b) < count && tensors[a] && tensors[b], "export uses active original ids");
		auto* parent = tensors[a]->parent;
		require(parent && parent == tensors[b]->parent && parent->left_child == tensors[a] &&
		            parent->right_child == tensors[b], "export must reconstruct the exact tree topology");
		tensors[a] = parent;
		tensors[b] = nullptr;
	}
	int remaining = 0;
	for (auto* tensor : tensors) {
		if (tensor) {
			++remaining;
			require(tensor == agent.tree().tree, "last contraction must produce the whole tree");
		}
	}
	require(remaining == (count ? 1 : 0), "exactly one tensor must remain for a nonempty network");
	require(agent.state() == state && agent.view() == view, "export must not switch Agent state or view");
}

void same_structure(const ct::CompactTree& a, const ct::CompactTree& b) {
	require(a.contractions == b.contractions && a.slices.size() == b.slices.size(), "loaded structure differs");
	for (std::size_t i = 0; i < a.slices.size(); ++i)
		require(a.slices[i].edge == b.slices[i].edge && a.slices[i].log_dimension == b.slices[i].log_dimension,
		        "loaded slice history differs");
}

void test_tree_order_load(const ct::TensorNetwork& tn, bool preprocess) {
	TestTree source(tn);
	std::default_random_engine rand(41);
	if (preprocess)
		source.agent.build_tree(ct::Preprocess<int>{}, ct::RandomBuilder{}, rand);
	else
		source.agent.build_tree(ct::NonPreprocess{}, ct::RandomBuilder{}, rand);
	for (int sliced = 0; sliced < 3; ++sliced) {
		if (sliced)
			source.agent.slice();
		const auto compact_tree = source.agent.compact_tree();
		TestTree loaded(tn);
		const auto original_leaves = loaded.leaves;
		load_tree(loaded.agent, compact_tree);
		require(loaded.built && &loaded.agent.tree() == &loaded && loaded.leaves == original_leaves &&
		            loaded.agent.state() == ct::Agent<>::State::idle, "load must build the bound Tree with original leaves");
		same_structure(compact_tree, loaded.agent.compact_tree());
		near(loaded.agent.tree_cost(), source.agent.tree_cost());
		near(loaded.agent.tree_memory(), source.agent.tree_memory());
		reconstruct(loaded.tree, loaded.flat_edges);
		std::ostringstream diagnosis;
		require(loaded.working_lat.consistency(diagnosis), "load must preserve working TN consistency");
		for (const auto& slice : compact_tree.slices) {
			require(loaded.flat_edges.edge_weight[slice.edge] == ct::cost_domain::weight_identity(), "loaded slice weight");
			for (const auto* node : ct::slice_nodes(loaded.tree))
				require(!ct::contains_edge(node, slice.edge), "loaded slice must be removed from all indices");
		}
		auto global = loaded.global_window();
		ct::ExactOptimizer exact;
		exact.connected = false;
		loaded.agent.set_require_connected_output(false);
		operations(global).optimize(global, exact, window_cost(global), rand);
		operations(global).fix_cost();
		reconstruct(loaded.tree, loaded.flat_edges);
	}
}

void test_tree_order_load_limits() {
	bool empty_rejected = false;
	try { ct::Tree<> tree(ct::TensorNetwork{}); }
	catch (const std::invalid_argument&) { empty_rejected = true; }
	require(empty_rejected, "empty TN cannot be used for tree loading");
	for (int size : {1, 4}) {
		ct::TensorNetwork tn;
		tn.node_indices.resize(size);
		TestTree tree(tn);
		ct::CompactTree compact_tree;
		if (size == 4)
			compact_tree.contractions = {{2, 0}, {3, 1}, {2, 3}};
		load_tree(tree.agent, compact_tree);
		require(tree.built, "nonempty trees, including a scalar singleton, must build");
		same_structure(compact_tree, tree.agent.compact_tree());
		if (tree.tree)
			reconstruct(tree.tree, tree.flat_edges);
	}
	for (const auto& compact_tree : std::vector<ct::CompactTree>{
	         {{{0, 1}}, {}}, {{{0, 1}, {0, 1}, {0, 3}}, {}}, {{{0, 1}, {2, 3}, {0, 4}}, {}},
	         {{{0, 1}, {2, 3}, {0, 0}}, {}}, {{{0, 1}, {2, 3}, {0, 2}}, {{0, 1.}}}}) {
		ct::TensorNetwork tn;
		tn.node_indices.resize(4);
		TestTree tree(tn);
		bool failed = false;
		try { load_tree(tree.agent, compact_tree); } catch (const std::invalid_argument&) { failed = true; }
		require(failed && !tree.built && !tree.tree && tree.agent.state() == ct::Agent<>::State::idle,
		        "invalid topology or slice must fail before installing a tree");
		for (const auto* leaf : tree.leaves)
			require(!leaf->parent, "failed load must detach original leaves");
		load_tree(tree.agent, ct::CompactTree{{{2, 0}, {3, 1}, {2, 3}}, {}});
		require(tree.built, "valid load after invalid input must work");
	}
}

void check_tree_copy(const TestTree<ct::TensorNetwork>& source) {
	const auto saved = source.agent.duplicate_tree();
	ct::Agent copy_agent;
	copy_agent.work_on(*saved);
	same_structure(source.agent.compact_tree(), copy_agent.compact_tree());
	require(&copy_agent.tree() != &source, "duplicate is a new Tree with its own Agent binding");
	if (source.tree)
		require(saved->tree != source.tree && saved->tree->val.contraction_cost == source.tree->val.contraction_cost,
		        "duplicate owns independent nodes and copies caches without repair");
	std::stringstream file;
	source.agent.save_tree(file);
	std::ostringstream copied_file;
	saved->write(copied_file);
	require(file.str() == copied_file.str(), "direct tree I/O and writing a duplicate must agree");
	const auto from_file = ct::Tree<>::read(file);
	std::ostringstream written_again;
	from_file->write(written_again);
	require(file.str() == written_again.str(), "tree file must preserve all saved data");
	const auto structure = source.agent.compact_tree();
	// Load creates its own Tree and binds it; no original TN or placeholder Tree is needed.
	std::unique_ptr<ct::Tree<>> loaded_tree;
	ct::Agent loaded_agent;
	loaded_tree = load_tree(loaded_agent, *from_file);
	auto& loaded = *loaded_tree;
	require(loaded.built && &loaded_agent.tree() == &loaded && loaded_agent.state() == ct::Agent<>::State::idle,
	        "load must create a built Tree, bind it and return to idle");
	same_structure(structure, loaded_agent.compact_tree());
	require(loaded.leaves.size() == source.leaves.size(), "tree copy must preserve original tensor leaves");
	require(loaded.flat_edges.edge_weight == source.flat_edges.edge_weight &&
	            loaded.flat_edges.edge_tag == source.flat_edges.edge_tag, "tree copy must copy the complete flat edge table");
	loaded.validate();
	std::ostringstream diagnosis;
	require(loaded.working_lat.consistency(diagnosis), "loaded working TN must remain consistent");
	const auto original = ct::slice_nodes(source.tree);
	const auto restored = ct::slice_nodes(loaded.tree);
	require(original.size() == restored.size(), "loaded tree node count differs");
	std::unordered_map<const ct::TreeNode*, ct::TreeNode*> copies;
	std::vector<ct::TreeNode*> leaves((original.size() + 1) / 2);
	for (std::size_t i = 0; i < original.size(); ++i) {
		require(original[i] != restored[i], "duplicated nodes must be independently owned");
		copies.emplace(original[i], restored[i]);
		const auto& a = original[i]->val;
		const auto& b = restored[i]->val;
		require(a.tensor_id == b.tensor_id && a.flat_inds == b.flat_inds && a.children_num == b.children_num &&
		            a.leaf_num == b.leaf_num && a.exact_free == b.exact_free && a.this_weight == b.this_weight &&
		            a.this_cost == b.this_cost, "tree load must preserve local values and counts");
		if (restored[i]->is_leaf())
			leaves[b.tensor_id] = restored[i];
	}
	for (std::size_t i = 0; i < source.leaves.size(); ++i)
		require(loaded.leaves[i] == copies.at(source.leaves[i]), "tree copy must preserve global leaves and their order");
	check_structure(loaded_agent, leaves);
	require(loaded.working_lat.size() == source.working_lat.size(), "working TN node count differs");
	for (const auto& [id, node] : loaded.working_lat) {
		const auto& old = source.working_lat.at(id);
		require(node.val == copies.at(old.val) && node.inds.size() == old.inds.size(), "working TN must point to copied nodes");
		for (const auto& [key, ind] : node.inds) {
			const auto& old_ind = old.inds.at(key);
			require(ind.val == old_ind.val && ind.edge_size() == old_ind.edge_size(), "working TN bond changed");
			if (ind.edge_size() == 2)
				require(ind.nb_key() == old_ind.nb_key() && ind.nb_edgekey() == old_ind.nb_edgekey(), "working TN endpoints changed");
		}
	}
	if (!loaded.tree)
		return;
	reconstruct(loaded.tree, loaded.flat_edges);
	auto global = loaded.preprocessed_window();
	std::default_random_engine rand(19);
	ct::ExactOptimizer exact;
	exact.connected = false;
	loaded_agent.set_require_connected_output(false);
	loaded_agent.optimize(global, exact, window_cost(global), rand);
	TestOptimizer repair{[](ct::Agent<>& current) { current.fix_cost(); }};
	loaded_agent.optimize(global, repair, window_cost(global), rand);
	check_structure(loaded_agent, leaves);
	reconstruct(loaded.tree, loaded.flat_edges);
	if (std::any_of(loaded.flat_edges.edge_weight.begin(), loaded.flat_edges.edge_weight.end(),
	                [](double weight) { return weight > ct::cost_domain::weight_identity(); })) {
		const auto next = loaded_agent.slice();
		for (const auto& prior : structure.slices)
			require(prior.edge != next.edge, "loaded slice must not be selected a second time");
		check_structure(loaded_agent, leaves);
		reconstruct(loaded.tree, loaded.flat_edges);
	}
}

void test_tree_input_errors() {
	const std::string header = std::string("contraction_tree_snapshot 1 ") +
	                           (ct::cost_domain::is_linear ? "LINEAR\n" : "LOG\n");
	for (const auto& text : {std::string{}, std::string("invalid 1 LINEAR"),
	                         std::string("contraction_tree_snapshot 2 LINEAR"),
	                         std::string("contraction_tree_snapshot 1 ") + (ct::cost_domain::is_linear ? "LOG" : "LINEAR"),
	                         header + "-1", header + "0\n1\n0 0", header + "0 0 1 0",
	                         header + "0\n0\n0\n0\n0\n0\n"}) {
		bool failed = false;
		std::istringstream input(text);
		try { ct::Tree<>::read(input); } catch (const std::exception&) { failed = true; }
		require(failed, "malformed or incompatible tree copy must fail");
	}
	TestTree tree(sample());
	std::default_random_engine rand(4);
	tree.agent.build_tree(ct::NonPreprocess{}, ct::RandomBuilder{}, rand);
	std::ostringstream output;
	tree.agent.save_tree(output);
	const auto text = output.str();
	// Every truncation at a line boundary must fail without taking ownership twice.
	for (std::size_t i = 0; i + 1 < text.size(); ++i) {
		if (text[i] != '\n')
			continue;
		bool failed = false;
		std::unique_ptr<ct::Tree<>> recovered;
		ct::Agent loader;
		std::istringstream input(text.substr(0, i));
		try { recovered = load_tree(loader, input); } catch (const std::exception&) { failed = true; }
		require(failed && loader.state() == ct::Agent<>::State::idle,
		        "truncated input must fail and restore idle state");
		failed = false;
		try { loader.tree(); } catch (const std::logic_error&) { failed = true; }
		require(failed, "failed loading must leave the Agent unbound");
		std::istringstream complete(text);
		recovered = load_tree(loader, complete);
		require(recovered->built && &loader.tree() == recovered.get(), "valid stream load must bind the generated Tree");
	}
}

void test_loaded_tree_lifetime() {
	TestTree source(sample());
	std::default_random_engine rand(4);
	source.agent.build_tree(ct::Preprocess<int>{}, ct::RandomBuilder{}, rand);
	ct::Agent loader;
	for (const bool from_file : {false, true}) {
		std::stringstream input;
		source.agent.save_tree(input);
		{
			auto loaded = from_file ? load_tree(loader, input) : load_tree(loader, source);
			require(loader.has_tree() && &loader.tree() == loaded.get(), "load must bind the Agent");
			require(loaded->global_window().leaves->size() == source.leaves.size(),
			        "load must preserve the original tensor frontier");
			require(loaded->preprocessed_window().leaves->size() == source.working_lat.size(),
			        "load must preserve the preprocessed frontier");
		}
		require(!loader.has_tree(), "destroying a loaded Tree must detach its surviving Agent");
	}
	ct::Tree replacement(sample());
	loader.work_on(replacement);
	require(loader.has_tree() && &loader.tree() == &replacement, "detached Agent can bind another Tree");
}

void test_v1_preprocessed_tree() {
	const double log_dimension = std::log10(2.);
	const double weight = ct::cost_domain::weight_from_log(log_dimension);
	const double zero = ct::cost_domain::additive_zero();
	const double cost = ct::cost_domain::cost_from_log(log_dimension);
	std::stringstream input;
	input << std::setprecision(std::numeric_limits<double>::max_digits10)
	      << "contraction_tree_snapshot 1 " << (ct::cost_domain::is_linear ? "LINEAR\n" : "LOG\n")
	      << "1\n" << weight << " 0\n3\n";
	for (int id = 0; id < 2; ++id)
		input << "-1 -1 " << id << " 0 " << weight << ' ' << zero << ' ' << weight << ' ' << zero
		      << " 1 1 1 0\n";
	input << "0 1 -1 0 " << ct::cost_domain::weight_identity() << ' ' << cost << ' ' << weight
	      << ' ' << cost << " 2 2 0\n1 2\n1\n0 2\n0\n0\n";
	ct::Agent loader;
	auto loaded = load_tree(loader, input);
	require(loaded->leaves.size() == 2 && loaded->leaves[0]->val.tensor_id == 0 &&
	            loaded->leaves[1]->val.tensor_id == 1, "v1 load must recover original tensor leaves");
	require(loaded->global_window().internal_nodes->size() == 1,
	        "global window must include the preprocessed contraction");
	auto preprocessed = loaded->preprocessed_window();
	require(preprocessed.leaves->size() == 1 && preprocessed.leaves->front() == loaded->tree &&
	            preprocessed.internal_nodes->empty(), "v1 load must retain the preprocessed frontier");
	std::stringstream output;
	loader.save_tree(output);
	const auto restored = ct::Tree<>::read(output);
	require(restored->leaves.size() == 2 && restored->working_lat.size() == 1,
	        "writing v2 after v1 load must preserve both frontiers");
}

void test_structure() {
	ct::Agent unbound;
	bool failed = false;
	try { unbound.compact_tree(); } catch (const std::logic_error&) { failed = true; }
	require(failed, "export requires a bound Tree");
	failed = false;
	try { unbound.duplicate_tree(); } catch (const std::logic_error&) { failed = true; }
	require(failed, "duplicate requires a bound Tree");
	std::ostringstream output;
	failed = false;
	try { unbound.save_tree(output); } catch (const std::logic_error&) { failed = true; }
	require(failed && output.str().empty(), "saving requires a bound Tree");
	std::default_random_engine rand(7);
	for (int size : {1}) {
		ct::TensorNetwork tn;
		tn.node_indices.resize(size);
		TestTree tree(tn);
		failed = false;
		try { tree.agent.compact_tree(); } catch (const std::logic_error&) { failed = true; }
		require(failed, "export requires a built Tree");
		failed = false;
		try { tree.agent.duplicate_tree(); } catch (const std::logic_error&) { failed = true; }
		require(failed, "duplicate requires a built Tree");
		failed = false;
		try { tree.agent.save_tree(output); } catch (const std::logic_error&) { failed = true; }
		require(failed && output.str().empty(), "saving an unbuilt Tree must fail before writing");
		tree.agent.build_tree(ct::NonPreprocess{}, ct::RandomBuilder{}, rand);
		check_structure(tree.agent, tree.leaves);
		check_tree_copy(tree);
		if (tree.tree) {
			tree.tree->val.contraction_cost = 123.;
			tree.tree->val.hist_max_weight = 456.;
		}
		const auto saved = tree.agent.duplicate_tree();
		tree.clear();
		std::unique_ptr<ct::Tree<>> loaded;
		ct::Agent loader;
		loaded = load_tree(loader, *saved);
		require(loaded->built && &loader.tree() == loaded.get(), "tree load must create and bind a new Tree");
		if (loaded->tree)
			reconstruct(loaded->tree, loaded->flat_edges);
	}
	ct::TensorNetwork tn;
	tn.node_indices.resize(4);
	TestTree tree(tn);
	tree.agent.set_require_connected_output(false);
	auto* left = ct::contract(tree.leaves[2], tree.leaves[0], tree.flat_edges);
	auto* right = ct::contract(tree.leaves[3], tree.leaves[1], tree.flat_edges);
	tree.tree = ct::contract(left, right, tree.flat_edges);
	tree.built = true;
	const std::vector<std::pair<int, int>> expected{{2, 0}, {3, 1}, {2, 3}};
	// Export depends on topology and tensor ids, not any aggregate or scratch counts.
	tree.tree->val.children_num = 0;
	tree.tree->val.leaf_num = 999;
	tree.tree->val.contraction_cost = 123.;
	tree.tree->val.hist_max_weight = 456.;
	require(tree.agent.compact_tree().contractions == expected, "pairs must keep the left operand's id");
	check_structure(tree.agent, tree.leaves);
	require(tree.tree->val.children_num == 0 && tree.tree->val.leaf_num == 999 &&
	            tree.tree->val.contraction_cost == 123. && tree.tree->val.hist_max_weight == 456.,
	        "export must not repair or modify caches");
	auto coarse = ct::TreeWindow(tree, tree.tree, {left, right});
	TestOptimizer query{[&](ct::Agent<>& agent) {
		require(agent.view() == &coarse, "test must run inside a coarse window");
		require(agent.compact_tree().contractions == expected, "export is the whole tree, not the current window");
	}};
	tree.agent.optimize(coarse, query, window_cost(coarse), rand);
	const auto saved = tree.agent.duplicate_tree();
	tree.tree->val.contraction_cost = 789.;
	std::unique_ptr<ct::Tree<>> loaded;
	ct::Agent loader;
	loaded = load_tree(loader, *saved);
	reconstruct(loaded->tree, loaded->flat_edges);
	require(loader.compact_tree().contractions == expected, "repair must not change topology");
	require(tree.tree->val.contraction_cost == 789., "loading must not replace an existing Tree");
}

void test_tree_copy(const ct::TensorNetwork& tn, bool preprocess) {
	TestTree target(tn);
	auto& agent = target.agent;
	agent.set_require_connected_output(false);
	std::default_random_engine rand(41);
	if (preprocess)
		agent.build_tree(ct::Preprocess<int>{}, ct::RandomBuilder{}, rand);
	else
		agent.build_tree(ct::NonPreprocess{}, ct::RandomBuilder{}, rand);
	const auto saved = agent.duplicate_tree();
	const auto structure = agent.compact_tree();
	const auto edge_weights = target.flat_edges.edge_weight;
	const auto leaf_count = target.leaves.size();
	const auto cost = agent.tree_cost();
	const auto memory = agent.tree_memory();
	check_tree_copy(target);
	// Every count is one: repair must still descend below the global frontier.
	for (auto* node : ct::slice_nodes(target.tree)) {
		node->val.contraction_cost = 123.;
		node->val.hist_max_weight = ct::cost_domain::weight_from_log(2.);
		node->val.leaf_num = 1;
	}
	const auto stale = agent.duplicate_tree();
	check_tree_copy(target);
	require(agent.tree_cost() == 123. && target.tree->val.hist_max_weight == ct::cost_domain::weight_from_log(2.),
	        "save must leave stale caches untouched");
	near(agent.tree_memory(), 100.);
	std::unique_ptr<ct::Tree<>> repaired;
	ct::Agent repaired_agent;
	repaired = load_tree(repaired_agent, *stale);
	near(repaired_agent.tree_cost(), cost);
	near(repaired_agent.tree_memory(), memory);
	for (auto* node : ct::slice_nodes(repaired->tree))
		require(node->val.leaf_num == 1, "load repair must not modify scratch counts");
	reconstruct(repaired->tree, repaired->flat_edges);
	require(agent.tree_cost() == 123. && target.tree->val.hist_max_weight == ct::cost_domain::weight_from_log(2.),
	        "loading a copy must not change the original Tree");
	near(agent.tree_memory(), 100.);
	bool failed = false;
	try { auto loaded = load_tree(agent, *saved); } catch (const std::logic_error&) { failed = true; }
	require(failed && &agent.tree() == &target && agent.state() == ct::Agent<>::State::idle,
	        "load must reject an already bound Agent without modifying its Tree");
	std::stringstream bound_input;
	saved->write(bound_input);
	failed = false;
	try { auto loaded = load_tree(agent, bound_input); } catch (const std::logic_error&) { failed = true; }
	require(failed && bound_input.tellg() == std::streampos(0), "bound Agent must reject load before reading input");
	{
		auto global = target.preprocessed_window();
		TestOptimizer query{[&](ct::Agent<>& current) {
			const auto in_optimizer = current.duplicate_tree();
			check_tree_copy(target);
			failed = false;
			try { auto loaded = load_tree(current, *in_optimizer); } catch (const std::logic_error&) { failed = true; }
			require(failed && current.state() == ct::Agent<>::State::optimize && current.view() == &global,
			        "duplicate is allowed during optimize, load is not");
			std::stringstream input;
			current.save_tree(input);
			failed = false;
			try { auto loaded = load_tree(current, input); } catch (const std::logic_error&) { failed = true; }
			require(failed && input.tellg() == std::streampos(0) &&
			            current.state() == ct::Agent<>::State::optimize && current.view() == &global,
			        "stream load must require idle before reading any input");
			current.rebuild_window(ct::RandomBuilder{}, rand);
		}};
		agent.optimize(global, query, window_cost(global), rand);
	}
	const auto first_slice = agent.slice();
	const auto sliced = agent.duplicate_tree();
	const auto sliced_structure = agent.compact_tree();
	const auto sliced_cost = agent.tree_cost();
	agent.slice();
	// Independently load unsliced and sliced trees; the source and its Agent are unchanged.
	const auto current_structure = agent.compact_tree();
	for (int repeat = 0; repeat < 2; ++repeat) {
		std::unique_ptr<ct::Tree<>> loaded;
		ct::Agent loader;
		loaded = load_tree(loader, *saved);
		require(&loader.tree() == loaded.get() && loaded->built && loader.state() == ct::Agent<>::State::idle && !loader.view(),
		        "load must bind the new Tree and leave it built");
		same_structure(structure, loader.compact_tree());
		require(loaded->leaves.size() == leaf_count && loaded->flat_edges.edge_weight == edge_weights &&
		            loader.tree_cost() == cost && loader.tree_memory() == memory, "tree copy must restore state before slicing");
		std::unique_ptr<ct::Tree<>> loaded_slice;
		ct::Agent slice_agent;
		loaded_slice = load_tree(slice_agent, *sliced);
		same_structure(sliced_structure, slice_agent.compact_tree());
		require(slice_agent.tree_cost() == sliced_cost, "sliced tree copy must restore the cost cache");
		require(slice_agent.slice().edge != first_slice.edge, "restored slice must not be selected again");
		same_structure(current_structure, agent.compact_tree());
	}
	auto copied = saved->duplicate();
	copied = sliced->duplicate();
	auto moved = std::move(copied);
	target.clear();
	std::unique_ptr<ct::Tree<>> loaded;
	ct::Agent loader;
	loaded = load_tree(loader, *moved);
	same_structure(sliced_structure, loader.compact_tree());
	require(!copied, "moving ownership must not move the Tree object");
	ct::Tree unbuilt(tn);
	std::unique_ptr<ct::Tree<>> retried;
	ct::Agent retry;
	failed = false;
	try { retried = load_tree(retry, unbuilt); } catch (const std::logic_error&) { failed = true; }
	require(failed && !retried && retry.state() == ct::Agent<>::State::idle, "failed load must leave the Agent idle and unbound");
	retried = load_tree(retry, *saved);
	same_structure(structure, retry.compact_tree());
}

void test_operations(const ct::TensorNetwork& tn, bool preprocess) {
	TestTree tree(tn);
	check_input(tn, tree);
	const auto original_leaves = tree.leaves;
	auto& agent = tree.agent;
	std::default_random_engine rand(4);
	if (preprocess)
		agent.build_tree(ct::Preprocess<int>{}, ct::RandomBuilder{}, rand);
	else
		agent.build_tree(ct::NonPreprocess{}, ct::RandomBuilder{}, rand);
	check_structure(agent, original_leaves);
	check_tree_copy(tree);
	auto global = tree.preprocessed_window();
	const auto saved = agent.back_up(global);
	const auto built_structure = agent.compact_tree();
	ct::ExactOptimizer exact;
	exact.connected = false;
	exact.randomness = 0.;
	agent.set_require_connected_output(false);
	operations(global).optimize(global, exact, window_cost(global), rand);
	check_structure(agent, original_leaves);
	operations(global).fix_cost();
	check_tree_copy(tree);
	ct::OrderedOptimizer ordered;
	ordered.connected = false;
	operations(global).optimize(global, ordered, window_cost(global), rand);
	check_structure(agent, original_leaves);
	operations(global).fix_cost();
	check_tree_copy(tree);
	reconstruct(tree.tree, tree.flat_edges);
	agent.restore(global, saved);
	require(agent.compact_tree().contractions == built_structure.contractions, "restore must restore the exported topology");
	check_structure(agent, original_leaves);
	const auto slice = agent.slice();
	require(agent.compact_tree().contractions == built_structure.contractions, "slice must preserve the exported topology");
	require(built_structure.slices.empty(), "later slices must not modify a previously exported structure");
	check_structure(agent, original_leaves);
	const double log_d = tn.type == ct::TensorNetwork::Scale::linear ?
	                         std::log10(static_cast<double>(tn.bond_dimensions[slice.edge])) : tn.log_bond_dimensions[slice.edge];
	near(slice.log_dimension, log_d);
	const auto exported = agent.compact_tree();
	require(exported.slices.back().edge == slice.edge, "exported slice must use input bond id");
	near(exported.slices.back().log_dimension, log_d);
	for (const auto& [id, node] : tree.working_lat)
		require(!node.inds.contains(slice.edge), "sliced input id must disappear from working network");
	tree.validate();
	reconstruct(tree.tree, tree.flat_edges);
	check_tree_copy(tree);
	agent.slice();
	check_tree_copy(tree);
}

void test_preprocess_roundoff() {
	for (const double excess : {-1e-4, 0., 1e-14, 1e-8, 1e-6, 0.30103}) {
		ct::TensorNetwork tn{ct::TensorNetwork::Scale::log, {}, std::vector<double>(7, 0.30103),
		                     {{0, 1, 2, 3}, {0, 1, 4, 5, 6}}};
		// Two shared indices exactly offset the rank-4 tensor, apart from this perturbation.
		tn.log_bond_dimensions[2] += excess;
		TestTree tree(tn);
		std::default_random_engine rand(1);
		tree.agent.build_tree(ct::Preprocess<int>{}, ct::RandomBuilder{}, rand);
		const std::size_t expected = excess <= 1e-8 ? 1 : 2;
		require(tree.working_lat.size() == expected,
		        "preprocess must tolerate roundoff but reject genuine tensor-size growth");
		tree.validate();
		reconstruct(tree.tree, tree.flat_edges);
	}
}

void test_datasets(const std::filesystem::path& directory) {
	std::size_t count = 0;
	for (const auto& entry : std::filesystem::directory_iterator(directory)) {
		if (entry.path().extension() != ".txt")
			continue;
		std::ifstream input(entry.path());
		ct::TensorNetwork tn;
		if (!(input >> tn))
			throw std::runtime_error("cannot read dataset: " + entry.path().string());
		check_roundtrip(tn);
		ct::Tree tree(tn);
		check_input(tn, tree);
		if (entry.path().filename().string().starts_with("sycamore53_"))
			require(ct::disconnect(tree.working_lat).size() == 1,
			        "Sycamore datasets must exclude the disconnected disabled-qubit initializer");
		if (entry.path().filename() == "zuchongzhi83_12.txt") {
			ct::Agent<> agent;
			agent.work_on(tree);
			std::default_random_engine rand(1);
			agent.build_tree(ct::Preprocess<int>{}, ct::RandomBuilder{}, rand);
			require(tree.working_lat.size() == 292, "Zuchongzhi preprocessing must retain equal-size merges");
			tree.validate();
			reconstruct(tree.tree, tree.flat_edges);
		}
		++count;
	}
	require(count == 38, "expected all 38 migrated networks");
	std::cout << "Validated " << count << " datasets, including working-network and flat-edge ids.\n";
}

std::pair<double, double> read_curve_cost_memory(const char* path, bool last) {
	if (last) {
		auto best_path = std::filesystem::path(path);
		best_path.replace_extension(".best.tsv");
		std::ifstream best_input(best_path);
		if (best_input) {
			const auto best = example::history::read_best(best_input);
			return {example::history::single(best.cost), example::history::single(best.weight)};
		}
	}
	std::ifstream input(path);
	std::string header;
	std::string row;
	require(static_cast<bool>(std::getline(input, header)), "missing curve header");
	require(static_cast<bool>(std::getline(input, row)), "missing curve data");
	if (last) {
		std::string next;
		while (std::getline(input, next))
			if (!next.empty())
				row = std::move(next);
	}
	std::replace(row.begin(), row.end(), ',', ' ');
	std::istringstream names(header);
	std::istringstream values(row);
	double cost = 0., memory = 0.;
	std::optional<double> best_cost, best_memory;
	bool has_cost = false, has_memory = false;
	std::string name;
	while (std::getline(names, name, ',')) {
		double value;
		require(static_cast<bool>(values >> value), "invalid curve row");
		if (name == "cost_log10") {
			cost = value;
			has_cost = true;
		} else if (name == "weight_log10") {
			memory = value;
			has_memory = true;
		} else if (name == "best_cost_log10") {
			best_cost = value;
		} else if (name == "best_weight_log10") {
			best_memory = value;
		}
	}
	require(has_cost && has_memory, "curve must contain cost and memory");
	if (last && best_cost && best_memory)
		return {*best_cost, *best_memory};
	return {cost, memory};
}

void check_resumed_curve(const char* before, const char* after) {
	const auto [final_cost, final_memory] = read_curve_cost_memory(before, true);
	const auto [loaded_cost, loaded_memory] = read_curve_cost_memory(after, false);
	// Memory is converted to element count and back to log10 for output.
	const auto equal = [](double a, double b) {
		return std::abs(a - b) <= 1e-12 * std::max(1., std::abs(a));
	};
	require(equal(final_cost, loaded_cost) && equal(final_memory, loaded_memory),
	        "resume did not start from saved cost/memory");
}

} // namespace

int main(int argc, char** argv) {
	try {
		if (argc == 4 && std::string(argv[1]) == "--check-float32") {
			require(example::history::single(std::stod(argv[2])) == example::history::single(std::stod(argv[3])),
			        "values differ at float32 precision");
			return 0;
		}
		if (argc == 4 && std::string(argv[1]) == "--check-resume") {
			check_resumed_curve(argv[2], argv[3]);
			return 0;
		}
		test_io();
		test_tree_order_output();
		test_tree_order_input();
		test_tree_order_load_limits();
		test_tree_input_errors();
		test_loaded_tree_lifetime();
		test_v1_preprocessed_tree();
		test_structure();
		test_preprocess_roundoff();
		for (const auto& tn : {sample(), as_log(sample())})
			for (const bool preprocess : {false, true}) {
				test_operations(tn, preprocess);
				test_tree_copy(tn, preprocess);
				test_tree_order_load(tn, preprocess);
			}
		if (argc == 2)
			test_datasets(argv[1]);
		std::cout << "TensorNetwork tests passed.\n";
	} catch (const std::exception& error) {
		std::cerr << "tensor_network: " << error.what() << '\n';
		return 1;
	}
}
