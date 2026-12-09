#ifndef NESTOPT_TREE_IO_HPP
#define NESTOPT_TREE_IO_HPP

#include "nestopt/tree/tree.hpp"
#include "nestopt/slice/slice.hpp"

namespace nestopt {

// Export the whole current tree, including contractions below preprocessed leaves.
// Original tensor ids are stable slots, not positions in a shrinking list.
template <typename LatType>
CompactTree Tree<LatType>::compact_tree() const {
	const auto& target = *this;
	if (!target.built)
		throw std::logic_error("compact_tree requires a built Tree");
	CompactTree result{{}, target.slices};
	if (!target.tree)
		return result;
	std::vector<int> active;
	tree::traverse(static_cast<const TreeNode*>(target.tree), [&](const TreeNode* node) {
		if (node->is_leaf()) {
			active.push_back(node->val.tensor_id);
		} else {
			const int right = active.back();
			active.pop_back();
			result.contractions.emplace_back(active.back(), right);
		}
	});
	return result;
}

// The unbuilt Tree supplies the original TN; input supplies topology and slices.
template <typename LatType>
void Tree<LatType>::load_tree(const CompactTree& compact_tree) {
	auto& target = *this;
	if (target.built || target.tree)
		throw std::logic_error("loading a contraction order requires an unbuilt Tree");
	const auto count = target.leaves.size();
	if (count == 0)
		throw std::invalid_argument("cannot load a contraction order into an empty tensor network");
	if (compact_tree.contractions.size() != (count ? count - 1 : 0))
		throw std::invalid_argument("contraction order must contain node_count - 1 contractions");
	std::vector<TreeNode*> active(count);
	for (auto* leaf : target.leaves) {
		const int id = leaf->val.tensor_id;
		if (!leaf->is_leaf() || id < 0 || static_cast<std::size_t>(id) >= count || active[id])
			throw std::invalid_argument("loading a contraction order requires the original tensor leaves");
		active[id] = leaf;
	}
	std::vector<bool> sliced(target.flat_edges.edge_weight.size(), false);
	for (const auto& slice : compact_tree.slices) {
		if (slice.edge < 0 || static_cast<std::size_t>(slice.edge) >= sliced.size() || sliced[slice.edge] ||
		    slice.log_dimension < 0. ||
		    (std::bit_cast<std::uint64_t>(slice.log_dimension) & 0x7ff0000000000000ULL) == 0x7ff0000000000000ULL)
			throw std::invalid_argument("invalid or repeated sliced bond");
		sliced[slice.edge] = true;
	}
	std::vector<std::unique_ptr<TreeNode>> nodes;
	nodes.reserve(compact_tree.contractions.size());
	try {
		for (const auto [a, b] : compact_tree.contractions) {
			if (a < 0 || b < 0 || static_cast<std::size_t>(a) >= count || static_cast<std::size_t>(b) >= count ||
			    a == b || !active[a] || !active[b])
				throw std::invalid_argument("contraction must use two distinct active tensor ids");
			auto node = std::make_unique<TreeNode>();
			node->set_children(active[a], active[b]);
			active[a] = node.get();
			active[b] = nullptr;
			nodes.push_back(std::move(node));
		}
		// Remove sliced indices before evaluating contractions, avoiding unsliced intermediates.
		target.slices = compact_tree.slices;
		for (const auto& slice : compact_tree.slices) {
			target.remove_working_edge(slice.edge);
			apply_slice(target.leaves, target.flat_edges, slice.edge);
		}
		for (auto& node : nodes)
			contract(*node, node->left_child, node->right_child, target.flat_edges);
	} catch (...) {
		for (auto* leaf : target.leaves)
			leaf->parent = nullptr;
		throw;
	}
	for (auto* node : active)
		if (node)
			target.tree = node;
	for (auto& node : nodes)
		node.release();
	target.built = true;
}

template <typename LatType>
void Tree<LatType>::fix_cost() {
	if (!built)
		throw std::logic_error("fix_cost requires a built Tree");
	if (tree)
		tree::traverse(tree, [](TreeNode* node) {
			if (node->is_leaf()) {
				node->val.contraction_cost = cost_domain::additive_zero();
				node->val.hist_max_weight = node->val.this_weight;
			} else {
				fix_node_cost(node);
			}
		});
}

template <typename LatType>
template <typename T> T Tree<LatType>::read_value(std::istream& input) {
	T value;
	if (!(input >> value))
		throw std::runtime_error("invalid or truncated tree file");
	return value;
}

template <typename LatType>
int Tree<LatType>::read_count(std::istream& input) {
	const int value = read_value<int>(input);
	if (value < 0)
		throw std::runtime_error("negative count in tree file");
	return value;
}

template <typename LatType>
void Tree<LatType>::write(std::ostream& output) const
    requires std::is_same_v<LatType, TensorNetwork> {
	if (!built)
		throw std::logic_error("write requires a built Tree");
	const auto& saved = *this;
	const auto flags = output.flags();
	const auto precision = output.precision();
	output << std::dec << std::noboolalpha << std::defaultfloat
	       << std::setprecision(std::numeric_limits<double>::max_digits10);
	const int version = saved.flat_edges.has_hyperedges ? 3 : 2;
	output << "contraction_tree_snapshot " << version << ' ' << (cost_domain::is_linear ? "LINEAR" : "LOG") << '\n';
	output << saved.flat_edges.edge_weight.size() << '\n';
	for (std::size_t i = 0; i < saved.flat_edges.edge_weight.size(); ++i) {
		output << saved.flat_edges.edge_weight[i] << ' ' << saved.flat_edges.edge_tag[i];
		if (version == 3)
			output << ' ' << saved.flat_edges.edge_degree[i];
		output << '\n';
	}
	std::vector<const TreeNode*> nodes;
	std::unordered_map<const TreeNode*, int> ids;
	if (saved.tree)
		tree::traverse(static_cast<const TreeNode*>(saved.tree), [&](const TreeNode* node) {
			ids.emplace(node, static_cast<int>(nodes.size()));
			nodes.push_back(node);
		});
	output << nodes.size() << '\n';
	for (const auto* node : nodes) {
		const auto& v = node->val;
		output << (node->left_child ? ids.at(node->left_child) : -1) << ' '
		       << (node->right_child ? ids.at(node->right_child) : -1) << ' '
		       << v.tensor_id << ' ' << v.exact_free << ' ' << v.this_weight << ' '
		       << v.this_cost << ' ' << v.hist_max_weight << ' ' << v.contraction_cost << ' '
		       << v.children_num << ' ' << v.leaf_num << ' ' << v.flat_inds.size();
		for (std::size_t j = 0; j < v.flat_inds.size(); ++j) {
			output << ' ' << v.flat_inds[j];
			if (version == 3)
				output << ' ' << v.flat_counts[j];
		}
		output << '\n';
	}
	output << saved.leaves.size();
	for (const auto* leaf : saved.leaves)
		output << ' ' << ids.at(leaf);
	output << '\n' << saved.working_lat.size() << '\n';
	for (const auto& [key, node] : saved.working_lat)
		output << key << ' ' << ids.at(node.val) << '\n';
	output << saved.working_lat.edges.size() << '\n';
	for (const auto& edge : saved.working_lat.edges) {
		output << saved.working_edge_ids_.at(&edge) << ' ' << edge.tag;
		if (version == 3)
			output << ' ' << (edge.open ? 1 : 0);
		output << ' ' << edge.size();
		for (const auto ind : edge)
			output << ' ' << ind->second.node_itr->first << ' ' << ind->first << ' ' << ind->second.val;
		output << '\n';
	}
	output << saved.slices.size() << '\n';
	for (const auto& slice : saved.slices)
		output << slice.edge << ' ' << slice.log_dimension << '\n';
	output.flags(flags);
	output.precision(precision);
	if (!output)
		throw std::runtime_error("cannot write tree file");
}

template <typename LatType>
std::unique_ptr<Tree<LatType>> Tree<LatType>::read(std::istream& input)
    requires std::is_same_v<LatType, TensorNetwork> {
	if (read_value<std::string>(input) != "contraction_tree_snapshot")
		throw std::runtime_error("unsupported tree file format");
	const int version = read_value<int>(input);
	if (version != 1 && version != 2 && version != 3)
		throw std::runtime_error("unsupported tree file format");
	if (read_value<std::string>(input) != (cost_domain::is_linear ? "LINEAR" : "LOG"))
		throw std::runtime_error("tree file cost domain differs from this build");
	auto saved = std::unique_ptr<Tree<LatType>>(new Tree<LatType>());
	const int edges = read_count(input);
	for (int i = 0; i < edges; ++i) {
		saved->flat_edges.edge_weight.push_back(read_value<double>(input));
		saved->flat_edges.edge_tag.push_back(read_value<int>(input));
		const int degree = version == 3 ? read_count(input) : 2;
		if (degree < 2)
			throw std::runtime_error("invalid edge degree in tree file");
		saved->flat_edges.edge_degree.push_back(degree);
		if (degree > 2)
			saved->flat_edges.has_hyperedges = true;
	}
	// Postorder ids permit only backward child links. Own each node until validation succeeds.
	std::vector<std::unique_ptr<TreeNode>> nodes;
	const int count = read_count(input);
	if (count == 0)
		throw std::runtime_error("tree file must contain at least one tensor");
	for (int i = 0; i < count; ++i) {
		const int left = read_value<int>(input);
		const int right = read_value<int>(input);
		auto node = std::make_unique<TreeNode>();
		auto& v = node->val;
		v.tensor_id = read_value<int>(input);
		v.exact_free = read_value<bool>(input);
		v.this_weight = read_value<double>(input);
		v.this_cost = read_value<double>(input);
		v.hist_max_weight = read_value<double>(input);
		v.contraction_cost = read_value<double>(input);
		v.children_num = read_count(input);
		v.leaf_num = read_count(input);
		const int indices = read_count(input);
		if (indices > edges)
			throw std::runtime_error("too many indices in snapshot node");
		for (int j = 0; j < indices; ++j) {
			v.flat_inds.push_back(read_value<int>(input));
			if (version == 3)
				v.flat_counts.push_back(read_value<int>(input));
		}
		if (version == 3 && !saved->flat_edges.has_hyperedges)
			v.flat_counts.clear();
		validate_boundary(*node, saved->flat_edges);
		if (left != -1 || right != -1) {
			if (left < 0 || right < 0 || left >= i || right >= i || left == right ||
			    nodes[left]->parent || nodes[right]->parent)
				throw std::runtime_error("invalid child ids in tree file");
			node->set_children(nodes[left].get(), nodes[right].get());
		}
		nodes.push_back(std::move(node));
	}
	for (int i = 0; i + 1 < count; ++i)
		if (!nodes[i]->parent)
			throw std::runtime_error("disconnected nodes in tree file");
	if (count)
		validate_tree(nodes.back().get(), saved->flat_edges);
	std::unordered_set<TreeNode*> declared_leaves;
	const int leaves = read_count(input);
	for (int i = 0; i < leaves; ++i) {
		const int id = read_count(input);
		if (id >= count || !declared_leaves.insert(nodes[id].get()).second ||
		    (version >= 2 && !nodes[id]->is_leaf()))
			throw std::runtime_error("invalid global leaves in tree file");
		saved->leaves.push_back(nodes[id].get());
	}
	if (version == 1) {
		// Version 1 stored the preprocessed frontier in Tree::leaves.
		saved->leaves.clear();
		for (const auto& node : nodes)
			if (node->is_leaf())
				saved->leaves.push_back(node.get());
		std::sort(saved->leaves.begin(), saved->leaves.end(), [](const auto* a, const auto* b) {
			return a->val.tensor_id < b->val.tensor_id;
		});
	} else {
		for (const auto& node : nodes)
			if (node->is_leaf() && !declared_leaves.contains(node.get()))
				throw std::runtime_error("missing original tensor in tree file");
	}
	// The working TN supplies the independent preprocessed frontier.
	typename Tree<LatType>::WorkingLatType working;
	std::unordered_set<TreeNode*> frontier;
	const int working_nodes = read_count(input);
	if (version == 1 && working_nodes != leaves)
		throw std::runtime_error("working TN and preprocessed frontier counts differ");
	for (int i = 0; i < working_nodes; ++i) {
		const int key = read_value<int>(input);
		const int id = read_count(input);
		if (id >= count || !frontier.insert(nodes[id].get()).second ||
		    (version == 1 && !declared_leaves.contains(nodes[id].get())) ||
		    !working.emplace(key, typename Tree<LatType>::WorkingLatType::NodeType(key, nodes[id].get())).second)
			throw std::runtime_error("invalid working node in tree file");
	}
	std::vector<TreeNode*> pending{nodes.back().get()};
	std::size_t reached = 0;
	while (!pending.empty()) {
		auto* node = pending.back();
		pending.pop_back();
		if (frontier.contains(node)) {
			++reached;
		} else if (node->is_leaf()) {
			throw std::runtime_error("incomplete preprocessed frontier in tree file");
		} else {
			pending.push_back(node->left_child);
			pending.push_back(node->right_child);
		}
	}
	if (reached != frontier.size())
		throw std::runtime_error("overlapping preprocessed leaves in tree file");
	const int working_edges = read_count(input);
	std::unordered_set<int> seen_edges;
	for (int i = 0; i < working_edges; ++i) {
		const int id = read_count(input);
		const int tag = read_value<int>(input);
		const bool open = version == 3 ? (read_count(input) != 0) : false;
		const int ends = read_count(input);
		if (id >= edges || !seen_edges.insert(id).second || ends < 1 || (version != 3 && ends > 2))
			throw std::runtime_error("invalid working edge in tree file");
		std::vector<int> keys(ends), indices(ends);
		std::vector<double> weights(ends);
		std::unordered_set<int> used_nodes;
		for (int j = 0; j < ends; ++j) {
			keys[j] = read_value<int>(input);
			indices[j] = read_value<int>(input);
			weights[j] = read_value<double>(input);
			if (!working.contains(keys[j]) || working.at(keys[j]).inds.contains(indices[j]) ||
			    !used_nodes.insert(keys[j]).second || (j > 0 && weights[j] != weights[0]))
				throw std::runtime_error("invalid working edge endpoint in tree file");
		}
		if (ends == 1) {
			working.add_ind(keys[0], indices[0], weights[0]);
			working.edges.back().open = open;
			working.edges.back().front()->second.is_open = open;
		} else if (ends == 2 && !open) {
			working.add_edge(keys[0], keys[1], indices[0], indices[1], weights[0]);
		} else {
			std::vector<std::pair<int, int>> endpoints;
			endpoints.reserve(ends);
			for (int j = 0; j < ends; ++j)
				endpoints.emplace_back(keys[j], indices[j]);
			working.add_hyperedge(endpoints, weights[0], open);
		}
		working.edges.back().tag = tag;
		saved->working_edge_ids_.emplace(&working.edges.back(), id);
	}
	const int slices = read_count(input);
	std::unordered_set<int> sliced;
	for (int i = 0; i < slices; ++i) {
		const int id = read_count(input);
		const double dimension = read_value<double>(input);
		if (id >= edges || !sliced.insert(id).second || seen_edges.contains(id) || dimension < 0.)
			throw std::runtime_error("invalid sliced edge in tree file");
		saved->slices.push_back({id, dimension});
	}
	saved->working_lat = std::move(working);
	saved->tree = count ? nodes.back().get() : nullptr;
	saved->built = true;
	for (auto& node : nodes)
		node.release();
	return saved;
}


} // namespace nestopt

#endif
