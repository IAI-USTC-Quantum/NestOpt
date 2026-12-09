#ifndef NESTOPT_TREE_HPP
#define NESTOPT_TREE_HPP

#include "nestopt/tree/node.hpp"
#include "nestopt/tree/contract.hpp"
#include "nestopt/network/tensor_network.hpp"
#include <net/network.hpp>

#include <algorithm>
#include <array>
#include <cstddef>
#include <iomanip>
#include <istream>
#include <string>
#include <limits>
#include <memory>
#include <ostream>
#include <stdexcept>
#include <type_traits>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace nestopt {

template <typename LatType> struct TreeWindow;
template <typename LatType> class Agent;

struct Slice {
	int edge;
	double log_dimension;
};

struct CompactTree {
	// Each pair (a, b) contracts active tensor b into a; the result keeps id a.
	std::vector<std::pair<int, int>> contractions;
	std::vector<Slice> slices;
};

struct PreprocessingSummary {
	std::size_t contractions = 0;
	double total_cost = cost_domain::additive_zero();
};

// Pair count and one pair per line, then slice count and one (id, log10 dimension) per line.
inline std::ostream& operator<<(std::ostream& os, const CompactTree& tree) {
	const auto flags = os.flags();
	const auto precision = os.precision();
	os << std::dec << std::defaultfloat << std::setprecision(std::numeric_limits<double>::max_digits10);
	os << tree.contractions.size() << '\n';
	for (const auto [a, b] : tree.contractions)
		os << a << ' ' << b << '\n';
	os << tree.slices.size() << '\n';
	for (const auto& slice : tree.slices)
		os << slice.edge << ' ' << slice.log_dimension << '\n';
	os.flags(flags);
	os.precision(precision);
	return os;
}

inline std::istream& operator>>(std::istream& input, CompactTree& tree) {
	CompactTree parsed;
	int count;
	if (!(input >> count) || count < 0) {
		input.setstate(std::ios::failbit);
		return input;
	}
	for (int i = 0; i < count; ++i) {
		int a, b;
		if (!(input >> a >> b))
			return input;
		parsed.contractions.emplace_back(a, b);
	}
	// EOF after the pairs, with or without trailing whitespace, means no slices.
	if (!input.eof())
		input >> std::ws;
	if (!input.eof()) {
		if (!(input >> count) || count < 0) {
			input.setstate(std::ios::failbit);
			return input;
		}
		for (int i = 0; i < count; ++i) {
			Slice slice;
			if (!(input >> slice.edge >> slice.log_dimension))
				return input;
			parsed.slices.push_back(slice);
		}
	}
	if (input)
		tree = std::move(parsed);
	return input;
}

inline void validate_boundary(const TreeNode& node, const FlatEdges& flat_edges) {
	int previous = -1;
	if (flat_edges.has_hyperedges && node.val.flat_counts.size() != node.val.flat_inds.size())
		throw std::invalid_argument("node hyperedge counts must match index list size");
	for (std::size_t i = 0; i < node.val.flat_inds.size(); ++i) {
		const int edge = node.val.flat_inds[i];
		if (edge <= previous || edge < 0 ||
		    static_cast<std::size_t>(edge) >= flat_edges.edge_weight.size())
			throw std::invalid_argument("node indices must contain sorted unique valid edge ids");
		if (flat_edges.has_hyperedges &&
		    (node.val.flat_counts[i] < 1 || node.val.flat_counts[i] >= flat_edges.edge_degree[edge]))
			throw std::invalid_argument("node hyperedge count out of range");
		previous = edge;
	}
}

inline void validate_children(const TreeNode& node) {
	if (static_cast<bool>(node.left_child) != static_cast<bool>(node.right_child))
		throw std::invalid_argument("tree node must have either zero or two children");
	if (node.left_child &&
	    (node.left_child == node.right_child || node.left_child->parent != &node ||
	     node.right_child->parent != &node))
		throw std::invalid_argument("tree child links and parent links disagree");
}

// Checks topology and edge ids, not numerical cost summaries.
inline void validate_tree(const TreeNode* root, const FlatEdges& flat_edges) {
	flat_edges.validate();
	if (!root)
		return;
	if (root->parent)
		throw std::invalid_argument("the owned tree root must not have a parent");
	std::vector<const TreeNode*> pending{root};
	std::unordered_set<const TreeNode*> visited;
	std::unordered_set<int> tensor_ids;
	while (!pending.empty()) {
		const auto* node = pending.back();
		pending.pop_back();
		if (!visited.insert(node).second)
			throw std::invalid_argument("tree contains a cycle or a shared child");
		validate_children(*node);
		validate_boundary(*node, flat_edges);
		if (node->is_leaf()) {
			if (node->val.tensor_id < 0 || !tensor_ids.insert(node->val.tensor_id).second)
				throw std::invalid_argument("physical leaves require distinct nonnegative tensor ids");
		} else {
			if (node->val.tensor_id != -1)
				throw std::invalid_argument("internal nodes must not have a tensor id");
			pending.push_back(node->right_child);
			pending.push_back(node->left_child);
		}
	}
}

template <typename LatType = TensorNetwork> class Tree {
  private:
	friend class Agent<LatType>;
	Tree() = default;
	// Points to the bound Agent's tree pointer, so either object can detach first.
	Tree** agent_tree_ = nullptr;
	TreeNode** agent_component_ = nullptr;
	template <typename T> static T read_value(std::istream& input);
	static int read_count(std::istream& input);

  public:
	using WorkingLatType = net::Network<TreeNode*, double, typename LatType::NodeKeyType,
	                                    typename LatType::EdgeKeyType>;

	TreeNode* tree = nullptr;
	bool built = false;
	WorkingLatType working_lat;
	FlatEdges flat_edges;
	// Original tensor nodes; preprocessing never replaces these pointers.
	std::vector<TreeNode*> leaves;
	std::vector<Slice> slices;

  private:
	// Surviving working-network edges keep their addresses through preprocessing.
	std::unordered_map<const typename WorkingLatType::EdgeType*, int> working_edge_ids_;

  public:

	explicit Tree(const TensorNetwork& network) requires std::is_same_v<LatType, TensorNetwork> {
		network.validate();
		flat_edges.edge_weight.reserve(network.bond_count());
		flat_edges.edge_tag.assign(network.bond_count(), 0);
		flat_edges.edge_degree.assign(network.bond_count(), 0);
		flat_edges.has_hyperedges = false;
		for (std::size_t bond = 0; bond < network.bond_count(); ++bond) {
			double weight;
			if (network.type == TensorNetwork::Scale::log)
				weight = cost_domain::weight_from_log(network.log_bond_dimensions[bond]);
			else if constexpr (cost_domain::is_linear)
				weight = std::sqrt(static_cast<double>(network.bond_dimensions[bond]));
			else
				weight = std::log10(static_cast<double>(network.bond_dimensions[bond]));
			flat_edges.edge_weight.push_back(weight);
		}
		std::vector<unsigned char> is_output(network.bond_count(), 0);
		for (const int bond : network.output_indices)
			is_output[bond] = 1;
		std::vector<std::unique_ptr<TreeNode>> nodes;
		nodes.reserve(network.node_count());
		leaves.reserve(network.node_count());
		std::vector<std::vector<int>> endpoints(network.bond_count());
		for (int id = 0; id < static_cast<int>(network.node_count()); ++id) {
			auto leaf = std::make_unique<TreeNode>();
			leaf->val.tensor_id = id;
			leaf->val.flat_inds = network.node_indices[id];
			std::sort(leaf->val.flat_inds.begin(), leaf->val.flat_inds.end());
			for (const int bond : leaf->val.flat_inds) {
				cost_domain::accumulate_weight(leaf->val.this_weight, flat_edges.edge_weight[bond]);
				endpoints[bond].push_back(id);
			}
			leaf->val.hist_max_weight = leaf->val.this_weight;
			working_lat.emplace(id, typename WorkingLatType::NodeType(id, leaf.get()));
			leaves.push_back(leaf.get());
			nodes.push_back(std::move(leaf));
		}
		for (int bond = 0; bond < static_cast<int>(network.bond_count()); ++bond) {
			const auto& ends = endpoints[bond];
			const bool open = ends.size() == 1 || is_output[bond] != 0;
			const int degree = static_cast<int>(ends.size()) + (open ? 1 : 0);
			flat_edges.edge_degree[bond] = degree;
			if (degree > 2)
				flat_edges.has_hyperedges = true;
			if (ends.size() == 1) {
				working_lat.add_ind(ends[0], bond, flat_edges.edge_weight[bond]);
			} else if (ends.size() == 2 && !open) {
				working_lat.add_edge(ends[0], ends[1], bond, bond, flat_edges.edge_weight[bond]);
			} else {
				std::vector<std::pair<int, int>> hyper_ends;
				hyper_ends.reserve(ends.size());
				for (int node_id : ends)
					hyper_ends.emplace_back(node_id, bond);
				working_lat.add_hyperedge(hyper_ends, flat_edges.edge_weight[bond], open);
			}
		}
		if (flat_edges.has_hyperedges) {
			for (auto& node : nodes)
				node->val.flat_counts.assign(node->val.flat_inds.size(), 1);
		}
		for (const auto& edge : working_lat.edges)
			working_edge_ids_.emplace(&edge, edge.front()->first);
		for (auto& node : nodes)
			node.release();
	}

	// Legacy net::Network input uses log10 tensor and bond weights.
	explicit Tree(const LatType& lat) requires (!std::is_same_v<LatType, TensorNetwork>) {
		if (lat.empty())
			throw std::invalid_argument("tensor network must contain at least one node");
		for (const auto& edge : lat.edges) {
			if (edge.empty())
				throw std::invalid_argument("edges must have at least one endpoint");
			for (std::size_t i = 0; i < edge.size(); ++i)
				for (std::size_t j = i + 1; j < edge.size(); ++j)
					if (edge[i]->second.node_itr == edge[j]->second.node_itr)
						throw std::invalid_argument("self edges must be traced before constructing Tree");
		}

		// Keep allocations owned until the complete network and tensor indices exist.
		std::vector<std::unique_ptr<TreeNode>> nodes;
		nodes.reserve(lat.size());
		working_lat = lat.template gfmap<WorkingLatType>(
		    [&](const typename LatType::NodeType& node) {
			    auto leaf = std::make_unique<TreeNode>();
			    leaf->val.tensor_id = static_cast<int>(nodes.size());
			    leaf->val.this_weight = cost_domain::weight_from_log(node.val);
			    leaf->val.hist_max_weight = leaf->val.this_weight;
			    leaf->val.flat_inds.reserve(node.inds.size());
			    auto* result = leaf.get();
			    nodes.push_back(std::move(leaf));
			    return result;
		    },
		    [](const typename LatType::NodeType& node, const typename LatType::EdgeKeyType& key) {
			    return cost_domain::weight_from_log(node.ind_val(key));
		    });

		flat_edges.edge_weight.reserve(working_lat.edges.size());
		flat_edges.edge_tag.assign(working_lat.edges.size(), 0);
		flat_edges.edge_degree.reserve(working_lat.edges.size());
		flat_edges.has_hyperedges = false;
		for (const auto& edge : working_lat.edges) {
			const int id = static_cast<int>(flat_edges.edge_weight.size());
			flat_edges.edge_weight.push_back(edge.front()->second.val);
			const bool open = edge.size() == 1 || edge.open;
			const int degree = static_cast<int>(edge.size()) + (open ? 1 : 0);
			flat_edges.edge_degree.push_back(degree);
			if (degree > 2)
				flat_edges.has_hyperedges = true;
			working_edge_ids_.emplace(&edge, id);
			for (const auto ind : edge)
				ind->second.node_itr->second.val->val.flat_inds.push_back(id);
		}
		if (flat_edges.has_hyperedges) {
			for (auto& node : nodes)
				node->val.flat_counts.assign(node->val.flat_inds.size(), 1);
		}
		leaves.reserve(nodes.size());
		for (const auto& node : nodes)
			leaves.push_back(node.get());
		for (auto& node : nodes)
			node.release();
	}

	// Independent copy of a built Tree. Node values are copied without repair.
	std::unique_ptr<Tree> duplicate() const {
		if (!built)
			throw std::logic_error("duplicate requires a built Tree");
		auto result = std::unique_ptr<Tree>(new Tree());
		const auto& source = *this;
		auto& saved = *result;
		saved.flat_edges = source.flat_edges;
		saved.slices = source.slices;
		if (!source.tree) {
			saved.built = true;
			return result;
		}
		std::vector<std::unique_ptr<TreeNode>> nodes;
		std::unordered_map<const TreeNode*, TreeNode*> copies;
		tree::traverse(static_cast<const TreeNode*>(source.tree), [&](const TreeNode* node) {
			auto copy = std::make_unique<TreeNode>(node->val);
			if (!node->is_leaf())
				copy->set_children(copies.at(node->left_child), copies.at(node->right_child));
			copies.emplace(node, copy.get());
			nodes.push_back(std::move(copy));
		});
		saved.leaves.reserve(source.leaves.size());
		for (const auto* leaf : source.leaves)
			saved.leaves.push_back(copies.at(leaf));

		// Rebuild links to the copied nodes and preserve the original flat edge ids.
		// Do not use Network's copy constructor: it changes shared edge-order scratch.
		using WorkingLat = typename Tree<LatType>::WorkingLatType;
		WorkingLat working;
		for (const auto& [key, node] : source.working_lat)
			working.emplace(key, typename WorkingLat::NodeType(key, copies.at(node.val)));
		for (const auto& edge : source.working_lat.edges) {
			const auto first = edge.front();
			if (edge.size() == 1) {
				working.add_ind(first->second.node_itr->first, first->first, first->second.val);
				working.edges.back().open = edge.open;
				working.edges.back().front()->second.is_open = first->second.is_open;
			} else if (edge.size() == 2 && !edge.open) {
				const auto second = edge.back();
				working.add_edge(first->second.node_itr->first, second->second.node_itr->first,
				                 first->first, second->first, first->second.val);
			} else {
				std::vector<std::pair<typename LatType::NodeKeyType, typename LatType::EdgeKeyType>> endpoints;
				endpoints.reserve(edge.size());
				for (const auto ind : edge)
					endpoints.emplace_back(ind->second.node_itr->first, ind->first);
				working.add_hyperedge(endpoints, first->second.val, edge.open);
			}
			working.edges.back().tag = edge.tag;
			saved.working_edge_ids_.emplace(&working.edges.back(), source.working_edge_ids_.at(&edge));
		}
		auto* root = source.tree ? copies.at(source.tree) : nullptr;
		saved.working_lat = std::move(working);
		saved.tree = root;
		saved.built = true;
		for (auto& node : nodes)
			node.release();
		return result;
	}

	// Complete tree serialization, defined in tree/io.hpp.
	void write(std::ostream& output) const requires std::is_same_v<LatType, TensorNetwork>;
	static std::unique_ptr<Tree> read(std::istream& input)
	    requires std::is_same_v<LatType, TensorNetwork>;
	void load_tree(const CompactTree& compact_tree);
	CompactTree compact_tree() const;
	void fix_cost();

	Tree(const Tree&) = delete;
	Tree& operator=(const Tree&) = delete;
	// Windows refer to this object and its edge table, so its address is stable.
	Tree(Tree&&) = delete;
	Tree& operator=(Tree&&) = delete;

	~Tree() {
		if (agent_tree_)
			*agent_tree_ = nullptr;
		clear();
	}

	// Components of the working TN, with each represented by one complete subtree.
	// A mixed imported order is rejected, never silently rearranged.
	std::vector<TreeNode*> component_roots() const {
		const auto groups = component_frontiers();
		std::unordered_map<TreeNode*, std::size_t> labels;
		for (std::size_t i = 0; i < groups.size(); ++i)
			for (auto* leaf : groups[i])
				labels.emplace(leaf, i);
		struct Part { std::size_t component, count; };
		std::unordered_map<TreeNode*, Part> parts;
		std::vector<TreeNode*> roots(groups.size(), nullptr);
		std::vector<std::pair<TreeNode*, bool>> pending{{tree, false}};
		while (!pending.empty()) {
			const auto [node, expanded] = pending.back();
			pending.pop_back();
			Part part{groups.size(), 0};
			if (const auto found = labels.find(node); found != labels.end()) {
				part = {found->second, 1};
			} else if (!expanded) {
				if (!node || node->is_leaf())
					throw std::invalid_argument("working frontier does not cover the contraction tree");
				pending.emplace_back(node, true);
				pending.emplace_back(node->right_child, false);
				pending.emplace_back(node->left_child, false);
				continue;
			} else {
				const auto left = parts.at(node->left_child), right = parts.at(node->right_child);
				if (left.component == right.component && left.component != groups.size())
					part = {left.component, left.count + right.count};
			}
			parts.emplace(node, part);
			if (part.component != groups.size() && part.count == groups[part.component].size())
				roots[part.component] = node;
		}
		if (std::find(roots.begin(), roots.end(), nullptr) != roots.end())
			throw std::invalid_argument("contraction tree interleaves connected components; provide a component-wise starting tree");
		return roots;
	}

	// Every component is a complete connected-contraction subtree; only the
	// remaining top-level merges may be outer products. Includes frozen subtrees.
	bool is_component_separated() const {
		if (!built || !tree)
			return false;
		const auto connected_subtree = [&](const TreeNode* root) {
			std::vector<const TreeNode*> pending{root};
			while (!pending.empty()) {
				const auto* node = pending.back();
				pending.pop_back();
				if (node->is_leaf())
					continue;
				if (!share_index(node->left_child->val, node->right_child->val, flat_edges))
					return false;
				pending.push_back(node->left_child);
				pending.push_back(node->right_child);
			}
			return true;
		};
		// Without any outer product, the full tree is already one connected component.
		if (connected_subtree(tree))
			return true;
		try {
			const auto roots = component_roots();
			return std::all_of(roots.begin(), roots.end(), connected_subtree);
		} catch (const std::invalid_argument&) {
			return false;
		}
	}

	TreeWindow<LatType> component_window(TreeNode* root) {
		const auto roots = component_roots();
		const auto found = std::find(roots.begin(), roots.end(), root);
		if (found == roots.end())
			throw std::invalid_argument("requested node is not a connected-component root");
		auto groups = component_frontiers();
		return TreeWindow<LatType>(*this, root, std::move(groups[found - roots.begin()]));
	}

	std::vector<TreeWindow<LatType>> component_windows() {
		const auto roots = component_roots();
		auto groups = component_frontiers();
		std::vector<TreeWindow<LatType>> windows;
		windows.reserve(roots.size());
		for (std::size_t i = 0; i < roots.size(); ++i)
			windows.emplace_back(*this, roots[i], std::move(groups[i]));
		return windows;
	}

	TreeWindow<LatType> global_window() {
		if (!built)
			throw std::logic_error("global_window requires a built Tree");
		return TreeWindow<LatType>(*this, tree, leaves);
	}

	TreeWindow<LatType> preprocessed_window() {
		if (!built)
			throw std::logic_error("preprocessed_window requires a built Tree");
		std::vector<TreeNode*> frontier;
		frontier.reserve(working_lat.size());
		for (const auto& [key, node] : working_lat)
			frontier.push_back(node.val);
		return TreeWindow<LatType>(*this, tree, std::move(frontier));
	}

	// Read the root's current cache without recomputing it.
	double contraction_cost() const {
		if (!tree)
			throw std::logic_error("contraction_cost requires a built tree");
		return tree->val.contraction_cost;
	}

	// Sum the disjoint frozen subtrees below the working-network frontier.
	PreprocessingSummary preprocessing_summary() const {
		if (!built)
			throw std::logic_error("preprocessing_summary requires a built tree");
		PreprocessingSummary result;
		for (const auto& [key, node] : working_lat) {
			const auto* root = node.val;
			if (root && !root->is_leaf()) {
				result.contractions += root->val.children_num - 1;
				result.total_cost = cost_domain::combine_cost(
				    result.total_cost, root->val.contraction_cost);
			}
		}
		return result;
	}

	void validate() const {
		validate_tree(tree, flat_edges);
		if (!tree)
			for (const auto& [key, node] : working_lat)
				validate_tree(node.val, flat_edges);
	}

	// All windows become invalid.
	void clear() noexcept {
		if (agent_component_)
			*agent_component_ = nullptr;
		if (tree)
			tree::delete_subtree(tree);
		else
			for (auto& [key, node] : working_lat)
				tree::delete_subtree(node.val);
		tree = nullptr;
		built = false;
		working_lat.clear();
		working_lat.edges.clear();
		leaves.clear();
		flat_edges.edge_weight.clear();
		flat_edges.edge_tag.clear();
		flat_edges.edge_degree.clear();
		flat_edges.has_hyperedges = false;
		slices.clear();
		working_edge_ids_.clear();
	}

  private:
	std::vector<std::vector<TreeNode*>> component_frontiers() const {
		if (!built || !tree)
			throw std::logic_error("components require a nonempty built Tree");
		std::unordered_map<TreeNode*, const typename WorkingLatType::NodeType*> nodes;
		for (const auto& [key, node] : working_lat)
			nodes.emplace(node.val, &node);
		std::unordered_set<TreeNode*> visited;
		std::vector<std::vector<TreeNode*>> groups;
		for (const auto& [key, node] : working_lat) {
			if (!visited.insert(node.val).second)
				continue;
			auto& group = groups.emplace_back();
			std::vector<TreeNode*> pending{node.val};
			while (!pending.empty()) {
				auto* current = pending.back();
				pending.pop_back();
				group.push_back(current);
				for (const auto& [edge, ind] : nodes.at(current)->inds) {
					if (ind.edge_size() < 2 || !cost_domain::has_connection(ind.val))
						continue;
					for (const auto& ep : ind.edge()) {
						auto* neighbor = ep->second.node_itr->second.val;
						if (neighbor != current && visited.insert(neighbor).second)
							pending.push_back(neighbor);
					}
				}
			}
		}
		// Preserve the preprocessed-window frontier order within each component.
		std::unordered_map<TreeNode*, std::size_t> order;
		for (const auto& [key, node] : working_lat)
			order.emplace(node.val, order.size());
		for (auto& group : groups)
			std::sort(group.begin(), group.end(), [&](auto* a, auto* b) { return order.at(a) < order.at(b); });
		return groups;
	}

	void remove_working_edge(int edge) {
		for (auto it = working_lat.edges.begin(); it != working_lat.edges.end(); ++it) {
			if (working_edge_ids_.at(&*it) != edge)
				continue;
			const auto ind = it->front();
			const auto key = ind->first;
			working_edge_ids_.erase(&*it);
			working_lat.del_edge(ind->second.node_itr, key);
			break;
		}
	}
};

Tree(const TensorNetwork&) -> Tree<TensorNetwork>;

} // namespace nestopt

#endif
