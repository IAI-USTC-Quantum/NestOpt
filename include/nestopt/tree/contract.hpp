#ifndef NESTOPT_TREE_CONTRACT_HPP
#define NESTOPT_TREE_CONTRACT_HPP

#include "nestopt/tree/node.hpp"

#include <algorithm>
#include <memory>
#include <span>
#include <stdexcept>

namespace nestopt {

inline bool share_index(const NodeValue& a, const NodeValue& b, const FlatEdges& edges) {
	auto i = a.flat_inds.begin(), j = b.flat_inds.begin();
	while (i != a.flat_inds.end() && j != b.flat_inds.end()) {
		if (*i == *j) {
			if (cost_domain::has_connection(edges.edge_weight[*i]))
				return true;
			++i;
			++j;
		} else if (*i < *j) ++i;
		else ++j;
	}
	return false;
}

// Symmetric difference of sorted indices; result must not alias either input.
inline void fake_contract(const std::vector<int>& left, const std::vector<int>& right,
                          std::vector<int>& result) {
	result.resize(left.size() + right.size());
	int* out = result.data();
	auto left_it = left.begin();
	auto right_it = right.begin();
	const auto left_end = left.end();
	const auto right_end = right.end();
	while (left_it != left_end && right_it != right_end) {
		const int left_edge = *left_it;
		const int right_edge = *right_it;
		if (left_edge < right_edge) {
			*out++ = left_edge;
			++left_it;
		} else if (right_edge < left_edge) {
			*out++ = right_edge;
			++right_it;
		} else {
			++left_it;
			++right_it;
		}
	}

	for (; left_it != left_end; ++left_it)
		*out++ = *left_it;
	for (; right_it != right_end; ++right_it)
		*out++ = *right_it;
	result.resize(static_cast<std::size_t>(out - result.data()));
}

// Merge open indices (and incidence counts for hyperedges); result must not alias either input.
inline void fake_contract(const NodeValue& left, const NodeValue& right, NodeValue& result,
                          const FlatEdges& flat_edges) {
	if (!flat_edges.has_hyperedges) {
		fake_contract(left.flat_inds, right.flat_inds, result.flat_inds);
		result.flat_counts.clear();
		return;
	}
	const std::size_t max_size = left.flat_inds.size() + right.flat_inds.size();
	result.flat_inds.resize(max_size);
	result.flat_counts.resize(max_size);
	int* out_ind = result.flat_inds.data();
	int* out_cnt = result.flat_counts.data();
	const int* const li = left.flat_inds.data();
	const int* const lc = left.flat_counts.data();
	const int* const ri = right.flat_inds.data();
	const int* const rc = right.flat_counts.data();
	const int* const deg = flat_edges.edge_degree.data();
	const std::size_t ln = left.flat_inds.size(), rn = right.flat_inds.size();
	std::size_t a = 0, b = 0;
	while (a < ln && b < rn) {
		const int le = li[a], re = ri[b];
		if (le < re) {
			*out_ind++ = le;
			*out_cnt++ = lc[a++];
		} else if (re < le) {
			*out_ind++ = re;
			*out_cnt++ = rc[b++];
		} else {
			const int cnt = lc[a++] + rc[b++];
			if (cnt < deg[le]) {
				*out_ind++ = le;
				*out_cnt++ = cnt;
			}
		}
	}
	while (a < ln) {
		*out_ind++ = li[a];
		*out_cnt++ = lc[a++];
	}
	while (b < rn) {
		*out_ind++ = ri[b];
		*out_cnt++ = rc[b++];
	}
	const auto written = static_cast<std::size_t>(out_ind - result.flat_inds.data());
	result.flat_inds.resize(written);
	result.flat_counts.resize(written);
}

// Refresh cumulative values only; local values, indices and counts stay unchanged.
inline void fix_node_cost(NodeValue& value, const NodeValue& left, const NodeValue& right) {
	value.contraction_cost = cost_domain::combine_cost(left.contraction_cost, right.contraction_cost,
	                                                  value.this_cost);
	value.hist_max_weight = std::max({left.hist_max_weight, right.hist_max_weight, value.this_weight});
}

inline void fix_node_cost(TreeNode* node) {
	fix_node_cost(node->val, node->left_child->val, node->right_child->val);
}

// Compute values without touching links; value must not alias either input.
// Reuse its index buffer when evaluating repeated local proposals.
inline void contract_value(NodeValue& value, const NodeValue& left, const NodeValue& right,
                           const FlatEdges& flat_edges) {
	value.tensor_id = -1;
	value.exact_free = false;
	value.children_num = left.children_num + right.children_num;
	value.leaf_num = left.leaf_num + right.leaf_num;
	value.this_weight = cost_domain::weight_identity();
	value.this_cost = cost_domain::weight_identity();
	value.flat_inds.clear();
	value.flat_inds.reserve(left.flat_inds.size() + right.flat_inds.size());
	if (!flat_edges.has_hyperedges) {
		value.flat_counts.clear();
		auto a = left.flat_inds.begin();
		auto b = right.flat_inds.begin();
		const auto a_end = left.flat_inds.end();
		const auto b_end = right.flat_inds.end();
		while (a != a_end || b != b_end) {
			int edge;
			bool shared = false;
			if (b == b_end || (a != a_end && *a < *b)) {
				edge = *a++;
			} else if (a == a_end || *b < *a) {
				edge = *b++;
			} else {
				edge = *a++;
				++b;
				shared = true;
			}
			const double weight = flat_edges.edge_weight[edge];
			cost_domain::accumulate_cost_edge(value.this_cost, weight);
			if (!shared) {
				value.flat_inds.push_back(edge);
				cost_domain::accumulate_weight(value.this_weight, weight);
			}
		}
	} else {
		value.flat_counts.clear();
		value.flat_counts.reserve(left.flat_inds.size() + right.flat_inds.size());
		const std::size_t ln = left.flat_inds.size(), rn = right.flat_inds.size();
		std::size_t a = 0, b = 0;
		while (a < ln || b < rn) {
			int edge;
			int count;
			if (b == rn || (a < ln && left.flat_inds[a] < right.flat_inds[b])) {
				edge = left.flat_inds[a];
				count = left.flat_counts[a++];
			} else if (a == ln || right.flat_inds[b] < left.flat_inds[a]) {
				edge = right.flat_inds[b];
				count = right.flat_counts[b++];
			} else {
				edge = left.flat_inds[a];
				count = left.flat_counts[a++] + right.flat_counts[b++];
			}
			const double weight = flat_edges.edge_weight[edge];
			cost_domain::accumulate_cost_edge(value.this_cost, weight);
			if (count < flat_edges.edge_degree[edge]) {
				value.flat_inds.push_back(edge);
				value.flat_counts.push_back(count);
				cost_domain::accumulate_weight(value.this_weight, weight);
			}
		}
	}
	fix_node_cost(value, left, right);
}

inline NodeValue contract_value(const NodeValue& left, const NodeValue& right,
                               const FlatEdges& flat_edges) {
	NodeValue value;
	contract_value(value, left, right, flat_edges);
	return value;
}

// Write the contraction into an existing node, without changing its parent.
inline void contract(TreeNode& result, TreeNode* left, TreeNode* right, const FlatEdges& flat_edges) {
	result.val = contract_value(left->val, right->val, flat_edges);
	result.set_children(left, right);
}

// Contract two independent subtrees. Existing nodes become the new children.
inline TreeNode* contract(TreeNode* left, TreeNode* right, const FlatEdges& flat_edges) {
	auto result = std::make_unique<TreeNode>();
	contract(*result, left, right, flat_edges);
	return result.release();
}

struct Contract {
	const FlatEdges& flat_edges;

	template <typename Inds>
	TreeNode* operator()(TreeNode* left, TreeNode* right, const Inds&) const {
		return contract(left, right, flat_edges);
	}
};

// Supply each internal node once; the window root must be the last one.
struct ReuseContract {
	const FlatEdges& flat_edges;
	std::span<TreeNode*> nodes;
	std::size_t used = 0;

	template <typename Inds>
	TreeNode* operator()(TreeNode* left, TreeNode* right, const Inds&) {
#ifndef NDEBUG
		if (used == nodes.size())
			throw std::logic_error("builder exhausted the window's internal nodes");
#endif
		auto* result = nodes[used++];
		contract(*result, left, right, flat_edges);
		return result;
	}
};

} // namespace nestopt

#endif
