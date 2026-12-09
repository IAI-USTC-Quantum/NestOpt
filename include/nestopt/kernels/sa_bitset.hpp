#ifndef NESTOPT_KERNELS_SA_BITSET_HPP
#define NESTOPT_KERNELS_SA_BITSET_HPP

#include "nestopt/kernels/rotation3.hpp"
#include "nestopt/tree/contract.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <limits>
#include <unordered_map>
#include <vector>

namespace nestopt {

// Flat, L1-friendly bitset representation for Simulated Annealing rotations
// inside a TreeWindow. Preserves exact binary and hyperedge contraction costs
// (both LINEAR and LOG domains, uniform and non-uniform bond weights) while
// eliminating per-proposal sorted-vector merges and per-accept vector copies.
class BitsetSAState {
  public:
	static constexpr int max_bitset_bonds = 8192;

	struct Node {
		TreeNode* ptr = nullptr;
		int parent = -1;
		int left = -1;
		int right = -1;
		double this_weight = cost_domain::weight_identity();
		double this_cost = cost_domain::additive_zero();
		double contraction_cost = cost_domain::additive_zero();
		int pop = 0;
		std::size_t leaf_num = 0;
		std::size_t children_num = 0;
		bool is_leaf = false;
	};

	template <typename WindowType>
	bool init(WindowType& window, bool require_connected_init = false) {
		(void)require_connected_init;
		auto& flat_edges = window.flat_edges;
		has_hyperedges_ = flat_edges.has_hyperedges;
		const auto& leaves = *window.leaves;
		const auto& internals = *window.internal_nodes;
		if (internals.size() <= 1)
			return false;

		// Count window-leaf occurrences of non-unit bonds. Bonds touching only 1 leaf
		// inside this window can never be shared between disjoint subtrees, so they
		// stay accounted for in node weights/pops without consuming bitset slots.
		auto* edge_tag = flat_edges.edge_tag.data();
		const auto* edge_weight = flat_edges.edge_weight.data();
		std::vector<int> all_touched;
		for (auto* leaf : leaves) {
			for (const int e : leaf->val.flat_inds) {
				if (cost_domain::has_connection(edge_weight[e]))
					edge_tag[e] = 0;
			}
		}
		bool uniform = true;
		bool seen_any = false;
		double first_weight = cost_domain::weight_identity();
		for (auto* leaf : leaves) {
			for (const int e : leaf->val.flat_inds) {
				const double w = edge_weight[e];
				if (!cost_domain::has_connection(w))
					continue;
				if (edge_tag[e] == 0) {
					all_touched.push_back(e);
					if (!seen_any) {
						first_weight = w;
						seen_any = true;
					} else if (w != first_weight) {
						uniform = false;
					}
				}
				++edge_tag[e];
			}
		}

		// Map only window-internal bonds (leaf_occ >= 2) to dense bit IDs [0, num_local).
		local_weights_.clear();
		int total_nonunit_bonds = static_cast<int>(all_touched.size());
		for (const int e : all_touched) {
			if (edge_tag[e] >= 2) {
				const int id = static_cast<int>(local_weights_.size());
				if (id >= max_bitset_bonds) {
					for (const int g : all_touched)
						edge_tag[g] = 0;
					return false;
				}
				edge_tag[e] = id;
				local_weights_.push_back(edge_weight[e]);
			} else {
				edge_tag[e] = -1;
			}
		}

		num_local_ = static_cast<int>(local_weights_.size());
		words_ = (num_local_ + 63) / 64;
		uniform_ = uniform && seen_any;
		uniform_weight_ = first_weight;

		// Precompute uniform power tables safely (without overflowing double under -Ofast).
		pow_w_.clear();
		pow_d_.clear();
		if (uniform_) {
			const double log10_d = cost_domain::weight_score_to_log(first_weight);
			max_safe_pop_ = cost_domain::is_linear
			    ? std::min(total_nonunit_bonds, static_cast<int>(300.0 / std::max(log10_d, 1e-12)))
			    : total_nonunit_bonds;
			pow_w_.resize(max_safe_pop_ + 1);
			pow_d_.resize(max_safe_pop_ + 1);
			if constexpr (cost_domain::is_linear) {
				const double d = first_weight * first_weight;
				double w_acc = 1.;
				double d_acc = 1.;
				for (int p = 0; p <= max_safe_pop_; ++p) {
					pow_w_[p] = w_acc;
					pow_d_[p] = d_acc;
					w_acc *= first_weight;
					d_acc *= d;
				}
			} else {
				for (int p = 0; p <= max_safe_pop_; ++p) {
					pow_w_[p] = static_cast<double>(p) * first_weight;
					pow_d_[p] = static_cast<double>(p) * first_weight;
				}
			}
		}

		// Build flat node table: [0..num_leaves-1] = leaves, [num_leaves..total-1] = internal nodes.
		num_leaves_ = static_cast<int>(leaves.size());
		const int num_internal = static_cast<int>(internals.size());
		const int total_nodes = num_leaves_ + num_internal;
		nodes_.resize(total_nodes);
		std::unordered_map<const TreeNode*, int> ptr_to_id;
		ptr_to_id.reserve(total_nodes * 2);

		for (int i = 0; i < num_leaves_; ++i) {
			TreeNode* p = leaves[i];
			ptr_to_id.emplace(p, i);
			nodes_[i] = {p, -1, -1, -1, p->val.this_weight, p->val.this_cost,
			             p->val.contraction_cost, 0, p->val.leaf_num, p->val.children_num, true};
		}
		candidates_.clear();
		candidates_.reserve(num_internal - 1);
		root_id_ = -1;
		for (int i = 0; i < num_internal; ++i) {
			const int id = num_leaves_ + i;
			TreeNode* p = internals[i];
			ptr_to_id.emplace(p, id);
			nodes_[id] = {p, -1, -1, -1, p->val.this_weight, p->val.this_cost,
			              p->val.contraction_cost, 0, p->val.leaf_num, p->val.children_num, false};
			if (p == window.root)
				root_id_ = id;
			else
				candidates_.push_back(id);
		}
		for (int i = 0; i < num_internal; ++i) {
			const int id = num_leaves_ + i;
			TreeNode* p = internals[i];
			const int l = ptr_to_id.at(p->left_child);
			const int r = ptr_to_id.at(p->right_child);
			nodes_[id].left = l;
			nodes_[id].right = r;
			nodes_[l].parent = id;
			nodes_[r].parent = id;
		}

		// Populate node bitsets from flat_inds (only window-internal bonds get bits;
		// pop tracks all non-unit legs including window-external legs).
		bits_.assign(static_cast<std::size_t>(total_nodes) * words_, 0ULL);
		for (int id = 0; id < total_nodes; ++id) {
			auto* dst = bits_.data() + static_cast<std::size_t>(id) * words_;
			int pop = 0;
			for (const int e : nodes_[id].ptr->val.flat_inds) {
				if (!cost_domain::has_connection(edge_weight[e]))
					continue;
				const int bit = edge_tag[e];
				if (bit >= 0)
					dst[bit >> 6] |= (1ULL << (bit & 63));
				++pop;
			}
			nodes_[id].pop = pop;
		}

		// Reset edge_tag scratch cleanly.
		for (const int g : all_touched)
			edge_tag[g] = 0;

		scratch_bits_.resize(words_);
		dirty_ = false;
		return root_id_ >= 0 && !candidates_.empty();
	}

	const std::vector<int>& candidates() const noexcept { return candidates_; }
	double root_cost() const noexcept { return nodes_[root_id_].contraction_cost; }
	bool dirty() const noexcept { return dirty_; }

	// Attempt one 3-subtree rotation with deferred log(u) evaluation.
	template <RotationEnergy Energy>
	Rotation3Result attempt(int lower, bool exchange_left, bool require_connected,
	                        double temperature, double u_draw, RotationCostUpdate costs) {
		auto& lower_node = nodes_[lower];
		const int upper = lower_node.parent;
		auto& upper_node = nodes_[upper];
		const bool lower_is_left = (upper_node.left == lower);
		const int sibling = lower_is_left ? upper_node.right : upper_node.left;
		const int exchanged = exchange_left ? lower_node.left : lower_node.right;
		const int kept = exchange_left ? lower_node.right : lower_node.left;

		const auto& sibling_node = nodes_[sibling];
		const auto& kept_node = nodes_[kept];
		const auto& exchanged_node = nodes_[exchanged];

		const std::uint64_t* s_bits = bits_.data() + static_cast<std::size_t>(sibling) * words_;
		const std::uint64_t* k_bits = bits_.data() + static_cast<std::size_t>(kept) * words_;

		double lower_weight = cost_domain::weight_identity();
		double lower_cost = cost_domain::additive_zero();
		double upper_cost = cost_domain::additive_zero();
		int lower_pop = 0;

		if (!has_hyperedges_) {
			if (uniform_) {
				int shared_pop = 0;
				for (int w = 0; w < words_; ++w)
					shared_pop += std::popcount(s_bits[w] & k_bits[w]);
				if (require_connected && shared_pop == 0)
					return {};
				lower_pop = sibling_node.pop + kept_node.pop - 2 * shared_pop;
				const int lower_union_pop = sibling_node.pop + kept_node.pop - shared_pop;
				const int upper_union_pop = (lower_pop + exchanged_node.pop + upper_node.pop) >> 1;
				lower_weight = uniform_weight_pow(lower_pop);
				lower_cost = uniform_cost_pow(lower_union_pop);
				upper_cost = uniform_cost_pow(upper_union_pop);
			} else {
				double bond = cost_domain::weight_identity();
				bool connected = false;
				const double* lw = local_weights_.data();
				for (int w = 0; w < words_; ++w) {
					std::uint64_t m = s_bits[w] & k_bits[w];
					if (m == 0)
						continue;
					connected = true;
					const int base = w << 6;
					do {
						const int b = std::countr_zero(m);
						cost_domain::accumulate_weight(bond, lw[base + b]);
						m &= m - 1;
					} while (m);
				}
				if (require_connected && !connected)
					return {};
				lower_weight = cost_domain::contracted_weight(sibling_node.this_weight, kept_node.this_weight, bond);
				lower_cost = cost_domain::contraction_cost_from_weights(lower_weight, sibling_node.this_weight,
				                                                        kept_node.this_weight);
				upper_cost = cost_domain::contraction_cost_from_weights(upper_node.this_weight, lower_weight,
				                                                        exchanged_node.this_weight);
			}
		} else {
			const std::uint64_t* e_bits = bits_.data() + static_cast<std::size_t>(exchanged) * words_;
			const std::uint64_t* u_bits = bits_.data() + static_cast<std::size_t>(upper) * words_;
			std::uint64_t* nl_bits = scratch_bits_.data();
			if (uniform_) {
				int shared_pop = 0;
				int closed_pop = 0;
				int upper_shared_pop = 0;
				for (int w = 0; w < words_; ++w) {
					const std::uint64_t sw = s_bits[w];
					const std::uint64_t kw = k_bits[w];
					const std::uint64_t ew = e_bits[w];
					const std::uint64_t uw = u_bits[w];
					const std::uint64_t sk = sw & kw;
					const std::uint64_t keep_mask = ew | uw;
					const std::uint64_t nlw = (sw ^ kw) | (sk & keep_mask);
					nl_bits[w] = nlw;
					shared_pop += std::popcount(sk);
					closed_pop += std::popcount(sk & ~keep_mask);
					upper_shared_pop += std::popcount(nlw & ew);
				}
				if (require_connected && shared_pop == 0)
					return {};
				const int lower_union_pop = sibling_node.pop + kept_node.pop - shared_pop;
				lower_pop = lower_union_pop - closed_pop;
				const int upper_union_pop = lower_pop + exchanged_node.pop - upper_shared_pop;
				lower_weight = uniform_weight_pow(lower_pop);
				lower_cost = uniform_cost_pow(lower_union_pop);
				upper_cost = uniform_cost_pow(upper_union_pop);
			} else {
				double lower_shared = cost_domain::weight_identity();
				double lower_closed = cost_domain::weight_identity();
				double upper_shared = cost_domain::weight_identity();
				std::uint64_t any_shared = 0;
				const double* lw = local_weights_.data();
				for (int w = 0; w < words_; ++w) {
					const std::uint64_t sw = s_bits[w];
					const std::uint64_t kw = k_bits[w];
					const std::uint64_t ew = e_bits[w];
					const std::uint64_t uw = u_bits[w];
					const std::uint64_t sk = sw & kw;
					any_shared |= sk;
					const std::uint64_t keep_mask = ew | uw;
					const std::uint64_t nlw = (sw ^ kw) | (sk & keep_mask);
					nl_bits[w] = nlw;
					const int base = w << 6;
					if (sk) {
						std::uint64_t m = sk;
						do {
							const int b = std::countr_zero(m);
							cost_domain::accumulate_weight(lower_shared, lw[base + b]);
							m &= m - 1;
						} while (m);
						std::uint64_t closed = sk & ~keep_mask;
						while (closed) {
							const int b = std::countr_zero(closed);
							cost_domain::accumulate_weight(lower_closed, lw[base + b]);
							closed &= closed - 1;
						}
					}
					std::uint64_t us = nlw & ew;
					while (us) {
						const int b = std::countr_zero(us);
						cost_domain::accumulate_weight(upper_shared, lw[base + b]);
						us &= us - 1;
					}
				}
				if (require_connected && any_shared == 0)
					return {};
				if constexpr (cost_domain::is_linear) {
					const double lower_cost_sqrt = sibling_node.this_weight * kept_node.this_weight / lower_shared;
					lower_weight = lower_cost_sqrt / lower_closed;
					lower_cost = lower_cost_sqrt * lower_cost_sqrt;
					const double upper_cost_sqrt = lower_weight * exchanged_node.this_weight / upper_shared;
					upper_cost = upper_cost_sqrt * upper_cost_sqrt;
				} else {
					lower_cost = sibling_node.this_weight + kept_node.this_weight - lower_shared;
					lower_weight = lower_cost - lower_closed;
					upper_cost = lower_weight + exchanged_node.this_weight - upper_shared;
				}
			}
		}

		double before, after;
		if constexpr (Energy == RotationEnergy::local) {
			before = cost_domain::combine_cost(lower_node.this_cost, upper_node.this_cost);
			after = cost_domain::combine_cost(lower_cost, upper_cost);
		} else {
			before = nodes_[root_id_].contraction_cost;
			const double lower_total = exchange_left
			    ? cost_domain::combine_cost(sibling_node.contraction_cost, kept_node.contraction_cost, lower_cost)
			    : cost_domain::combine_cost(kept_node.contraction_cost, sibling_node.contraction_cost, lower_cost);
			after = lower_is_left
			    ? cost_domain::combine_cost(lower_total, exchanged_node.contraction_cost, upper_cost)
			    : cost_domain::combine_cost(exchanged_node.contraction_cost, lower_total, upper_cost);
			for (int node = upper; node != root_id_; node = nodes_[node].parent) {
				const int par = nodes_[node].parent;
				const auto& par_node = nodes_[par];
				after = (par_node.left == node)
				    ? cost_domain::combine_cost(after, nodes_[par_node.right].contraction_cost, par_node.this_cost)
				    : cost_domain::combine_cost(nodes_[par_node.left].contraction_cost, after, par_node.this_cost);
			}
		}

		const bool uphill = after > before;
		if (uphill) {
			if (temperature == 0.)
				return {true, false, true};
			if (u_draw != 0.) {
				if constexpr (cost_domain::is_linear) {
					constexpr double ln10 = 2.30258509299404568402;
					const double t_ln10 = temperature * ln10;
					// Exact IEEE-754 exponent bracket avoids libm log on ~85% of uphill moves:
					//   (ea - eb - 1)*ln2 < ln(after/before) < (ea - eb + 1)*ln2
					//   (-eu - 1)*ln2 < -ln(u_draw) <= (-eu)*ln2
					if (before > 0. && u_draw < 1.) {
						const int ea = static_cast<int>((std::bit_cast<std::uint64_t>(after) >> 52) & 0x7ffU) - 1023;
						const int eb = static_cast<int>((std::bit_cast<std::uint64_t>(before) >> 52) & 0x7ffU) - 1023;
						const int eu = static_cast<int>((std::bit_cast<std::uint64_t>(u_draw) >> 52) & 0x7ffU) - 1023;
						const int de = ea - eb;
						const double neg_eu = static_cast<double>(-eu);
						if (static_cast<double>(de - 1) >= t_ln10 * neg_eu)
							return {true, false, true};
						if (static_cast<double>(de + 1) > t_ln10 * (neg_eu - 1.)) {
							if (std::log(after / before) >= -t_ln10 * std::log(u_draw))
								return {true, false, true};
						}
					} else {
						const double delta_ln = before > 0. ? std::log(after / before) : 1e300;
						if (delta_ln >= -t_ln10 * std::log(u_draw))
							return {true, false, true};
					}
				} else {
					const double allowance = -temperature * std::log(u_draw);
					if (after - before >= allowance)
						return {true, false, true};
				}
			}
		}

		// Commit accepted rotation in flat state.
		std::uint64_t* l_bits = bits_.data() + static_cast<std::size_t>(lower) * words_;
		if (!has_hyperedges_) {
			for (int w = 0; w < words_; ++w)
				l_bits[w] = s_bits[w] ^ k_bits[w];
		} else {
			std::copy_n(scratch_bits_.data(), words_, l_bits);
		}
		lower_node.pop = lower_pop;
		lower_node.this_weight = lower_weight;
		lower_node.this_cost = lower_cost;
		lower_node.children_num = sibling_node.children_num + kept_node.children_num;
		lower_node.leaf_num = sibling_node.leaf_num + kept_node.leaf_num;
		upper_node.this_cost = upper_cost;

		if (exchange_left)
			lower_node.left = sibling;
		else
			lower_node.right = sibling;
		nodes_[sibling].parent = lower;

		if (lower_is_left)
			upper_node.right = exchanged;
		else
			upper_node.left = exchanged;
		nodes_[exchanged].parent = upper;

		if (costs == RotationCostUpdate::eager) {
			lower_node.contraction_cost = cost_domain::combine_cost(
			    nodes_[lower_node.left].contraction_cost, nodes_[lower_node.right].contraction_cost,
			    lower_node.this_cost);
			for (int node = upper;; node = nodes_[node].parent) {
				auto& cur = nodes_[node];
				cur.contraction_cost = cost_domain::combine_cost(
				    nodes_[cur.left].contraction_cost, nodes_[cur.right].contraction_cost, cur.this_cost);
				if (node == root_id_)
					break;
			}
		}
		dirty_ = true;
		return {true, true, uphill};
	}

	// Write current topology, exact flat_inds (+ flat_counts), and node metadata back to TreeNode*.
	void sync_to_tree(const FlatEdges& flat_edges) {
		if (!dirty_)
			return;
		const int total_nodes = static_cast<int>(nodes_.size());
		// Restore child/parent links on internal TreeNodes.
		for (int id = num_leaves_; id < total_nodes; ++id) {
			const auto& n = nodes_[id];
			n.ptr->set_left_child(nodes_[n.left].ptr);
			n.ptr->set_right_child(nodes_[n.right].ptr);
		}
		// Post-order traversal from root_id_ to rebuild exact flat_inds/flat_counts & costs bottom-up.
		std::vector<std::pair<int, bool>> stack;
		stack.reserve(static_cast<std::size_t>(total_nodes - num_leaves_) * 2);
		stack.emplace_back(root_id_, false);
		while (!stack.empty()) {
			const auto [id, expanded] = stack.back();
			stack.pop_back();
			const auto& n = nodes_[id];
			if (n.is_leaf)
				continue;
			if (!expanded) {
				stack.emplace_back(id, true);
				stack.emplace_back(n.right, false);
				stack.emplace_back(n.left, false);
				continue;
			}
			TreeNode* p = n.ptr;
			TreeNode* l = nodes_[n.left].ptr;
			TreeNode* r = nodes_[n.right].ptr;
			auto& v = p->val;
			v.tensor_id = -1;
			v.exact_free = false;
			v.children_num = l->val.children_num + r->val.children_num;
			v.leaf_num = l->val.leaf_num + r->val.leaf_num;
			v.this_weight = n.this_weight;
			v.this_cost = n.this_cost;
			fake_contract(l->val, r->val, v, flat_edges);
			fix_node_cost(p);
		}
		dirty_ = false;
	}

  private:
	double uniform_weight_pow(int pop) const noexcept {
		if (pop <= max_safe_pop_)
			return pow_w_[pop];
		if constexpr (cost_domain::is_linear)
			return std::pow(uniform_weight_, static_cast<double>(pop));
		else
			return static_cast<double>(pop) * uniform_weight_;
	}

	double uniform_cost_pow(int pop) const noexcept {
		if (pop <= max_safe_pop_)
			return pow_d_[pop];
		if constexpr (cost_domain::is_linear)
			return std::pow(uniform_weight_ * uniform_weight_, static_cast<double>(pop));
		else
			return static_cast<double>(pop) * uniform_weight_;
	}

	bool has_hyperedges_ = false;
	bool uniform_ = false;
	bool dirty_ = false;
	int num_local_ = 0;
	int words_ = 0;
	int num_leaves_ = 0;
	int root_id_ = -1;
	int max_safe_pop_ = 0;
	double uniform_weight_ = cost_domain::weight_identity();
	std::vector<double> local_weights_;
	std::vector<double> pow_w_;
	std::vector<double> pow_d_;
	std::vector<Node> nodes_;
	std::vector<int> candidates_;
	std::vector<std::uint64_t> bits_;
	std::vector<std::uint64_t> scratch_bits_;
};

} // namespace nestopt

#endif
