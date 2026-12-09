#ifndef NESTOPT_KERNELS_ROTATION3_HPP
#define NESTOPT_KERNELS_ROTATION3_HPP

#include "nestopt/tree/contract.hpp"
#include "nestopt/numeric/squeeze.hpp"

#include <cassert>
#include <cmath>

namespace nestopt {

// Scratch space for one NNI proposal; no tree is changed until apply is called.
struct ThreeSubtreeRotation {
	TreeNode* lower = nullptr;
	TreeNode* upper = nullptr;
	TreeNode* exchanged_child = nullptr;
	TreeNode* sibling = nullptr;
	bool exchange_left = false;
	bool lower_is_left = false;
	NodeValue lower_value;
	NodeValue upper_value;
};

struct Rotation3Result {
	bool proposed = false;
	bool accepted = false;
	bool uphill = false;
};

// Exchange one child of lower with lower's sibling. The same edge and child
// side undo the move, so uniform edge/side sampling gives symmetric proposals.
inline bool propose_three_subtree_rotation(TreeNode* lower, bool exchange_left,
                                           const FlatEdges& edges, bool connected,
                                           ThreeSubtreeRotation& proposal, bool verify_upper_connection = true) {
	assert(lower && lower->parent && lower->left_child && lower->right_child);
	proposal.lower = nullptr;
	auto* upper = lower->parent;
	const bool lower_is_left = upper->left_child == lower;
	auto* sibling = lower_is_left ? upper->right_child : upper->left_child;
	auto* exchanged = exchange_left ? lower->left_child : lower->right_child;
	auto* kept = exchange_left ? lower->right_child : lower->left_child;
	if (connected && !share_index(sibling->val, kept->val, edges))
		return false;
	if (exchange_left)
		contract_value(proposal.lower_value, sibling->val, kept->val, edges);
	else
		contract_value(proposal.lower_value, kept->val, sibling->val, edges);
	if (connected && verify_upper_connection && !share_index(proposal.lower_value, exchanged->val, edges))
		return false;
	if (lower_is_left)
		contract_value(proposal.upper_value, proposal.lower_value, exchanged->val, edges);
	else
		contract_value(proposal.upper_value, exchanged->val, proposal.lower_value, edges);
	assert(proposal.upper_value.flat_inds == upper->val.flat_inds);
	proposal.lower = lower;
	proposal.upper = upper;
	proposal.exchanged_child = exchanged;
	proposal.sibling = sibling;
	proposal.exchange_left = exchange_left;
	proposal.lower_is_left = lower_is_left;
	return true;
}

// Evaluate the affected ancestor path without changing any cached values.
// root must contain the proposal; all input aggregate caches must be current.
inline double rotation_cost(const ThreeSubtreeRotation& proposal, const TreeNode* root) {
	assert(proposal.lower);
	double cost = proposal.upper_value.contraction_cost;
	for (auto* node = proposal.upper; node != root; node = node->parent) {
		const auto* parent = node->parent;
		assert(parent);
		cost = parent->left_child == node ?
		           cost_domain::combine_cost(cost, parent->right_child->val.contraction_cost, parent->val.this_cost) :
		           cost_domain::combine_cost(parent->left_child->val.contraction_cost, cost, parent->val.this_cost);
	}
	return cost;
}

// Apply only the local change; cumulative ancestor caches need a later repair.
inline void apply_three_subtree_rotation(ThreeSubtreeRotation& proposal) {
	assert(proposal.lower);
	auto* lower = proposal.lower;
	auto* upper = proposal.upper;
	std::swap(lower->val, proposal.lower_value);
	std::swap(upper->val, proposal.upper_value);
	if (proposal.exchange_left)
		lower->set_left_child(proposal.sibling);
	else
		lower->set_right_child(proposal.sibling);
	if (proposal.lower_is_left)
		upper->set_right_child(proposal.exchanged_child);
	else
		upper->set_left_child(proposal.exchanged_child);
	proposal.lower = nullptr;
}


// Preserve root/frontier addresses and the internal-node pool. Ancestors above
// root are deliberately left to the enclosing optimizer. Consumes the proposal.
inline void apply_three_subtree_rotation(ThreeSubtreeRotation& proposal, TreeNode* root) {
	auto* upper = proposal.upper;
	apply_three_subtree_rotation(proposal);
	for (auto* node = upper; node != root;) {
		node = node->parent;
		assert(node);
		fix_node_cost(node);
	}
}

enum class RotationEnergy { global, local };

struct Rotation3Stats {
	std::size_t attempted = 0;
	std::size_t proposed = 0;
	std::size_t accepted = 0;
	std::size_t uphill_accepted = 0;

	Rotation3Stats& operator+=(const Rotation3Stats& other) {
		attempted += other.attempted;
		proposed += other.proposed;
		accepted += other.accepted;
		uphill_accepted += other.uphill_accepted;
		return *this;
	}
};

struct Rotation3Update {
	std::size_t step;
	double temperature;
	bool proposed;
	bool accepted;
	double current_cost;
};

// Energy is log10 of the supplied cost. A zero temperature
// accepts only non-increasing proposals.
inline double metropolis_probability(double current_cost, double proposed_cost, double temperature) {
	if (proposed_cost <= current_cost)
		return 1.;
	if (temperature == 0.)
		return 0.;
	const double delta = cost_domain::to_log(proposed_cost) - cost_domain::to_log(current_cost);
	return std::exp(-delta / temperature);
}

enum class RotationCostUpdate { eager, deferred };

inline Rotation3Result attempt_squeeze_rotation(TreeNode* lower, bool exchange_left,
        const FlatEdges& edges, bool connected, double allowance, RotationCostUpdate costs,
        TreeNode* root, const Squeeze& objective, int internal_count,
        std::int64_t& score, ThreeSubtreeRotation& scratch) {
	if (!propose_three_subtree_rotation(lower, exchange_left, edges, connected, scratch))
		return {};
	// The upper output and all ancestors keep their boundaries; only the lower rank changes.
	const auto old_weight = lower->val.this_weight, new_weight = scratch.lower_value.this_weight;
	const int delta = objective.node_score(new_weight, internal_count) -
	                  objective.node_score(old_weight, internal_count);
	if ((objective.over_ceiling(new_weight) && !objective.over_ceiling(old_weight)) ||
	    (delta > 0 && delta >= allowance))
		return {true, false, delta > 0};
	if (costs == RotationCostUpdate::eager)
		apply_three_subtree_rotation(scratch, root);
	else
		apply_three_subtree_rotation(scratch);
	score += delta;
	return {true, true, delta > 0};
}

// Selection and threshold sampling belong to the optimizer. Specialization
// shares the rotation mechanics without a runtime energy branch in the kernel.
template <RotationEnergy energy>
inline Rotation3Result attempt_rotation3(TreeNode* lower, bool exchange_left,
                                         const FlatEdges& edges, bool require_connected, double log_allowance,
                                         RotationCostUpdate costs, TreeNode* root) {
	assert(lower && lower->parent && lower->left_child && lower->right_child);
	assert(costs == RotationCostUpdate::deferred || root);
	assert(energy == RotationEnergy::local || root);
	auto* upper = lower->parent;
	const bool lower_is_left = upper->left_child == lower;
	auto* sibling = lower_is_left ? upper->right_child : upper->left_child;
	auto* exchanged = exchange_left ? lower->left_child : lower->right_child;
	auto* kept = exchange_left ? lower->right_child : lower->left_child;
	double lower_weight;
	double lower_cost;
	double upper_cost;
	if (!edges.has_hyperedges) {
		double bond = cost_domain::weight_identity();
		bool connected = false;
		auto i = sibling->val.flat_inds.begin(), j = kept->val.flat_inds.begin();
		while (i != sibling->val.flat_inds.end() && j != kept->val.flat_inds.end()) {
			if (*i < *j) ++i;
			else if (*j < *i) ++j;
			else {
				const double weight = edges.edge_weight[*i];
				cost_domain::accumulate_weight(bond, weight);
				connected |= cost_domain::has_connection(weight);
				++i;
				++j;
			}
		}
		if (require_connected && !connected)
			return {};
		lower_weight = cost_domain::contracted_weight(
		    sibling->val.this_weight, kept->val.this_weight, bond);
		lower_cost = cost_domain::contraction_cost_from_weights(
		    lower_weight, sibling->val.this_weight, kept->val.this_weight);
		upper_cost = cost_domain::contraction_cost_from_weights(
		    upper->val.this_weight, lower_weight, exchanged->val.this_weight);
	} else {
		// Allocation-free 3-way sorted scan over sibling, kept, and exchanged.
		// Any edge touching exchanged cannot close inside (sibling, kept), so
		// I(new_lower) \cap I(exchanged) == (I(sibling) \cup I(kept)) \cap I(exchanged).
		const auto& si = sibling->val.flat_inds;
		const auto& sc = sibling->val.flat_counts;
		const auto& ki = kept->val.flat_inds;
		const auto& kc = kept->val.flat_counts;
		const auto& ei = exchanged->val.flat_inds;
		const std::size_t sn = si.size(), kn = ki.size(), en = ei.size();
		std::size_t a = 0, b = 0, c = 0;
		double lower_shared = cost_domain::weight_identity();
		double lower_closed = cost_domain::weight_identity();
		double upper_shared = cost_domain::weight_identity();
		bool connected = false;
		while (a < sn || b < kn || c < en) {
			int e = std::numeric_limits<int>::max();
			if (a < sn && si[a] < e) e = si[a];
			if (b < kn && ki[b] < e) e = ki[b];
			if (c < en && ei[c] < e) e = ei[c];
			const bool in_s = a < sn && si[a] == e;
			const bool in_k = b < kn && ki[b] == e;
			const bool in_e = c < en && ei[c] == e;
			int cnt_sk = 0;
			if (in_s) cnt_sk += sc[a++];
			if (in_k) cnt_sk += kc[b++];
			if (in_e) ++c;
			const double weight = edges.edge_weight[e];
			if (in_s && in_k) {
				cost_domain::accumulate_weight(lower_shared, weight);
				connected |= cost_domain::has_connection(weight);
				if (cnt_sk == edges.edge_degree[e])
					cost_domain::accumulate_weight(lower_closed, weight);
			}
			if (in_e && (in_s || in_k))
				cost_domain::accumulate_weight(upper_shared, weight);
		}
		if (require_connected && !connected)
			return {};
		if constexpr (cost_domain::is_linear) {
			const double lower_cost_sqrt = sibling->val.this_weight * kept->val.this_weight / lower_shared;
			lower_weight = lower_cost_sqrt / lower_closed;
			lower_cost = lower_cost_sqrt * lower_cost_sqrt;
			const double upper_cost_sqrt = lower_weight * exchanged->val.this_weight / upper_shared;
			upper_cost = upper_cost_sqrt * upper_cost_sqrt;
		} else {
			lower_cost = sibling->val.this_weight + kept->val.this_weight - lower_shared;
			lower_weight = lower_cost - lower_closed;
			upper_cost = lower_weight + exchanged->val.this_weight - upper_shared;
		}
	}
	double before, after;
	if constexpr (energy == RotationEnergy::local) {
		before = cost_domain::combine_cost(lower->val.this_cost, upper->val.this_cost);
		after = cost_domain::combine_cost(lower_cost, upper_cost);
	} else {
		before = root->val.contraction_cost;
		const double lower_total = exchange_left ?
		    cost_domain::combine_cost(sibling->val.contraction_cost, kept->val.contraction_cost, lower_cost) :
		    cost_domain::combine_cost(kept->val.contraction_cost, sibling->val.contraction_cost, lower_cost);
		after = lower_is_left ?
		    cost_domain::combine_cost(lower_total, exchanged->val.contraction_cost, upper_cost) :
		    cost_domain::combine_cost(exchanged->val.contraction_cost, lower_total, upper_cost);
		// Evaluate the changed path without subtracting nearly equal total costs.
		for (auto* node = upper; node != root; node = node->parent) {
			auto* parent = node->parent;
			assert(parent);
			after = parent->left_child == node ?
			    cost_domain::combine_cost(after, parent->right_child->val.contraction_cost, parent->val.this_cost) :
			    cost_domain::combine_cost(parent->left_child->val.contraction_cost, after, parent->val.this_cost);
		}
	}
	const bool uphill = after > before;
	if (uphill && (log_allowance == 0. ||
	               cost_domain::to_log(after) - cost_domain::to_log(before) >= log_allowance))
		return {true, false, true};
	auto& lower_value = lower->val;
	lower_value.tensor_id = -1;
	lower_value.exact_free = false;
	lower_value.children_num = sibling->val.children_num + kept->val.children_num;
	lower_value.leaf_num = sibling->val.leaf_num + kept->val.leaf_num;
	lower_value.this_weight = lower_weight;
	lower_value.this_cost = lower_cost;
	fake_contract(sibling->val, kept->val, lower_value, edges);
	// Upper keeps the same boundary, weight and node counts. Aggregate caches
	// are repaired at observation boundaries or when the local SA batch ends.
	upper->val.this_cost = upper_cost;
	if (exchange_left)
		lower->set_left_child(sibling);
	else
		lower->set_right_child(sibling);
	if (lower_is_left)
		upper->set_right_child(exchanged);
	else
		upper->set_left_child(exchanged);
	if (costs == RotationCostUpdate::eager) {
		fix_node_cost(lower);
		for (auto* node = upper;; node = node->parent) {
			assert(node);
			fix_node_cost(node);
			if (node == root) break;
		}
	}
	return {true, true, uphill};
}

// Local energy needs only current this_cost values unless eager repair is requested.
inline Rotation3Result attempt_rotation3_local(TreeNode* lower, bool exchange_left,
                                               const FlatEdges& edges, bool connected, double log_allowance,
                                               RotationCostUpdate costs, TreeNode* root) {
	return attempt_rotation3<RotationEnergy::local>(lower, exchange_left, edges, connected, log_allowance, costs, root);
}

// Global energy always requires the window root and current aggregate caches.
// With deferred writeback the caller must repair them before the next attempt.
inline Rotation3Result attempt_rotation3(TreeNode* lower, bool exchange_left,
                                         const FlatEdges& edges, bool connected, double log_allowance,
                                         RotationCostUpdate costs, TreeNode* root) {
	return attempt_rotation3<RotationEnergy::global>(lower, exchange_left, edges, connected, log_allowance, costs, root);
}

} // namespace nestopt

#endif
