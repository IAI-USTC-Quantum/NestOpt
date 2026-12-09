#pragma once

#include "nestopt/kernels/rotation3.hpp"
#include "nestopt/tree/io.hpp"

#include <random>

namespace nestopt::slice_sa {

struct CutExchange {
	int released = -1, sliced = -1;
	double before = 0., proposed = 0.;
	bool accepted = false;
};

// The fixed tree is loaded normally. Only bonds explicitly listed in temporary
// keep their indices while contributing dimension one to contraction costs.
class State {
	nestopt::Tree<> tree_;
	nestopt::FlatEdges real_;
	std::vector<int> temporary_;
	std::vector<nestopt::TreeNode*> candidates_;
	double log_multiplicity_ = 0.;
	struct TrialValue {
		TreeNode* node;
		double weight, local, total, peak;
	};
	std::vector<TrialValue> trial_;
	std::vector<std::size_t> stack_;

  public:
	State(const nestopt::TensorNetwork& network, const nestopt::CompactTree& fixed,
	      const std::vector<int>& temporary) : tree_(network), real_(tree_.flat_edges) {
		set_cuts(temporary);
		for (const auto& s : fixed.slices) {
			if (std::find(temporary.begin(), temporary.end(), s.edge) != temporary.end())
				throw std::invalid_argument("a bond cannot be both fixed and temporarily sliced");
			real_.edge_weight.at(s.edge) = nestopt::cost_domain::weight_identity();
			log_multiplicity_ += s.log_dimension;
		}
		tree_.load_tree(fixed);
		tree::traverse(tree_.tree, [&](auto* node) {
			if (!node->is_leaf() && node->parent) candidates_.push_back(node);
		});
	}

	// Change the cut on the current topology, including any accepted rotations.
	void set_cuts(const std::vector<int>& edges) {
		namespace cd = nestopt::cost_domain;
		auto weights = real_.edge_weight;
		double log_multiplicity = 0.;
		for (const auto& s : tree_.slices) log_multiplicity += s.log_dimension;
		for (int id : edges) {
			auto& weight = weights.at(id);
			if (!(weight > cd::weight_identity()))
				throw std::invalid_argument("invalid, repeated, unit-dimension or permanently sliced bond");
			log_multiplicity += cd::weight_score_to_log(weight);
			weight = cd::weight_identity();
		}
		temporary_ = edges;
		log_multiplicity_ = log_multiplicity;
		tree_.flat_edges.edge_weight = std::move(weights);
		for (auto* leaf : tree_.leaves) {
			auto& v = leaf->val;
			v.this_weight = cd::weight_identity();
			for (int id : v.flat_inds) cd::accumulate_weight(v.this_weight, tree_.flat_edges.edge_weight[id]);
			v.hist_max_weight = v.this_weight;
		}
		if (tree_.tree) tree::traverse(tree_.tree, [&](auto* node) {
			if (!node->is_leaf())
				nestopt::contract_value(node->val, node->left_child->val, node->right_child->val, tree_.flat_edges);
		});
	}

	std::size_t rotation_sites() const { return candidates_.size(); }
	const std::vector<int>& cuts() const { return temporary_; }

	nestopt::Rotation3Result attempt(std::size_t site, bool exchange_left, double log_allowance) {
		auto* lower = candidates_.at(site);
		auto* parent = lower->parent;
		auto* sibling = parent->left_child == lower ? parent->right_child : parent->left_child;
		auto* kept = exchange_left ? lower->right_child : lower->left_child;
		auto* exchanged = exchange_left ? lower->left_child : lower->right_child;
		if (!nestopt::share_index(kept->val, sibling->val, real_)) return {};
		// With two-ended bonds, exchanged must touch either half of the new lower node.
		if (!nestopt::share_index(exchanged->val, kept->val, real_) &&
		    !nestopt::share_index(exchanged->val, sibling->val, real_)) return {};
		// Both new contractions have passed the real-dimension test. The rotation
		// kernel uses only effective dimensions for its global Metropolis decision.
		return nestopt::attempt_rotation3(lower, exchange_left, tree_.flat_edges, false, log_allowance,
		                                  nestopt::RotationCostUpdate::eager, tree_.tree);
	}

	double log_total_cost() const {
		return nestopt::cost_domain::to_log(tree_.contraction_cost()) + log_multiplicity_;
	}

	// One symmetric proposal, without changing topology or edge IDs. A rejected
	// swap must leave even the numeric caches of the current state untouched.
	CutExchange try_exchange(std::size_t slot, int incoming, double log_allowance) {
		namespace cd = cost_domain;
		const int outgoing = temporary_.at(slot);
		const double wi = tree_.flat_edges.edge_weight.at(incoming), wo = real_.edge_weight[outgoing];
		if (!(wi > cd::weight_identity()))
			throw std::invalid_argument("replacement must be an uncut, non-unit bond");
		const double next_mult = log_multiplicity_ + (cd::weight_score_to_log(wi) - cd::weight_score_to_log(wo));
		trial_.clear();
		stack_.clear();
		tree::traverse(tree_.tree, [&](TreeNode* node) {
			// The boundary itself is independent of the two effective dimensions.
			double w = node->val.this_weight;
			if (contains_edge(node, incoming)) cd::remove_weight(w, wi);
			if (contains_edge(node, outgoing)) cd::accumulate_weight(w, wo);
			TrialValue v{node, w, cd::additive_zero(), cd::additive_zero(), w};
			if (!node->is_leaf()) {
				const auto& right = trial_[stack_.back()];
				stack_.pop_back();
				const auto& left = trial_[stack_.back()];
				stack_.pop_back();
				double local = node->val.this_cost;
				if (contains_edge(node->left_child, incoming) || contains_edge(node->right_child, incoming)) {
					if constexpr (cd::is_linear)
						local /= wi * wi;
					else
						local -= wi;
				}
				if (contains_edge(node->left_child, outgoing) || contains_edge(node->right_child, outgoing)) {
					if constexpr (cd::is_linear)
						local *= wo * wo;
					else
						local += wo;
				}
				v.local = local;
				v.total = cd::combine_cost(left.total, right.total, v.local);
				v.peak = std::max({w, left.peak, right.peak});
			}
			stack_.push_back(trial_.size());
			trial_.push_back(v);
		});
		CutExchange move{outgoing, incoming, log_total_cost(), cd::to_log(trial_.back().total) + next_mult};
		const double delta = move.proposed - move.before;
		move.accepted = delta <= 0. || delta < log_allowance;
		if (move.accepted) {
			for (const auto& v : trial_) {
				auto& n = v.node->val;
				n.this_weight = v.weight;
				n.this_cost = v.local;
				n.contraction_cost = v.total;
				n.hist_max_weight = v.peak;
			}
			tree_.flat_edges.edge_weight[outgoing] = wo;
			tree_.flat_edges.edge_weight[incoming] = cd::weight_identity();
			temporary_[slot] = incoming;
			log_multiplicity_ = next_mult;
		}
		return move;
	}

	nestopt::CompactTree snapshot() const {
		auto out = tree_.compact_tree();
		for (int id : temporary_)
			out.slices.push_back({id, nestopt::cost_domain::weight_score_to_log(real_.edge_weight[id])});
		return out;
	}
};

template <typename Engine, typename OnAccepted>
nestopt::Rotation3Stats rotate(State& state, std::size_t steps, double temperature, Engine& rng, OnAccepted accepted) {
	if (!std::isfinite(temperature) || temperature < 0.) throw std::invalid_argument("invalid SA temperature");
	nestopt::Rotation3Stats stats;
	stats.attempted = steps;
	if (state.rotation_sites() == 0) return stats;
	std::uniform_int_distribution<std::size_t> site(0, state.rotation_sites() - 1);
	std::bernoulli_distribution side(0.5);
	std::exponential_distribution<double> thermal(1.);
	for (std::size_t i = 0; i < steps; ++i) {
		const auto which = site(rng);
		const bool left = side(rng);
		const auto move = state.attempt(which, left, temperature == 0. ? 0. : temperature * thermal(rng));
		stats.proposed += move.proposed;
		stats.accepted += move.accepted;
		stats.uphill_accepted += move.accepted && move.uphill;
		if (move.accepted) accepted(i + 1);
	}
	return stats;
}

template <typename Engine>
nestopt::Rotation3Stats rotate(State& state, std::size_t steps, double temperature, Engine& rng) {
	return rotate(state, steps, temperature, rng, [](std::size_t) {});
}

} // namespace nestopt::slice_sa
