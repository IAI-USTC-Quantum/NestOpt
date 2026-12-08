#ifndef NESTOPT_SLICE_SEARCH_HPP
#define NESTOPT_SLICE_SEARCH_HPP

#include "nestopt/component_search.hpp"
#include "nestopt/reference_optimizer/nested.hpp"

namespace nestopt::slicing {

struct Settings {
	std::size_t attempts = 600, inner_steps = 25000, screen_steps = 10000;
};

struct Solution {
	CompactTree tree;
	double per_slice, total; // log10 scalar multiplications
};

inline Solution scored(CompactTree order, double cost) {
	double total = cost;
	for (auto cut : order.slices) total += cut.log_dimension;
	return {std::move(order), cost, total};
}

inline Solution measure(const Tree<>& tree) {
	return scored(tree.compact_tree(), cost_domain::to_log(tree.contraction_cost()));
}

inline Solution evaluate(const TensorNetwork& net, const CompactTree& order) {
	Tree<> tree(net);
	tree.load_tree(order);
	return scored(order, cost_domain::to_log(tree.contraction_cost()));
}

inline bool improves(const Solution& a, const Solution& b) {
	return a.total < b.total - 1.e-12;
}

template <class Optimizer>
Solution optimize(const TensorNetwork& net, const Solution& initial, Optimizer& optimizer,
                  std::default_random_engine& rng) {
	Tree<> tree(net);
	tree.load_tree(initial.tree);
	Agent<> agent;
	agent.work_on(tree);
	agent.set_require_connected_output(true);
	auto whole = tree.global_window();
	prepare_connected_search(agent, whole, rng);
	for (auto* root : tree.component_roots()) {
		agent.work_on(tree, root);
		auto w = tree.component_window(root);
		if (w.leaves->size() < 3) continue;
		double cost = root->val.contraction_cost;
		auto best = agent.back_up(w);
		optimizer.callbacks.output = [&](const auto&, const Agent<>& current, const auto&) {
			if (root->val.contraction_cost < cost) {
				cost = root->val.contraction_cost;
				best = current.back_up(w);
			}
		};
		agent.optimize(w, optimizer, w.window_cost(), rng);
		optimizer.callbacks.output = {};
		agent.restore(w, best);
		agent.fix_ancestors(w);
	}
	tree.fix_cost();
	auto candidate = measure(tree);
	return improves(candidate, initial) ? std::move(candidate) : initial;
}

inline Solution nlo(const TensorNetwork& net, const Solution& start, const Settings& cfg,
                    std::default_random_engine& rng) {
	NestedOptimizer<> optimizer;
	optimizer.size = 100;
	optimizer.inner.size = 6;
	optimizer.inner.stop.max_steps = cfg.inner_steps;
	optimizer.stop.max_steps = cfg.attempts;
	return optimize(net, start, optimizer, rng);
}

inline Solution add_cut(const TensorNetwork& net, const Solution& current, const Settings& cfg,
                        std::default_random_engine& rng) {
	Tree<> tree(net);
	tree.load_tree(current.tree);
	Agent<> agent;
	agent.work_on(tree);
	agent.slice();
	return nlo(net, measure(tree), cfg, rng);
}

inline Solution drop_cut(const TensorNetwork& net, const Solution& current, const Settings& cfg,
                         std::default_random_engine& rng) {
	std::optional<Solution> best;
	for (std::size_t i = 0; i < current.tree.slices.size(); ++i) {
		auto trial = current.tree;
		trial.slices.erase(trial.slices.begin() + i);
		auto candidate = evaluate(net, trial);
		if (!best || improves(candidate, *best)) best = std::move(candidate);
	}
	if (!best) throw std::invalid_argument("cannot remove a bond from an unsliced tree");
	return nlo(net, *best, cfg, rng);
}

inline Solution adjust(const TensorNetwork& net, Solution current, const Settings& cfg,
                       std::default_random_engine& rng) {
	LocalOptimizer<> lo;
	lo.size = 12;
	lo.stop.max_steps = cfg.screen_steps;
	bool improved;
	do {
		improved = false;
		for (std::size_t i = 0; i < current.tree.slices.size(); ++i) {
			auto uncut = current.tree;
			const int previous = uncut.slices[i].edge;
			uncut.slices.erase(uncut.slices.begin() + i);
			Tree<> trial(net);
			trial.load_tree(uncut);
			std::vector<std::pair<long double, int>> ranked;
			visit_slice_scores(slice_nodes(trial.tree), trial.flat_edges, [&](int id, long double score) {
				if (id != previous) ranked.emplace_back(score, id);
			});
			const auto count = std::min<std::size_t>(10, ranked.size());
			std::partial_sort(ranked.begin(), ranked.begin() + count, ranked.end());
			std::optional<Solution> screened;
			for (std::size_t j = 0; j < count; ++j) {
				auto proposal = current.tree;
				const int id = ranked[j].second;
				proposal.slices[i] = {id, cost_domain::weight_score_to_log(trial.flat_edges.edge_weight[id])};
				auto candidate = optimize(net, evaluate(net, proposal), lo, rng);
				if (!screened || improves(candidate, *screened)) screened = std::move(candidate);
			}
			if (screened) {
				auto candidate = nlo(net, *screened, cfg, rng);
				if (improves(candidate, current)) {
					current = std::move(candidate);
					improved = true;
				}
			}
		}
	} while (improved);
	return current;
}

// Only read the completed fixed-count pass when proposing to adjacent counts.
// A winner travelling through two counts therefore requires two rounds.
inline std::vector<Solution> envelope_round(const TensorNetwork& net, const std::vector<Solution>& previous,
                                            const Settings& cfg, std::default_random_engine& rng) {
	std::vector<Solution> adjusted;
	adjusted.reserve(previous.size());
	for (const auto& start : previous) {
		std::default_random_engine independent(rng());
		adjusted.push_back(adjust(net, start, cfg, independent));
	}
	auto next = adjusted;
	auto offer = [&](std::size_t i, Solution candidate) {
		if (improves(candidate, next[i])) next[i] = std::move(candidate);
	};
	for (std::size_t i = 0; i < adjusted.size(); ++i) {
		std::default_random_engine down(rng()), up(rng());
		if (i > 0) offer(i - 1, drop_cut(net, adjusted[i], cfg, down));
		if (i + 1 < adjusted.size()) offer(i + 1, add_cut(net, adjusted[i], cfg, up));
	}
	return next;
}

} // namespace nestopt::slicing
#endif
