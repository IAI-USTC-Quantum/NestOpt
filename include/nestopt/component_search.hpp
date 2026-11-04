#ifndef NESTOPT_COMPONENT_SEARCH_HPP
#define NESTOPT_COMPONENT_SEARCH_HPP

#include "nestopt/agent.hpp"
#include "nestopt/builders/greedy.hpp"

namespace nestopt {

namespace detail {

struct ComponentMergeOptimizer {
	template <typename Agent> void init(Agent&) const noexcept {}
	template <typename Agent> void finish(Agent&, typename Agent::Window*) const noexcept {}
	template <typename Agent>
	bool run(Agent& agent, double, std::default_random_engine& rand) {
		agent.rebuild_window(GreedyBuilder{}, rand);
		return true;
	}
};

} // namespace detail

// Prepare the fixed top-level merges before searching connected components.
// No connected subtree is entered, and the deterministic builder uses no RNG.
template <typename LatType>
bool prepare_connected_search(Agent<LatType>& agent, TreeWindow<LatType>& window,
                              std::default_random_engine& rand) {
	if (!agent.connected_nodes_only())
		return false;
	if (agent.state() != Agent<LatType>::State::idle || agent.component_scoped() ||
	    &window.owner() != &agent.tree() || window.root != agent.tree().tree)
		throw std::logic_error("prepare_connected_search requires an idle whole-tree Agent and window");
	agent.validate_connected_tree();
	auto roots = agent.tree().component_roots();
	if (roots.size() <= 1)
		return false;
	TreeWindow<LatType> top(agent.tree(), window.root, std::move(roots));
	// Do not cross a caller's opaque frontier while reorganizing the top.
	const std::unordered_set<TreeNode*> available(window.internal_nodes->begin(), window.internal_nodes->end());
	for (auto* node : *top.internal_nodes)
		if (!available.contains(node))
			throw std::invalid_argument("whole-tree frontier hides a cross-component merge");
	const auto nodes = *top.internal_nodes;
	std::vector<std::pair<TreeNode*, TreeNode*>> links;
	for (auto* node : nodes)
		links.emplace_back(node->left_child, node->right_child);
	const auto saved = agent.back_up(top);
	try {
		detail::ComponentMergeOptimizer merge;
		agent.optimize(top, merge, top.window_cost(), rand);
	} catch (...) {
		agent.restore(top, saved);
		agent.fix_ancestors(top);
		throw;
	}
	agent.refresh_nodes(window);
	for (std::size_t i = 0; i < nodes.size(); ++i)
		if (nodes[i]->left_child != links[i].first || nodes[i]->right_child != links[i].second)
			return true;
	return false;
}

} // namespace nestopt

#endif
