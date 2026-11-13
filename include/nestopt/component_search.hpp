#ifndef NESTOPT_COMPONENT_SEARCH_HPP
#define NESTOPT_COMPONENT_SEARCH_HPP

#include "nestopt/agent.hpp"

namespace nestopt {

// Remove internal outer products, then join component outputs smallest-first.
// Already separated component interiors stay intact. Preparation uses no RNG.
template <typename LatType>
bool prepare_connected_search(Agent<LatType>& agent, TreeWindow<LatType>& window,
                              std::default_random_engine&) {
	if (!agent.require_connected_output())
		return false;
	if (agent.state() != Agent<LatType>::State::idle || agent.component_scoped() ||
	    &window.owner() != &agent.tree() || window.root != agent.tree().tree)
		throw std::logic_error("prepare_connected_search requires an idle whole-tree Agent and window");
	bool repaired = false;
	if (!agent.tree().is_component_separated()) {
		agent.validate(window);
		const auto saved = agent.back_up(window);
		try {
			window.connected = detail::separate_components(window);
			agent.refresh_nodes(window);
			agent.validate_connected_tree();
		} catch (...) {
			agent.restore(window, saved);
			throw;
		}
		repaired = true;
	}
	auto roots = agent.tree().component_roots();
	if (roots.size() <= 1)
		return repaired;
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
		// Canonical frontier order breaks equal-size ties independently of the old top.
		ReuseContract merge{top.flat_edges, *top.internal_nodes};
		detail::join_component_outputs(*top.leaves, merge);
	} catch (...) {
		agent.restore(top, saved);
		agent.fix_ancestors(top);
		throw;
	}
	agent.refresh_nodes(window);
	window.connected = false;
	for (std::size_t i = 0; i < nodes.size(); ++i)
		if (nodes[i]->left_child != links[i].first || nodes[i]->right_child != links[i].second)
			return true;
	return repaired;
}

} // namespace nestopt

#endif
