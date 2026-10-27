#ifndef NESTOPT_WINDOW_ROOT_CHOOSERS_RANDOM_HPP
#define NESTOPT_WINDOW_ROOT_CHOOSERS_RANDOM_HPP

#include "nestopt/tree/node.hpp"

#include <random>

namespace nestopt {

struct RandomRootChooser {
	// TreeWindow supplies a nonempty candidate list.
	template <typename Window, typename RandomEngine>
	TreeNode* run(const Window& window, RandomEngine& rand) const {
		const auto& nodes = window.available_nodes();
		return nodes[std::uniform_int_distribution<std::size_t>(0, nodes.size() - 1)(rand)];
	}
};

} // namespace nestopt

#endif
