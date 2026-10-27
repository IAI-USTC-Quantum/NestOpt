#ifndef NESTOPT_OPTIMIZERS_COUNTED_HPP
#define NESTOPT_OPTIMIZERS_COUNTED_HPP

namespace nestopt {

// Optimizers that choose nested windows need counts relative to their own leaves.
class CountedOptimizer {
  public:
	template <typename Agent> void init(Agent& agent) const {
		agent.prepare_leaf_counts();
	}

	template <typename Agent> void finish(Agent& agent, typename Agent::Window* parent) const {
		if (parent)
			agent.restore_parent_leaf_counts(*parent);
	}
};

} // namespace nestopt

#endif
