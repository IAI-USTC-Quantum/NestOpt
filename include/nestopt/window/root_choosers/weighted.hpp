#ifndef NESTOPT_WINDOW_ROOT_CHOOSERS_WEIGHTED_HPP
#define NESTOPT_WINDOW_ROOT_CHOOSERS_WEIGHTED_HPP

#include "nestopt/tree/node.hpp"

#include <cassert>
#include <cmath>
#include <random>
#include <vector>

namespace nestopt {

enum class RootWeight { flops, size };

namespace detail {

template <RootWeight Weight> class WeightedRootChooser {
  public:
	double weight_power = 2.;

	template <typename Window, typename RandomEngine>
	TreeNode* run(const Window& window, RandomEngine& rand) {
		return run(window.available_nodes(), rand);
	}

	// Applications may supply their own filtered candidate pool.
	template <typename RandomEngine>
	TreeNode* run(const std::vector<TreeNode*>& roots, RandomEngine& rand) {
		assert(!roots.empty() && std::isfinite(weight_power) && weight_power > 0.);
		weights_.clear();
		weights_.reserve(roots.size());
		for (auto* node : roots) {
			if constexpr (Weight == RootWeight::flops)
				weights_.push_back(cost_domain::to_log(node->val.this_cost));
			else
				weights_.push_back(cost_domain::weight_score_to_log(node->val.this_weight));
		}
		// Normalize in log space: probability is proportional to score^(1 / weight_power).
		const double max_weight = *std::max_element(weights_.begin(), weights_.end());
		for (auto& value : weights_)
			value = std::pow(10., (value - max_weight) / weight_power);
		return roots[std::discrete_distribution<std::size_t>(weights_.begin(), weights_.end())(rand)];
	}

  private:
	std::vector<double> weights_;
};

} // namespace detail
} // namespace nestopt

#endif
