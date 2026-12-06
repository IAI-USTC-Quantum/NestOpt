#ifndef NESTOPT_NUMERIC_SQUEEZE_HPP
#define NESTOPT_NUMERIC_SQUEEZE_HPP

#include "nestopt/numeric/cost_domain.hpp"

#include <cmath>
#include <cstdint>
#include <numbers>
#include <stdexcept>

namespace nestopt {

// First minimize the number above the ceiling, then the number above the target.
// On a feasible starting tree each score unit is one over-target intermediate.
class Squeeze {
  public:
	Squeeze(double target_log2, double ceiling_log2) {
		if (!(target_log2 >= 0. && ceiling_log2 >= target_log2 &&
		      std::isfinite(ceiling_log2)))
			throw std::invalid_argument("squeeze requires 0 <= target <= ceiling");
		const auto threshold = [](double bits) {
			return cost_domain::weight_from_log((bits + 1e-8) * std::numbers::ln2 / std::numbers::ln10);
		};
		target_ = threshold(target_log2);
		ceiling_ = threshold(ceiling_log2);
	}

	bool over_target(double weight) const { return weight > target_; }
	bool over_ceiling(double weight) const { return weight > ceiling_; }
	int node_score(double weight, int internal_count) const {
		return int(over_target(weight)) + (internal_count + 1) * int(over_ceiling(weight));
	}
	template <typename Nodes> std::int64_t score(const Nodes& nodes) const {
		std::int64_t result = 0;
		for (const auto* node : nodes)
			result += node_score(node->val.this_weight, static_cast<int>(nodes.size()));
		return result;
	}

  private:
	double target_, ceiling_;
};

} // namespace nestopt

#endif
