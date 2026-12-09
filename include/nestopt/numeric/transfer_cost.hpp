#ifndef NESTOPT_NUMERIC_TRANSFER_COST_HPP
#define NESTOPT_NUMERIC_TRANSFER_COST_HPP

#include "nestopt/numeric/cost_domain.hpp"
#include <limits>
#include <stdexcept>

namespace nestopt {

// F counts scalar multiplications. Alpha is measured in multiplications per
// transferred element; sizes in LINEAR kernels are stored as square roots.
class AllPermuteCost {
  public:
	explicit AllPermuteCost(double alpha = 0.) : alpha_(alpha) {
		if (!(alpha >= 0. && alpha <= std::numeric_limits<double>::max()))
			throw std::invalid_argument("transfer alpha must be finite and nonnegative");
		if constexpr (!cost_domain::is_linear)
			if (enabled()) log_alpha_ = std::log10(alpha);
	}
	bool enabled() const { return alpha_ != 0.; }

	static double transfer(double out, double left, double right) {
		if constexpr (cost_domain::is_linear)
			return 3. * (left * left + right * right) + out * out;
		else {
			constexpr double log3 = 0.47712125471966244;
			return cost_domain::combine_cost(left + log3, right + log3, out);
		}
	}

	double combine(double flops, double traffic) const {
		if (!enabled()) return flops;
		if constexpr (cost_domain::is_linear) return flops + alpha_ * traffic;
		else return cost_domain::combine_cost(flops, log_alpha_ + traffic);
	}

	double operator()(double out, double left, double right) const {
		return combine(cost_domain::contraction_cost_from_weights(out, left, right),
		               transfer(out, left, right));
	}

	template <typename Nodes> double score(const Nodes& nodes) const {
		double total = cost_domain::additive_zero();
		for (const auto* n : nodes)
			total = cost_domain::combine_cost(total, combine(n->val.this_cost,
			    transfer(n->val.this_weight, n->left_child->val.this_weight,
			             n->right_child->val.this_weight)));
		return total;
	}

  private:
	double alpha_, log_alpha_ = 0.;
};

} // namespace nestopt

#endif
