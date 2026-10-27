#ifndef NESTOPT_NUMERIC_COST_DOMAIN_HPP
#define NESTOPT_NUMERIC_COST_DOMAIN_HPP

#include <cmath>

#ifndef TN_LINEAR_COST_DOMAIN
#include "nestopt/numeric/logsum.hpp"
#endif

namespace nestopt::cost_domain {

#ifdef TN_LINEAR_COST_DOMAIN
inline constexpr bool is_linear = true;
#else
inline constexpr bool is_linear = false;
#endif

inline double weight_from_log(double value) {
	if constexpr (is_linear)
		return std::pow(10., value * 0.5);
	else
		return value;
}

inline double cost_from_log(double value) {
	if constexpr (is_linear)
		return std::pow(10., value);
	else
		return value;
}

inline double to_log(double value) {
	if constexpr (is_linear)
		return value > 0. ? std::log10(value) : -10.;
	else
		return value;
}

inline double log_delta(double old_cost, double new_cost) {
	if constexpr (is_linear)
		return std::log10(new_cost / old_cost);
	else
		return new_cost - old_cost;
}

inline double weight_score_to_log(double value) {
	if constexpr (is_linear)
		return value > 0. ? 2. * std::log10(value) : 0.;
	else
		return value;
}

inline constexpr double additive_zero() {
	if constexpr (is_linear)
		return 0.;
	else
		return -10.;
}

// In LINEAR mode an absent edge is the multiplicative identity; in LOG mode it
// is zero log-weight.
inline constexpr double weight_identity() {
	if constexpr (is_linear)
		return 1.;
	else
		return 0.;
}

inline void accumulate_weight(double& value, double weight) {
	if constexpr (is_linear)
		value *= weight;
	else
		value += weight;
}

inline void accumulate_cost_edge(double& value, double weight) {
	if constexpr (is_linear)
		value *= weight * weight;
	else
		value += weight;
}

inline void remove_weight(double& value, double weight) {
	if constexpr (is_linear)
		value /= weight;
	else
		value -= weight;
}

inline bool has_connection(double weight) {
	if constexpr (is_linear)
		return weight > 1.0001;
	else
		return weight > 0.0001;
}

inline double combine_cost(double a, double b) {
#ifdef TN_LINEAR_COST_DOMAIN
	return a + b;
#else
	return exp_sum_log(a, b);
#endif
}

inline double combine_cost(double a, double b, double c) {
#ifdef TN_LINEAR_COST_DOMAIN
	return a + b + c;
#else
	return exp_sum_log3(a, b, c);
#endif
}

inline bool cost_less_equal(double lhs, double rhs) {
	if constexpr (is_linear)
		return lhs <= rhs * (1. + 1e-12);
	else
		return lhs <= rhs;
}

inline bool cost_strict_less(double lhs, double rhs) {
	if constexpr (is_linear)
		return lhs < rhs * (1. - 1e-12);
	else
		return lhs < rhs;
}

inline double contraction_cost_from_weights(double total_weight, double left_weight,
                                            double right_weight) {
	if constexpr (is_linear)
		return total_weight * left_weight * right_weight;
	else
		return (total_weight + left_weight + right_weight) * 0.5;
}

inline double contracted_weight(double left_weight, double right_weight, double edge_weight) {
	if constexpr (is_linear)
		return left_weight * right_weight / (edge_weight * edge_weight);
	else
		return left_weight + right_weight - 2. * edge_weight;
}

inline double pow10_small(double x) {
	constexpr double ln10 = 2.30258509299404568402;
	const double y = ln10 * x;
	return 1. + y + 0.5 * y * y;
}

inline void remove_internal_edge_from_contracted_weight(double& value, double edge_weight) {
	if constexpr (is_linear)
		value /= edge_weight * edge_weight;
	else
		value -= 2. * edge_weight;
}

inline double random_upper_bound(double base_cost, double random_log_width) {
	if constexpr (is_linear)
		return base_cost * pow10_small(random_log_width);
	else
		return base_cost + random_log_width;
}

inline double random_threshold(double base_cost, double random_log_draw) {
	if constexpr (is_linear)
		return base_cost * pow10_small(random_log_draw);
	else
		return base_cost + random_log_draw;
}

inline double cost_cap_slack_threshold(double base_cost, double slack_log) {
	if constexpr (is_linear)
		return base_cost * std::pow(10., slack_log);
	else
		return base_cost + slack_log;
}

} // namespace nestopt::cost_domain

#endif
