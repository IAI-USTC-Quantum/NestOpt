#ifndef NESTOPT_KERNELS_EXACT_WEIGHT_REC_HPP
#define NESTOPT_KERNELS_EXACT_WEIGHT_REC_HPP

#include "nestopt/numeric/cost_domain.hpp"
#include "nestopt/kernels/exact/weight_rec_small_linear.hpp"
#include "nestopt/kernels/exact/weight_rec_small.hpp"
#include <vector>

namespace nestopt {

inline void precompute_weight_rec_generic(const std::vector<double>& weight, int size,
                                          int comb_size, std::vector<double>& incident_sum,
                                          std::vector<double>& weight_rec) {
	auto* incident_data = incident_sum.data();
	auto* weight_rec_data = weight_rec.data();
	const auto* weight_data = weight.data();
	weight_rec_data[0] = cost_domain::weight_identity();
	auto* incident_row = incident_data;
	const auto* weight_row = weight_data;
	for (int i = 0; i < size; ++i, incident_row += comb_size, weight_row += size) {
		incident_row[0] = cost_domain::weight_identity();
		for (int dense_mask = 1; dense_mask < (1 << (size - i - 1)); ++dense_mask) {
			int j = i + 1 + __builtin_ctz(dense_mask);
			int rest = (dense_mask & (dense_mask - 1)) << (i + 1);
			int mask = dense_mask << (i + 1);
			if constexpr (cost_domain::is_linear)
				incident_row[mask] = incident_row[rest] * weight_row[j] * weight_row[j];
			else
				incident_row[mask] = incident_row[rest] + 2. * weight_row[j];
		}
	}
	for (int mask = 1; mask < comb_size; ++mask) {
		int i = __builtin_ctz(mask);
		int rest = mask & (mask - 1);
		const auto* incident_row = incident_data + i * comb_size;
		if constexpr (cost_domain::is_linear)
			weight_rec_data[mask] =
			    weight_rec_data[rest] * weight_data[i * (size + 1)] / incident_row[rest];
		else
			weight_rec_data[mask] =
			    weight_rec_data[rest] + weight_data[i * (size + 1)] - incident_row[rest];
	}
}

inline void precompute_weight_rec(const std::vector<double>& weight, int size, int comb_size,
                                  std::vector<double>& incident_sum,
                                  std::vector<double>& weight_rec) {
	switch (size) {
	case 3:
		if constexpr (cost_domain::is_linear)
			precompute_weight_rec_size3_linear(weight, weight_rec);
		else
			precompute_weight_rec_size3(weight, weight_rec);
		break;
	case 4:
		if constexpr (cost_domain::is_linear)
			precompute_weight_rec_size4_linear(weight, weight_rec);
		else
			precompute_weight_rec_size4(weight, weight_rec);
		break;
	case 5:
		if constexpr (cost_domain::is_linear)
			precompute_weight_rec_size5_linear(weight, weight_rec);
		else
			precompute_weight_rec_size5(weight, weight_rec);
		break;
	case 6:
		if constexpr (cost_domain::is_linear)
			precompute_weight_rec_size6_linear(weight, weight_rec);
		else
			precompute_weight_rec_size6(weight, weight_rec);
		break;
	case 7:
		if constexpr (cost_domain::is_linear)
			precompute_weight_rec_size7_linear(weight, weight_rec);
		else
			precompute_weight_rec_size7(weight, weight_rec);
		break;
	case 8:
		if constexpr (cost_domain::is_linear)
			precompute_weight_rec_size8_linear(weight, weight_rec);
		else
			precompute_weight_rec_size8(weight, weight_rec);
		break;
	default:
		precompute_weight_rec_generic(weight, size, comb_size, incident_sum, weight_rec);
		break;
	}
}

} // namespace nestopt

#endif
