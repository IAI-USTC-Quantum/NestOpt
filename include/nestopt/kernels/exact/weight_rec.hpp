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
	// Dense packed layout: row i uses 2^(size - 1 - i) contiguous entries at offset
	// comb_size - (1 << (size - i)). Total size is comb_size - 1 (32 KB for size=12 vs 393 KB).
	if (static_cast<int>(incident_sum.size()) < comb_size)
		incident_sum.resize(comb_size);
	auto* incident_data = incident_sum.data();
	auto* weight_rec_data = weight_rec.data();
	const auto* weight_data = weight.data();
	weight_rec_data[0] = cost_domain::weight_identity();
	int row_offsets[32];
	double inv_sq_buf[32];
	int offset = 0;
	for (int i = 0; i < size; ++i) {
		row_offsets[i] = offset;
		auto* row = incident_data + offset;
		const auto* weight_row = weight_data + i * size;
		const int rem = size - i - 1;
		const int row_len = 1 << rem;
		row[0] = cost_domain::weight_identity();
		if constexpr (cost_domain::is_linear) {
			for (int k = 0; k < rem; ++k) {
				const double w = weight_row[i + 1 + k];
				inv_sq_buf[k] = 1. / (w * w);
			}
			for (int k = 0; k < rem; ++k) {
				const int step = 1 << k;
				const double factor = inv_sq_buf[k];
				for (int m = 0; m < step; ++m)
					row[step + m] = row[m] * factor;
			}
		} else {
			for (int k = 0; k < rem; ++k)
				inv_sq_buf[k] = 2. * weight_row[i + 1 + k];
			for (int k = 0; k < rem; ++k) {
				const int step = 1 << k;
				const double delta = inv_sq_buf[k];
				for (int m = 0; m < step; ++m)
					row[step + m] = row[m] + delta;
			}
		}
		offset += row_len;
	}
	for (int mask = 1; mask < comb_size; ++mask) {
		const int i = __builtin_ctz(mask);
		const int rest = mask & (mask - 1);
		const auto* row = incident_data + row_offsets[i];
		if constexpr (cost_domain::is_linear)
			weight_rec_data[mask] =
			    weight_rec_data[rest] * weight_data[i * (size + 1)] * row[rest >> (i + 1)];
		else
			weight_rec_data[mask] =
			    weight_rec_data[rest] + weight_data[i * (size + 1)] - row[rest >> (i + 1)];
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
