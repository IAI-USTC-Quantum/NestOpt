#ifndef NESTOPT_KERNELS_EXACT_SQUEEZE_HPP
#define NESTOPT_KERNELS_EXACT_SQUEEZE_HPP

#include "nestopt/kernels/exact/breadth_first.hpp"
#include "nestopt/numeric/squeeze.hpp"

namespace nestopt {

inline void run_squeeze_dp_core(int size, bool connected, const Squeeze& objective,
                                std::default_random_engine& rand, breadth_first_workspace& w) {
	for (int total = 1; total < w.comb_size; ++total) {
		if ((total & 127) == 0) detail::check_exact_deadline(w.deadline);
		const int first = total & -total;
		if (total == first) {
			w.cost_total_rec[total] = 0.; // Frozen frontier tensors are not new intermediates.
			continue;
		}
		if (connected && !check_connected(total, w.neighbor.data())) continue;
		const int rest = total ^ first;
		const int own = objective.node_score(w.weight_rec[total], size - 1);
		int ties = 0, checked = 0;
		for (int b = rest; b; b = (b - 1) & rest) {
			if (w.deadline && (++checked & 1023) == 0) detail::check_exact_deadline(w.deadline);
			const int a = total ^ b;
			if (!w.calculated[a] || !w.calculated[b]) continue;
			// Since total, a, b are connected, a and b share at least one edge.
			const double score = w.cost_total_rec[a] + w.cost_total_rec[b] + own;
			if (ties && score > w.cost_total_rec[total]) continue;
			if (!ties || score < w.cost_total_rec[total]) ties = 0;
			// Equal-score rearrangements can expose a different bottleneck in the next window.
			if (++ties == 1 || std::uniform_int_distribution<int>(1, ties)(rand) == 1) {
				w.cost_total_rec[total] = score;
				w.left_child[total] = a;
				w.right_child[total] = b;
			}
		}
		w.calculated[total] = ties != 0;
	}
}

inline void run_squeeze_dp(const std::vector<double>& weight, int size, bool connected,
                           const Squeeze& objective, std::default_random_engine& rand,
                           breadth_first_workspace& w) {
	w.reset(size);
	precompute_weight_rec(weight, size, w.comb_size, w.incident_sum, w.weight_rec);
	if (connected)
		build_neighbor_masks(weight, size, w.comb_size, w.neighbor);
	run_squeeze_dp_core(size, connected, objective, rand, w);
}

inline void run_squeeze_dp(const WindowWeights& weights, bool connected,
                           const Squeeze& objective, std::default_random_engine& rand,
                           breadth_first_workspace& w) {
	w.reset(weights.size);
	precompute_hyperedge_tables(weights, w);
	if (connected)
		build_neighbor_masks(weights, w.comb_size, w.neighbor);
	run_squeeze_dp_core(weights.size, connected, objective, rand, w);
}

} // namespace nestopt

#endif
