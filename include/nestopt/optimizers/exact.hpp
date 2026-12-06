#ifndef NESTOPT_OPTIMIZERS_EXACT_HPP
#define NESTOPT_OPTIMIZERS_EXACT_HPP

#include "nestopt/agent.hpp"
#include "nestopt/window/merge_writer.hpp"
#include "nestopt/window/weight.hpp"
#include "nestopt/kernels/exact/breadth_first.hpp"
#include "nestopt/kernels/exact/squeeze.hpp"
#include "nestopt/numeric/transfer_cost.hpp"

#include <limits>

namespace nestopt {

class ExactOptimizer {
  public:
	double randomness = 0.01;
	bool connected = true;
	std::optional<Squeeze> squeeze;
	AllPermuteCost transfer;
	detail::ExactDeadline deadline{};
	bool timed_out = false;

	// Exact does not choose nested windows; keep and update the caller's count layer.
	template <typename Agent> void init(Agent&) const noexcept {}
	template <typename Agent> void finish(Agent&, typename Agent::Window*) const noexcept {}

	// The caller supplies the window-only cost used as the cap; leaf aggregate caches are ignored.
	// Writeback maintains local values and counts, leaving all cumulative costs unchanged.
	// Recompute the cost or expand a fresh window when a new cap is needed.
	// Explicitly fix the enclosing window after a batch before reading aggregate costs.
	// Reuses all internal nodes without reordering window.internal_nodes.
	// False leaves the tree unchanged. Ancestors are never repaired here.
	template <typename LatType>
	bool run(Agent<LatType>& agent, double cost, std::default_random_engine& rand) {
		timed_out = false;
		agent.validate_connected(connected);
		auto& window = *agent.view();
		const auto& leaves = *window.leaves;
		const auto count = leaves.size();
		if (count >= std::numeric_limits<int>::digits ||
		    (count != 0 && (std::size_t{1} << count) > std::numeric_limits<int>::max() / count))
			throw std::invalid_argument("exact window exceeds the kernel's bitmask or table size");
		if (randomness < 0.)
			throw std::invalid_argument("exact randomness must not be negative");
		if (squeeze && transfer.enabled())
			throw std::invalid_argument("squeeze and transfer are alternative objectives");
#ifndef NDEBUG
		agent.validate();
#endif
		window.connected = window.connected && connected;
		// There is no alternative topology for one or two frontier leaves.
		if (count <= 2) {
			if (count == 2)
				window.root->val.leaf_num = leaves[0]->val.leaf_num + leaves[1]->val.leaf_num;
			return true;
		}

		const int size = static_cast<int>(count);
		reduce_weight(leaves, weight_, window.flat_edges);
		workspace_.deadline = deadline;
		try {
			detail::check_exact_deadline(deadline);
			if (squeeze)
				run_squeeze_dp(weight_, size, connected, *squeeze, rand, workspace_);
			else if (transfer.enabled()) {
				// The supplied cap is in FLOPs, not in the units of the joint search.
				const double cap = cost < 0. ? cost : transfer.score(*window.internal_nodes);
				run_breadth_first(weight_, size, connected, cap, randomness, rand, workspace_, transfer);
			} else
				run_breadth_first(weight_, size, connected, cost, randomness, rand, workspace_);
		} catch (const detail::ExactTimeLimit&) {
			timed_out = true;
			return false; // No merges have been written back.
		}
		const int full = workspace_.comb_size - 1;
		if (!workspace_.calculated[full])
			return false;

		merges_.clear();
		merges_.reserve(count - 1);
		emit_merge_records(merges_, workspace_.weight_rec, workspace_.left_child,
		                        workspace_.right_child, full);
		writer_.apply(window, leaves, merges_);
		agent.clear_available_nodes();
		return true;
	}

  private:
	std::vector<double> weight_;
	breadth_first_workspace workspace_;
	std::vector<MergeRecord> merges_;
	MergeWriter writer_;
};

} // namespace nestopt

#endif
