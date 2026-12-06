#ifndef NESTOPT_REFERENCE_OPTIMIZER_NESTED_HPP
#define NESTOPT_REFERENCE_OPTIMIZER_NESTED_HPP

#include "nestopt/reference_optimizer/local.hpp"
#include "nestopt/builders/random.hpp"

namespace nestopt {

struct NestedProgress {
	OptimizerEvent event;
	std::size_t step, window, trial;
	bool accepted;
	double before_cost, proposed_cost;
	double before_acceptance_cost, proposed_acceptance_cost;
};

// The builder and inner optimizer together solve the auxiliary contraction problem.
template <typename InnerOptimizer = LocalOptimizer<>, typename Builder = RandomBuilder,
          typename LatType = TensorNetwork, typename Expander = RandomExpander>
struct NestedOptimizer : CountedOptimizer {
	std::size_t size = 100, trial_count = 5;
	StopCondition stop{1000, {}};
	double accept_randomness = 0.01;
	std::optional<Squeeze> squeeze;
	AllPermuteCost transfer;
	Builder builder;
	InnerOptimizer inner;
	RandomRootChooser chooser;
	Expander expander;
	OptimizerIdentifier identifier;
	OptimizerCallbacks<NestedProgress, LatType> callbacks;
	// A step is one completed candidate attempt, whether accepted or rejected.
	std::size_t steps_run = 0, attempts = 0, windows_run = 0, accepted_count = 0;

	bool run(Agent<LatType>& agent, double, std::default_random_engine& rand) {
		if (size < 3 || trial_count == 0 || !std::isfinite(accept_randomness) || accept_randomness < 0.)
			throw std::invalid_argument("invalid nested optimizer size, trials or acceptance randomness");
		if (squeeze && transfer.enabled())
			throw std::invalid_argument("squeeze and transfer are alternative objectives");
		auto timer = stop.start();
		detail::CallbackClock clock;
		steps_run = attempts = windows_run = accepted_count = 0;
		agent.fix_cost(true);
		const auto& scope_nodes = *agent.view()->internal_nodes;
		const auto acceptance_cost = [&](double flops) { return transfer.enabled() ? transfer.score(scope_nodes) : flops; };
		const double initial = agent.tree_cost(), component = acceptance_cost(agent.component_cost());
		NestedProgress last{OptimizerEvent::start, 0, 0, 0, false, initial, initial, component, component};
		clock.report(callbacks, last, agent, identifier, true);
		const auto target = std::min(size, agent.view()->leaves->size());
		while (target > 2 && !stop.reached(steps_run, timer)) {
			if (agent.available_nodes(target).empty())
				break;
			auto [window, window_cost] = agent.choose_sub_window(chooser, expander, target, rand);
			const auto saved = agent.back_up(window);
			auto* root = agent.view()->root;
			const double before = acceptance_cost(root->val.contraction_cost), before_tree = agent.tree_cost();
			const auto before_width = squeeze ? squeeze->score(*window.internal_nodes) : 0;
			for (std::size_t trial = 1; trial <= trial_count && !stop.reached(steps_run, timer); ++trial) {
				if (trial == 1)
					++windows_run;
				Candidate candidate{*this};
				agent.optimize(window, candidate, window_cost, rand);
				agent.fix_ancestors(window);
				const double proposed = acceptance_cost(root->val.contraction_cost), proposed_tree = agent.tree_cost();
				const bool accepted = squeeze ? squeeze->score(*window.internal_nodes) <= before_width :
				    (proposed <= before || proposed <= cost_domain::random_threshold(before,
				        std::uniform_real_distribution<double>(0., accept_randomness)(rand)));
				steps_run = ++attempts;
				if (!accepted) {
					agent.restore(window, saved);
					agent.fix_ancestors(window);
				} else {
					++accepted_count;
				}
				last = {OptimizerEvent::update, steps_run, windows_run, trial, accepted, before_tree, proposed_tree, before, proposed};
				clock.report(callbacks, last, agent, identifier);
				if (accepted)
					break;
			}
		}
		agent.finish_connected_output();
		agent.fix_cost(true);
		last.event = OptimizerEvent::finish;
		clock.report(callbacks, last, agent, identifier, true);
		return accepted_count != 0;
	}

  private:
	struct Candidate : CountedOptimizer {
		NestedOptimizer& owner;
		explicit Candidate(NestedOptimizer& optimizer) : owner(optimizer) {}
		bool run(Agent<LatType>& agent, double, std::default_random_engine& rand) {
			agent.rebuild_window(owner.builder, rand);
			if constexpr (requires { owner.inner.identifier = owner.identifier; })
				owner.inner.identifier = owner.identifier;
			agent.optimize(*agent.view(), owner.inner, agent.window_cost(), rand);
			agent.fix_cost();
			return true;
		}
	};
};

} // namespace nestopt

#endif
