#include "run_common.hpp"
#include "nestopt/window/expanders/random.hpp"
#include "nestopt/optimizers/exact.hpp"
#include "nestopt/window/root_choosers/random.hpp"
#include <option/option.hpp>

#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <random>
#include <stdexcept>

namespace ct = nestopt;

namespace {

OPTION::Option read_options(const char* path) {
	auto option = example::read_options(path, {
	    {"size_0", 6}, {"step_0", 25000}, {"size_1", 100}, {"step_1", 1000}, {"optimizer_trial", 5},
	    {"accept_randomness", 0.01}, {"preprocess", std::string("aggressive")}});
	if (option.get<int>("size_1") < option.get<int>("size_0"))
		throw std::invalid_argument("size_1 must be at least size_0");
	if (option.get<int>("step_1") < 0 || option.get<int>("optimizer_trial") < 1)
		throw std::invalid_argument("step_1 must be nonnegative; optimizer_trial must be positive");
	example::validate_nonnegative(option, {"accept_randomness"});
	return option;
}

// This is application policy, not part of the atomic tree/window library.
struct InnerOptimizer : ct::CountedOptimizer {
	nestopt::RandomBuilder builder{};
	ct::RandomRootChooser chooser;
	ct::RandomExpander expander;
	ct::ExactOptimizer exact;
	std::size_t size;
	int steps;

	explicit InnerOptimizer(const OPTION::Option& option)
	    : size(option.get<int>("size_0")), steps(option.get<int>("step_0")) {
		exact.randomness = option.get<double>("randomness");
		exact.connected = option.get<bool>("exact_connected");
	}

	bool run(ct::Agent<>& agent, double, std::default_random_engine& rand) {
		agent.rebuild_window(builder, rand);
		for (int step = 0; step < steps; ++step) {
			auto [sub_window, cost] = agent.choose_sub_window(chooser, expander, size, rand);
			agent.optimize(sub_window, exact, cost, rand);
		}
		// Repair once for the whole batch, before returning to the parent's count layer.
		agent.fix_cost();
		// Acceptance belongs to the outer optimizer.
		return true;
	}
};

struct OuterOptimizer : ct::CountedOptimizer {
	ct::RandomRootChooser chooser;
	ct::RandomExpander expander;
	InnerOptimizer inner;
	std::ostream& curve;
	std::size_t size;
	int steps;
	int trial_count;
	double accept_randomness;
	double time_limit_s;
	int steps_run = 0;
	int accepted_count = 0;
	int attempts = 0;

	OuterOptimizer(const OPTION::Option& option, std::ostream& output)
	    : inner(option), curve(output), size(option.get<int>("size_1")), steps(option.get<int>("step_1")),
	      trial_count(option.get<int>("optimizer_trial")), accept_randomness(option.get<double>("accept_randomness")),
	      time_limit_s(option.get<double>("time_limit_s")) {}

	bool run(ct::Agent<>& agent, double, std::default_random_engine& rand) {
		accepted_count = 0;
		attempts = 0;
		steps_run = 0;
		curve << std::setprecision(17)
		      << "outer_step,trial,accepted,before_cost_log10,proposed_cost_log10,"
		         "cost_log10,weight_log10,elapsed_s\n";
		const double initial_cost = ct::cost_domain::to_log(agent.tree_cost());
		curve << "0,0,0," << initial_cost << ',' << initial_cost << ',' << initial_cost
		      << ',' << std::log10(agent.tree_memory()) << ",0\n";

		const auto start = std::chrono::steady_clock::now();
		for (int step = 1; step <= steps; ++step) {
			auto [window, window_cost] = agent.choose_sub_window(chooser, expander, size, rand);
			const auto saved = agent.back_up(window);
			const double before = agent.tree_cost();
			for (int trial = 1; trial <= trial_count; ++trial) {
				agent.optimize(window, inner, window_cost, rand);
				agent.fix_ancestors(window);
				const double proposed = agent.tree_cost();
				const bool accepted = accept(before, proposed, rand);
				++attempts;
				if (!accepted) {
					agent.restore(window, saved);
					agent.fix_ancestors(window);
				} else {
					++accepted_count;
				}
				const double elapsed = std::chrono::duration<double>(
				    std::chrono::steady_clock::now() - start).count();
				curve << step << ',' << trial << ',' << accepted << ','
				      << ct::cost_domain::to_log(before) << ','
				      << ct::cost_domain::to_log(proposed) << ','
				      << ct::cost_domain::to_log(accepted ? proposed : before) << ','
				      << std::log10(agent.tree_memory())
				      << ',' << elapsed << '\n' << std::flush;
				if (accepted)
					break;
			}
			steps_run = step;
			if (time_limit_s > 0. &&
			    std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count() >= time_limit_s)
				break;
		}
		return accepted_count > 0;
	}

	bool accept(double before, double proposed, std::default_random_engine& rand) const {
		if (proposed <= before)
			return true;
		const double draw = std::uniform_real_distribution<double>(0., accept_randomness)(rand);
		return proposed <= ct::cost_domain::random_threshold(before, draw);
	}
};

example::Result run(const OPTION::Option& option, std::ostream& curve) {
	std::default_random_engine rand(option.get<int>("seed"));
	ct::Agent agent;
	auto tree = example::initialize_tree(agent, option, rand);
	if (!tree->tree)
		throw std::invalid_argument("the two-level example requires a nonempty tensor network");
	auto window = tree->preprocessed_window();
	OuterOptimizer outer(option, curve);
	agent.optimize(window, outer, window.window_cost(), rand);
	tree->validate();
	std::cerr << "completed: outer_windows=" << outer.steps_run << " trials=" << outer.attempts
	          << " accepted=" << outer.accepted_count << " refused=" << outer.attempts - outer.accepted_count
	          << " final_cost_log10=" << std::setprecision(17)
	          << ct::cost_domain::to_log(agent.tree_cost()) << '\n';
	auto compact_tree = agent.compact_tree();
	return {std::move(tree), std::move(compact_tree)};
}

} // namespace

int main(int argc, char** argv) {
	try {
		if (argc > 2)
			throw std::invalid_argument("usage: two_level.out [option_file]");
		const auto option = read_options(argc == 2 ? argv[1] : "examples/two_level.option");
		const auto prefix = option.get<std::string>("output_prefix");
		std::cerr << "domain=" << (ct::cost_domain::is_linear ? "LINEAR" : "LOG") << '\n' << option;
		auto curve = example::output_file(prefix + ".csv");
		auto result = run(option, curve);
		curve.close();
		example::write_result(option, result);
	} catch (const std::exception& error) {
		std::cerr << "two_level: " << error.what() << '\n';
		return 1;
	}
}
