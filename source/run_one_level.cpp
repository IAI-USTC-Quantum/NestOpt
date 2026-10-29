#include "run_common.hpp"
#include "nestopt/window/expanders/random.hpp"
#include "nestopt/optimizers/exact.hpp"
#include "nestopt/window/root_choosers/random.hpp"
#include <option/option.hpp>
#include <timer/periodic_timer.hpp>

#include <algorithm>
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
	    {"size_0", 16}, {"step_0", 10000}, {"log_interval_s", 0.1},
	    {"preprocess", std::string("aggressive")}});
	example::validate_nonnegative(option, {"log_interval_s"});
	if (option.get<double>("log_interval_s") == 0.)
		throw std::invalid_argument("log_interval_s must be positive");
	return option;
}

struct OneLevelOptimizer : ct::CountedOptimizer {
	ct::RandomRootChooser chooser;
	ct::RandomExpander expander;
	ct::ExactOptimizer exact;
	std::ostream& curve;
	std::size_t size;
	int steps;
	TIMER::PeriodicTimer log_timer;
	double time_limit_s;
	int steps_run = 0;
	int solved_windows = 0;

	OneLevelOptimizer(const OPTION::Option& option, std::ostream& output)
	    : curve(output), size(option.get<int>("size_0")), steps(option.get<int>("step_0")),
	      log_timer(option.get<double>("log_interval_s")), time_limit_s(option.get<double>("time_limit_s")) {
		exact.randomness = option.get<double>("randomness");
		exact.connected = option.get<bool>("exact_connected");
	}

	bool run(ct::Agent<>& agent, double, std::default_random_engine& rand) {
		steps_run = 0;
		solved_windows = 0;
		curve << std::setprecision(17) << "step,cost_log10,weight_log10,elapsed_s\n";
		write_curve(agent, 0, 0.);
		const auto target_size = std::min(size, agent.view()->leaves->size());
		if (target_size <= 2)
			return false;

		const auto start = std::chrono::steady_clock::now();
		log_timer.start(start);
		while (steps_run < steps) {
			auto [window, cost] = agent.choose_sub_window(chooser, expander, target_size, rand);
			if (agent.optimize(window, exact, cost, rand))
				++solved_windows;
			++steps_run;
			const auto now = std::chrono::steady_clock::now();
			const bool finished = steps_run == steps ||
			    (time_limit_s > 0. && std::chrono::duration<double>(now - start).count() >= time_limit_s);
			if (log_timer.check(now) || finished) {
				// Exact maintains local values; repair cumulative caches only when reporting.
				agent.fix_cost();
				const double elapsed = std::chrono::duration<double>(
				    std::chrono::steady_clock::now() - start).count();
				write_curve(agent, steps_run, elapsed);
			}
			if (finished)
				break;
		}
		return solved_windows > 0;
	}

	void write_curve(const ct::Agent<>& agent, int step, double elapsed) {
		curve << step << ',' << ct::cost_domain::to_log(agent.tree_cost()) << ','
		      << std::log10(agent.tree_memory()) << ',' << elapsed << '\n' << std::flush;
	}
};

example::Result run(const OPTION::Option& option, std::ostream& curve) {
	std::default_random_engine rand(option.get<int>("seed"));
	ct::Agent agent;
	auto tree = example::initialize_tree(agent, option, rand);
	auto window = tree->preprocessed_window();
	OneLevelOptimizer optimizer(option, curve);
	agent.optimize(window, optimizer, window.window_cost(), rand);
	tree->validate();
	std::cerr << "completed: steps=" << optimizer.steps_run << " solved_windows=" << optimizer.solved_windows
	          << " final_cost_log10=" << std::setprecision(17) << ct::cost_domain::to_log(agent.tree_cost()) << '\n';
	auto compact_tree = agent.compact_tree();
	return {std::move(tree), std::move(compact_tree)};
}

} // namespace

int main(int argc, char** argv) {
	try {
		if (argc > 2)
			throw std::invalid_argument("usage: one_level.out [option_file]");
		const auto option = read_options(argc == 2 ? argv[1] : "examples/one_level.option");
		const auto prefix = option.get<std::string>("output_prefix");
		std::cerr << "domain=" << (ct::cost_domain::is_linear ? "LINEAR" : "LOG") << '\n' << option;
		auto curve = example::output_file(prefix + ".csv");
		auto result = run(option, curve);
		curve.close();
		example::write_result(option, result);
	} catch (const std::exception& error) {
		std::cerr << "one_level: " << error.what() << '\n';
		return 1;
	}
}
