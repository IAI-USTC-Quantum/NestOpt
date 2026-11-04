#include "run_common.hpp"
#include "nestopt/reference_optimizer/local.hpp"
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


example::Result run(const OPTION::Option& option, std::ostream& curve) {
	auto rand = example::make_random_engine(option.get<int>("seed"));
	ct::Agent agent;
	auto tree = example::initialize_tree(agent, option, rand);
	agent.work_on(*tree);
	auto window = tree->preprocessed_window();
	ct::prepare_connected_search(agent, window, rand);
	curve << std::setprecision(17) << "step,cost_log10,weight_log10,run,component,elapsed_s\n";
	auto summary = example::output_file(option.get<std::string>("output_prefix") + ".restarts.tsv");
	auto components = example::component_summary(option);
	example::run_restarts(agent, window, option.get<int>("restarts"), summary, [&](std::size_t run) {
		const auto start = std::chrono::steady_clock::now();
		example::run_components(agent, window, option, run, components,
		    [&](ct::TreeWindow<>& scope, std::size_t component, TIMER::BudgetTimer& timer) {
			ct::LocalOptimizer optimizer;
			optimizer.size = option.get<int>("size_0");
			optimizer.stop = {static_cast<std::size_t>(option.get<int>("step_0")), timer.split({1.}).front().budget()};
			optimizer.exact.randomness = option.get<double>("randomness");
			optimizer.exact.connected = option.get<bool>("exact_connected");
			optimizer.callbacks.output_interval_s = option.get<double>("log_interval_s");
			std::optional<std::size_t> last_written;
			optimizer.callbacks.output = [&](const ct::LocalProgress& p, const ct::Agent<>& current, const auto&) {
				if (last_written == p.steps)
					return;
				last_written = p.steps;
				curve << p.steps << ',' << ct::cost_domain::to_log(current.tree_cost()) << ','
				      << std::log10(current.tree_memory()) << ',' << run << ',' << component << ','
				      << std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count()
				      << '\n' << std::flush;
			};
			if (example::use_component_exact(agent, scope)) {
				optimizer.callbacks.output({ct::OptimizerEvent::start, 0, 0}, agent, {});
				if (scope.leaves->size() > 2 && *optimizer.stop.max_steps != 0 && !timer.expired()) {
					optimizer.solved_windows = example::optimize_component_exact(agent, scope, rand);
					optimizer.steps_run = 1;
					optimizer.callbacks.output({ct::OptimizerEvent::finish, 1, optimizer.solved_windows}, agent, {});
				}
			} else {
				agent.optimize(scope, optimizer, scope.window_cost(), rand);
			}
			std::cerr << "completed: run=" << run << " component=" << component << " steps=" << optimizer.steps_run
			          << " solved_windows=" << optimizer.solved_windows
			          << " final_cost_log10=" << std::setprecision(17) << ct::cost_domain::to_log(agent.tree_cost()) << '\n';
		});
	});
	tree->validate();
	auto compact_tree = tree->compact_tree();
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
