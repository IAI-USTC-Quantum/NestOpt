#include "run_common.hpp"
#include "nestopt/reference_optimizer/nested.hpp"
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


example::Result run(const OPTION::Option& option, std::ostream& curve) {
	auto rand = example::make_random_engine(option.get<int>("seed"));
	ct::Agent agent;
	auto tree = example::initialize_tree(agent, option, rand);
	agent.work_on(*tree);
	if (!tree->tree)
		throw std::invalid_argument("the two-level example requires a nonempty tensor network");
	auto window = tree->preprocessed_window();
	ct::prepare_connected_search(agent, window, rand);
	curve << std::setprecision(17)
	      << "outer_step,trial,accepted,before_cost_log10,proposed_cost_log10,cost_log10,weight_log10,run,"
	         "before_acceptance_cost_log10,proposed_acceptance_cost_log10,component,elapsed_s\n";
	auto summary = example::output_file(option.get<std::string>("output_prefix") + ".restarts.tsv");
	auto components = example::component_summary(option);
	example::run_restarts(agent, window, option.get<int>("restarts"), summary, [&](std::size_t run) {
		const auto start = std::chrono::steady_clock::now();
		example::run_components(agent, window, option, run, components,
		    [&](ct::TreeWindow<>& scope, std::size_t component, TIMER::BudgetTimer& timer) {
			ct::NestedOptimizer outer;
			outer.size = option.get<int>("size_1");
			outer.stop = {static_cast<std::size_t>(option.get<int>("step_1")), timer.split({1.}).front().budget()};
			outer.trial_count = option.get<int>("optimizer_trial");
			outer.accept_randomness = option.get<double>("accept_randomness");
			outer.inner.size = option.get<int>("size_0");
			outer.inner.stop.max_steps = option.get<int>("step_0");
			outer.inner.exact.randomness = option.get<double>("randomness");
			outer.inner.exact.connected = option.get<bool>("exact_connected");
			outer.callbacks.output = [&](const ct::NestedProgress& p, const ct::Agent<>& current, const auto&) {
				if (p.event == ct::OptimizerEvent::finish)
					return;
				curve << p.step << ',' << p.trial << ',' << p.accepted << ','
				      << ct::cost_domain::to_log(p.before_cost) << ',' << ct::cost_domain::to_log(p.proposed_cost) << ','
				      << ct::cost_domain::to_log(current.tree_cost()) << ',' << std::log10(current.tree_memory())
				      << ',' << run << ',' << ct::cost_domain::to_log(p.before_acceptance_cost) << ','
				      << ct::cost_domain::to_log(p.proposed_acceptance_cost) << ',' << component << ','
				      << std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count()
				      << '\n' << std::flush;
			};
			if (example::use_component_exact(agent, scope)) {
				const double initial = agent.tree_cost(), before = agent.component_cost();
				outer.callbacks.output({ct::OptimizerEvent::start, 0, 0, false, initial, initial, before, before}, agent, {});
				if (scope.leaves->size() > 2 && *outer.stop.max_steps != 0 && !timer.expired()) {
					outer.accepted_count = example::optimize_component_exact(agent, scope, rand);
					outer.steps_run = outer.attempts = 1;
					outer.callbacks.output({ct::OptimizerEvent::update, 1, 1, outer.accepted_count != 0,
					    initial, agent.tree_cost(), before, agent.component_cost()}, agent, {});
				}
			} else {
				agent.optimize(scope, outer, scope.window_cost(), rand);
			}
			std::cerr << "completed: run=" << run << " component=" << component << " outer_windows=" << outer.steps_run << " trials=" << outer.attempts
			          << " accepted=" << outer.accepted_count << " refused=" << outer.attempts - outer.accepted_count
			          << " final_cost_log10=" << std::setprecision(17)
			          << ct::cost_domain::to_log(agent.tree_cost()) << '\n';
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
