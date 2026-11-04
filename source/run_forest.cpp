#include "run_common.hpp"
#include "nestopt/reference_optimizer/forest.hpp"
#include "nestopt/reference_optimizer/local.hpp"
#include <timer/periodic_timer.hpp>

namespace ct = nestopt;

namespace {

OPTION::Option read_options(const char* path) {
	auto option = example::read_options(path, {
	    {"preprocess", std::string("none")}, {"log_interval_s", 0.1}, {"time_limit_s", 0.},
	    {"forest_num_trees", 8}, {"forest_keep_fraction", 0.5},
	    {"forest_subtree_size", 10}, {"forest_subtree_maxiter", 100}, {"forest_connected", true}}, false);
	const int size = option.get<int>("forest_subtree_size");
	if (option.get<int>("forest_num_trees") < 1 || size < 3 ||
	    size >= std::numeric_limits<int>::digits ||
	    (std::size_t{1} << size) > static_cast<std::size_t>(std::numeric_limits<int>::max()) / size ||
	    option.get<int>("forest_subtree_maxiter") < 0)
		throw std::invalid_argument("invalid forest size, number of trees or local step limit");
	example::validate_nonnegative(option, {"time_limit_s", "log_interval_s", "forest_keep_fraction"});
	if (option.get<double>("time_limit_s") <= 0.)
		throw std::invalid_argument("forest requires time_limit_s > 0");
	if (option.get<double>("log_interval_s") == 0.)
		throw std::invalid_argument("log_interval_s must be positive");
	ct::ForestOptions{static_cast<std::size_t>(option.get<int>("forest_num_trees")),
	    option.get<double>("forest_keep_fraction")}.validate();
	return option;
}

example::Result run(const OPTION::Option& option, std::ostream& curve) {
	auto rand = example::make_random_engine(option.get<int>("seed"));
	ct::Agent agent;
	auto tree = example::initialize_tree(agent, option, rand);
	agent.work_on(*tree);
	auto window = tree->preprocessed_window();
	ct::prepare_connected_search(agent, window, rand);
	const auto prefix = option.get<std::string>("output_prefix");
	auto summary = example::output_file(prefix + ".forest.tsv");
	summary << std::setprecision(17)
	        << "run\tinitial_cost_log10\tbest_cost_log10\tsteps\tsolved_windows\t"
	           "batches\tgenerations\tbest_step\ttime_to_best_s\telapsed_s\tstopped\tcomponent\n";
	curve << std::setprecision(17)
	      << "event,run,generation,tree,parent_rank,step,total_steps,solved_windows,"
	         "cost_log10,best_cost_log10,component,elapsed_s\n";
	auto restarts = example::output_file(prefix + ".restarts.tsv");
	auto components = example::component_summary(option);
	example::run_restarts(agent, window, option.get<int>("restarts"), restarts, [&](std::size_t run) {
		const auto run_start = std::chrono::steady_clock::now();
		example::run_components(agent, window, option, run, components,
		    [&](ct::TreeWindow<>& scope, std::size_t component, TIMER::BudgetTimer& budget) {
			TIMER::PeriodicTimer timer(option.get<double>("log_interval_s"));
			timer.start();
			const double initial_cost = agent.tree_cost();
			double best = initial_cost, time_to_best = 0.;
			std::size_t completed_steps = 0, completed_solves = 0, best_step = 0;
			ct::LocalProgress update{ct::OptimizerEvent::start, 0, 0};
			ct::ForestProgress position{};
			ct::ForestResult result;
			const auto report = [&](const char* event, const ct::Agent<>& candidate,
			                        std::size_t total_steps, std::size_t total_solves) {
				const auto now = std::chrono::steady_clock::now();
				const double cost = candidate.tree_cost();
				curve << event << ',' << run << ',' << position.generation << ',' << position.tree << ','
				      << position.parent_rank << ',' << update.steps << ',' << total_steps << ','
				      << total_solves << ',' << ct::cost_domain::to_log(cost) << ','
				      << ct::cost_domain::to_log(best) << ',' << component << ','
				      << std::chrono::duration<double>(now - run_start).count() << '\n';
			};
			report("start", agent, 0, 0);
			if (scope.leaves->size() <= 2 || example::use_component_exact(agent, scope)) {
				if (scope.leaves->size() > 2 && !budget.expired()) {
					example::optimize_component_exact(agent, scope, rand);
					if (agent.tree_cost() < best) {
						best = agent.tree_cost();
						time_to_best = budget.elapsed();
					}
					report("exact", agent, 0, 0);
				}
				result.initial_cost = initial_cost;
				result.best_cost = agent.tree_cost();
			} else {
				ct::LocalOptimizer local;
				local.size = option.get<int>("forest_subtree_size");
				local.stop.max_steps = option.get<int>("forest_subtree_maxiter");
				local.exact.connected = option.get<bool>("forest_connected");
				local.exact.randomness = 0.01;
				agent.validate_connected(local.exact.connected);
				local.callbacks.output = [&](const ct::LocalProgress& progress, const auto& candidate, const auto&) {
					update = progress;
					const auto steps = completed_steps + progress.steps;
					const auto solves = completed_solves + progress.solved_windows;
					if (progress.event == ct::OptimizerEvent::update && timer.check())
						report("update", candidate, steps, solves);
					if (progress.event == ct::OptimizerEvent::finish) {
						completed_steps = steps;
						completed_solves = solves;
					}
				};
				ct::ForestOptimizer forest(local);
				forest.options.num_trees = option.get<int>("forest_num_trees");
				forest.options.keep_fraction = option.get<double>("forest_keep_fraction");
				forest.stop = {{}, budget.split({1.}).front().budget()};
				forest.callbacks.output = [&](const ct::ForestProgress& progress, const auto& candidate, const auto&) {
					if (progress.event != ct::OptimizerEvent::update)
						return;
					position = progress;
					if (progress.batch_finished && candidate.tree_cost() < best) {
						best = candidate.tree_cost();
						best_step = completed_steps;
						time_to_best = budget.elapsed();
					}
					if (!progress.batch_finished)
						update = {ct::OptimizerEvent::start, 0, 0};
					report(progress.batch_finished ? "batch_end" : "batch_start", candidate,
					       completed_steps, completed_solves);
					if (progress.batch_finished)
						curve.flush();
				};
				agent.optimize(scope, forest, scope.window_cost(), rand);
				result = forest.result;
			}
			result.stopped = result.stopped || budget.expired();
			report("best", agent, completed_steps, completed_solves);
			summary << run << '\t' << ct::cost_domain::to_log(initial_cost) << '\t'
			        << ct::cost_domain::to_log(agent.tree_cost()) << '\t' << completed_steps << '\t'
			        << completed_solves << '\t' << result.batches << '\t' << result.generations << '\t'
			        << best_step << '\t' << time_to_best << '\t' << budget.elapsed() << '\t'
			        << result.stopped << '\t' << component << '\n' << std::flush;
			std::cerr << "completed: run=" << run << " component=" << component
			          << " generations=" << result.generations << " batches=" << result.batches
			          << " steps=" << completed_steps << " solved_windows=" << completed_solves
			          << " final_cost_log10=" << ct::cost_domain::to_log(agent.tree_cost()) << '\n';
		});
	});
	tree->validate();
	auto compact = tree->compact_tree();
	return {std::move(tree), std::move(compact)};
}

} // namespace

int main(int argc, char** argv) {
	try {
		if (argc > 2)
			throw std::invalid_argument("usage: forest.out [option_file]");
		const auto option = read_options(argc == 2 ? argv[1] : "examples/forest.option");
		const auto prefix = option.get<std::string>("output_prefix");
		std::cerr << "domain=" << (ct::cost_domain::is_linear ? "LINEAR" : "LOG") << '\n' << option;
		auto curve = example::output_file(prefix + ".csv");
		auto result = run(option, curve);
		curve.close();
		example::write_result(option, result);
		std::cout << "forest: " << prefix << ".forest.tsv\n";
	} catch (const std::exception& error) {
		std::cerr << "forest: " << error.what() << '\n';
		return 1;
	}
}
