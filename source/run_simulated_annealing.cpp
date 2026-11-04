#include "run_common.hpp"
#include "nestopt/reference_optimizer/annealing.hpp"
#include <timer/periodic_timer.hpp>

#include <chrono>
#include <iomanip>
#include <iostream>

namespace ct = nestopt;

namespace {

ct::AnnealingSchedule read_schedule(const OPTION::Option& option) {
	ct::AnnealingSchedule schedule;
	const auto& mode = option.get<std::string>("sa_mode");
	if (mode == "fixed_temperature_count") {
		schedule.mode = ct::AnnealingMode::fixed_temperature_count;
		if (option.get<int>("sa_temperature_steps") < 1)
			throw std::invalid_argument("sa_temperature_steps must be positive in fixed_temperature_count mode");
	} else if (mode == "fixed_steps_per_temperature") {
		schedule.mode = ct::AnnealingMode::fixed_steps_per_temperature;
		if (option.get<int>("sa_updates_per_temperature") < 1)
			throw std::invalid_argument("sa_updates_per_temperature must be positive in fixed_steps_per_temperature mode");
	} else {
		throw std::invalid_argument("sa_mode must be fixed_temperature_count or fixed_steps_per_temperature");
	}
	schedule.initial_temperature = option.get<double>("sa_initial_temperature");
	schedule.final_temperature = option.get<double>("sa_final_temperature");
	schedule.temperature_steps = option.get<int>("sa_temperature_steps");
	schedule.updates_per_temperature = option.get<int>("sa_updates_per_temperature");
	schedule.cooling_factor = option.get<double>("sa_cooling_factor");
	schedule.connected = option.get<bool>("sa_connected");
	schedule.validate();
	return schedule;
}

OPTION::Option read_options(const char* path) {
	auto option = example::read_options(path, {
	    {"preprocess", std::string("none")}, {"log_interval_s", 0.1},
	    {"sa_mode", std::string("fixed_temperature_count")},
	    {"sa_initial_temperature", 0.1}, {"sa_final_temperature", 0.0001},
	    {"sa_temperature_steps", 100}, {"sa_updates_per_temperature", 1000}, {"sa_cooling_factor", 0.95},
	    {"sa_connected", true}}, false);
	example::validate_nonnegative(option, {"sa_initial_temperature", "sa_final_temperature", "log_interval_s"});
	if (option.get<std::string>("sa_mode") == "fixed_steps_per_temperature")
		example::validate_nonnegative(option, {"sa_cooling_factor"});
	if (option.get<double>("time_limit_s") <= 0.)
		throw std::invalid_argument("SA requires time_limit_s > 0");
	if (option.get<double>("log_interval_s") == 0.)
		throw std::invalid_argument("log_interval_s must be positive");
	(void)read_schedule(option);
	return option;
}

void write_curve(std::ostream& curve, const char* event, std::size_t run, std::size_t component,
	                 const ct::AnnealingProgress& progress, double cost, double best,
	                 double elapsed) {
	const auto& update = progress.update;
	curve << event << ',' << run << ',' << progress.temperature_step << ',' << update.step << ','
	      << progress.total_steps << ',' << update.temperature << ',' << update.proposed << ',' << update.accepted << ','
	      << ct::cost_domain::to_log(cost) << ',' << ct::cost_domain::to_log(best) << ','
	      << component << ',' << elapsed << '\n';
}

example::Result run(const OPTION::Option& option, std::ostream& curve) {
	auto rand = example::make_random_engine(option.get<int>("seed"));
	ct::Agent agent;
	auto tree = example::initialize_tree(agent, option, rand);
	agent.work_on(*tree);
	auto window = tree->preprocessed_window();
	ct::prepare_connected_search(agent, window, rand);
	const auto base_schedule = read_schedule(option);
	curve << std::setprecision(17)
	      << "event,run,temperature_step,step,total_steps,temperature,proposed,accepted,"
	         "cost_log10,best_cost_log10,component,elapsed_s\n";
	const auto prefix = option.get<std::string>("output_prefix");
	auto summary = example::output_file(prefix + ".annealing.tsv");
	summary << std::setprecision(17)
	        << "initial_cost_log10\tbest_cost_log10\tattempted\tproposed\taccepted\tuphill_accepted\t"
	           "best_step\ttime_to_best_s\telapsed_s\trun\tcomponent\n";
	auto restarts = example::output_file(prefix + ".restarts.tsv");
	auto components = example::component_summary(option);
	example::run_restarts(agent, window, option.get<int>("restarts"), restarts, [&](std::size_t run) {
		const auto run_start = std::chrono::steady_clock::now();
		example::run_components(agent, window, option, run, components,
		    [&](ct::TreeWindow<>& scope, std::size_t component, TIMER::BudgetTimer& timer) {
			const auto& schedule = base_schedule;
			const auto start = std::chrono::steady_clock::now();
			TIMER::PeriodicTimer log_timer(option.get<double>("log_interval_s"));
			log_timer.start(start);
			const double initial_cost = agent.tree_cost();
			double last_best = agent.tree_cost(), time_to_best = 0.;
			ct::AnnealingProgress last{};
			ct::AnnealingResult result;
			if (scope.leaves->size() <= 2 || example::use_component_exact(agent, scope)) {
				write_curve(curve, "start", run, component, last, initial_cost, initial_cost,
				            std::chrono::duration<double>(start - run_start).count());
				if (scope.leaves->size() > 2 && !timer.expired()) {
					example::optimize_component_exact(agent, scope, rand);
					last_best = agent.tree_cost();
					if (last_best < initial_cost)
						time_to_best = timer.elapsed();
					write_curve(curve, "exact", run, component, last, last_best, last_best,
					            std::chrono::duration<double>(std::chrono::steady_clock::now() - run_start).count());
				}
				result.initial_cost = initial_cost;
				result.best_cost = last_best;
			} else {
				ct::AnnealingOptimizer optimizer;
				optimizer.schedule = schedule;
				optimizer.stop.time_limit_s = timer.split({1.}).front().budget();
				optimizer.callbacks.output = [&](const ct::AnnealingProgress& progress, const ct::Agent<>& current, const auto&) {
					    if (progress.event == ct::OptimizerEvent::finish)
						    return;
					    const auto now = std::chrono::steady_clock::now();
					    const double elapsed = std::chrono::duration<double>(now - run_start).count();
					    const double cost = current.tree_cost();
					    if (cost < last_best) {
						    last_best = cost;
						    time_to_best = timer.elapsed(now);
					    }
					    if (progress.temperature_finished || progress.update.step == 0 || log_timer.check(now))
						    write_curve(curve, progress.temperature_finished ? "temperature_end" :
						                (progress.update.step == 0 ? "start" : "update"), run, component,
						                progress, cost, last_best, elapsed);
					    if (progress.temperature_finished)
						    curve.flush();
					    last = progress;
				};
				agent.optimize(scope, optimizer, scope.window_cost(), rand);
				result = optimizer.result;
			}
			const double elapsed = timer.elapsed();
			const double best_cost = agent.tree_cost();
			last.update.current_cost = best_cost;
			last.update.proposed = last.update.accepted = false;
			write_curve(curve, "best", run, component, last, best_cost, best_cost,
			            std::chrono::duration<double>(std::chrono::steady_clock::now() - run_start).count());
			summary << ct::cost_domain::to_log(initial_cost) << '\t' << ct::cost_domain::to_log(best_cost) << '\t'
			        << result.stats.attempted << '\t' << result.stats.proposed << '\t' << result.stats.accepted << '\t'
			        << result.stats.uphill_accepted << '\t' << result.best_step << '\t' << time_to_best << '\t'
			        << elapsed << '\t' << run << '\t' << component << '\n' << std::flush;
			std::cerr << "completed: run=" << run << " component=" << component << " updates=" << result.stats.attempted << " accepted=" << result.stats.accepted
			          << " uphill_accepted=" << result.stats.uphill_accepted << " best_step=" << result.best_step
			          << " final_cost_log10=" << std::setprecision(17) << ct::cost_domain::to_log(best_cost) << '\n';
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
			throw std::invalid_argument("usage: simulated_annealing.out [option_file]");
		const auto option = read_options(argc == 2 ? argv[1] : "examples/simulated_annealing.option");
		const auto prefix = option.get<std::string>("output_prefix");
		std::cerr << "domain=" << (ct::cost_domain::is_linear ? "LINEAR" : "LOG") << '\n' << option;
		auto curve = example::output_file(prefix + ".csv");
		auto result = run(option, curve);
		curve.close();
		example::write_result(option, result);
		std::cout << "annealing: " << prefix << ".annealing.tsv\n";
	} catch (const std::exception& error) {
		std::cerr << "simulated_annealing: " << error.what() << '\n';
		return 1;
	}
}
