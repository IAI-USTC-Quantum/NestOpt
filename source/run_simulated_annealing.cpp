#include "run_common.hpp"
#include "nestopt/reference_optimizer/annealing.hpp"
#include <array>
#include <chrono>
#include <iomanip>
#include <iostream>

namespace ct = nestopt;

namespace {

ct::AnnealingSchedule read_schedule(const OPTION::Option& option) {
	ct::AnnealingSchedule schedule{option.get<double>("sa_initial_temperature"),
	                               option.get<double>("sa_final_temperature"), option.get<bool>("sa_connected")};
	const auto& energy = option.get<std::string>("sa_energy");
	if (energy == "local")
		schedule.energy = ct::RotationEnergy::local;
	else if (energy != "global")
		throw std::invalid_argument("sa_energy must be global or local");
	schedule.validate();
	return schedule;
}

OPTION::Option read_options(const char* path) {
	auto option = example::read_options(path, {
	    {"preprocess", std::string("none")}, {"log_interval_s", 0.1},
	    {"sa_initial_temperature", 0.1}, {"sa_final_temperature", 0.0001},
	    {"sa_total_steps", ct::AnnealingOptimizer<>::default_steps}, {"sa_warmup_steps", 0}, {"sa_hold_steps", 0},
	    {"sa_energy", std::string("global")}, {"sa_connected", true}, {"log_interval_steps", 0},
	    {"sa_output", true}, {"sa_return_state", std::string("best")},
	    {"sa_save_interval_s", 0.}, {"sa_save_phase_trees", false}}, false);
	example::validate_nonnegative(option, {"sa_initial_temperature", "sa_final_temperature", "log_interval_s", "sa_save_interval_s"});
	if (option.get<int>("sa_total_steps") < 1)
		throw std::invalid_argument("sa_total_steps must be positive");
	if (option.get<double>("log_interval_s") == 0.)
		throw std::invalid_argument("log_interval_s must be positive");
	if (option.get<int>("log_interval_steps") < 0)
		throw std::invalid_argument("log_interval_steps must be nonnegative");
	const auto warmup = option.get<int>("sa_warmup_steps"), hold = option.get<int>("sa_hold_steps");
	if (warmup < 0 || hold < 0 || static_cast<long long>(warmup) + hold > option.get<int>("sa_total_steps"))
		throw std::invalid_argument("SA warmup and hold steps must be nonnegative and fit in sa_total_steps");
	const auto& state = option.get<std::string>("sa_return_state");
	if (state != "best" && state != "terminal")
		throw std::invalid_argument("sa_return_state must be best or terminal");
	(void)read_schedule(option);
	return option;
}

// Share a single run's attempts among iterative components; exact solves need no rotations.
std::vector<std::size_t> component_attempts(ct::Agent<>& agent, std::size_t steps, double floor_fraction) {
	if (!agent.require_connected_output())
		return {steps};
	const auto windows = agent.tree().component_windows();
	std::vector<std::size_t> limits(windows.size(), 0);
	double total_weight = 0., weight_so_far = 0.;
	std::size_t active = 0;
	for (const auto& scope : windows) {
		if (!example::use_component_exact(agent, scope)) {
			const double size = scope.leaves->size();
			total_weight += size * size;
			++active;
		}
	}
	std::size_t visited = 0, assigned = 0;
	for (std::size_t i = 0; i < windows.size(); ++i) {
		if (example::use_component_exact(agent, windows[i]))
			continue;
		const double size = windows[i].leaves->size();
		weight_so_far += size * size;
		++visited;
		const double share = floor_fraction * visited / active + (1. - floor_fraction) * weight_so_far / total_weight;
		const std::size_t cumulative = visited == active ? steps : static_cast<std::size_t>(std::llround(steps * share));
		limits[i] = cumulative - assigned;
		assigned = cumulative;
	}
	return limits;
}

void write_curve(std::ostream& curve, const char* event, std::size_t run, std::size_t component,
                 std::size_t previous_steps, const ct::AnnealingProgress& update, double cost, std::optional<double> best,
                 double elapsed) {
	curve << event << ',' << run << ',' << update.step << ',' << previous_steps + update.step << ','
	      << update.temperature << ',' << update.proposed << ',' << update.accepted << ','
	      << ct::cost_domain::to_log(cost) << ',';
	if (best) curve << ct::cost_domain::to_log(*best);
	else curve << "nan";
	curve << ',' << component << ',' << elapsed << '\n' << std::flush;
}

double full_tree_cost(const ct::TreeNode* node, double cost) {
	while (const auto* parent = node->parent) {
		cost = parent->left_child == node ?
		    ct::cost_domain::combine_cost(cost, parent->right_child->val.contraction_cost, parent->val.this_cost) :
		    ct::cost_domain::combine_cost(parent->left_child->val.contraction_cost, cost, parent->val.this_cost);
		node = parent;
	}
	return cost;
}

example::Result run(const OPTION::Option& option, std::ostream& curve) {
	auto rand = example::make_random_engine(option.get<int>("seed"));
	ct::Agent agent;
	auto tree = example::initialize_tree(agent, option, rand);
	agent.work_on(*tree);
	auto window = tree->preprocessed_window();
	ct::prepare_connected_search(agent, window, rand);
	const auto schedule = read_schedule(option);
	const auto floor = option.get<double>("component_floor_fraction");
	const auto warmups = component_attempts(agent, option.get<int>("sa_warmup_steps"), floor);
	const auto holds = component_attempts(agent, option.get<int>("sa_hold_steps"), floor);
	const auto cooling = component_attempts(agent, option.get<int>("sa_total_steps") -
	    option.get<int>("sa_warmup_steps") - option.get<int>("sa_hold_steps"), floor);
	const auto log_stride = static_cast<std::size_t>(option.get<int>("log_interval_steps"));
	const bool save_phases = option.get<bool>("sa_save_phase_trees");
	const bool output = option.get<bool>("sa_output");
	const bool select_best = option.get<std::string>("sa_return_state") == "best";
	const auto save_interval = option.get<double>("sa_save_interval_s");
	curve << std::setprecision(17)
	      << "event,run,step,total_steps,temperature,proposed,accepted,"
	         "cost_log10,best_cost_log10,component,elapsed_s\n";
	const auto prefix = option.get<std::string>("output_prefix");
	auto summary = example::output_file(prefix + ".annealing.tsv");
	summary << std::setprecision(17)
	        << "initial_cost_log10\tbest_cost_log10\tattempted\tproposed\taccepted\tuphill_accepted\t"
	           "best_step\ttime_to_best_s\telapsed_s\trun\tcomponent\tfinal_cost_log10\tselected_state\n";
	auto restarts = example::output_file(prefix + ".restarts.tsv");
	auto components = example::component_summary(option);
	example::run_restarts(agent, window, option.get<int>("restarts"), restarts, [&](std::size_t run) {
		std::size_t previous_steps = 0;
		const auto run_start = std::chrono::steady_clock::now();
		example::run_components(agent, window, option, run, components,
		    [&](ct::TreeWindow<>& scope, std::size_t component, TIMER::BudgetTimer& timer) {
			const auto start = std::chrono::steady_clock::now();
			const double initial_cost = agent.tree_cost();
			double last_best = agent.tree_cost(), time_to_best = 0.;
			ct::AnnealingProgress last{};
			ct::AnnealingResult result;
			const auto limit = warmups[component] + cooling[component] + holds[component];
			if (scope.leaves->size() <= 2 || limit == 0) {
				if (output)
					write_curve(curve, "start", run, component, previous_steps, last, initial_cost, initial_cost,
					            std::chrono::duration<double>(start - run_start).count());
				if (scope.leaves->size() > 2 && example::use_component_exact(agent, scope) && !timer.expired()) {
					example::optimize_component_exact(agent, scope, rand);
					last_best = agent.tree_cost();
					if (last_best < initial_cost)
						time_to_best = timer.elapsed();
					if (output)
						write_curve(curve, "exact", run, component, previous_steps, last, last_best, last_best,
						            std::chrono::duration<double>(std::chrono::steady_clock::now() - run_start).count());
				}
				result.initial_cost = initial_cost;
				result.best_cost = last_best;
			} else {
				struct Phase { const char* name; std::size_t steps; double first, last, factor; };
				const auto n = cooling[component];
				const auto intervals = n ? (warmups[component] ? n : n - 1) : 0;
				const double factor = intervals && schedule.initial_temperature != schedule.final_temperature ?
				    std::exp((std::log(schedule.final_temperature) - std::log(schedule.initial_temperature)) / intervals) : 1.;
				const double first_cool = warmups[component] ?
				    std::max(schedule.final_temperature, schedule.initial_temperature * factor) : schedule.initial_temperature;
				const std::array phases{
				    Phase{"warm", warmups[component], schedule.initial_temperature, schedule.initial_temperature, 1.},
				    Phase{"cool", n, first_cool, std::min(first_cool, schedule.final_temperature), factor},
				    Phase{"hold", holds[component], schedule.final_temperature, schedule.final_temperature, 1.}};
				double best_window_cost = scope.root->val.contraction_cost;
				std::optional<ct::Agent<>::Backup> best;
				if (select_best) best = agent.back_up(scope);
				std::optional<std::size_t> last_logged_step;
				std::size_t completed = 0;
				last.temperature = schedule.initial_temperature;
				const auto name = prefix + ".run" + std::to_string(run) + ".component" + std::to_string(component);
				for (const auto& phase : phases) {
					if (!phase.steps || timer.expired()) continue;
					ct::AnnealingOptimizer optimizer;
					optimizer.schedule = {phase.first, phase.last, schedule.connected, schedule.energy, phase.factor};
					optimizer.best_policy = select_best ? ct::AnnealingBestPolicy::track : ct::AnnealingBestPolicy::none;
					optimizer.stop = {phase.steps, timer.split({1.}).front().budget()};
					const double phase_start = timer.elapsed();
					if (output) {
						optimizer.output_interval_steps = log_stride;
						optimizer.callbacks.output_interval_s = log_stride ? 0. : option.get<double>("log_interval_s");
						optimizer.callbacks.output = [&](const ct::AnnealingProgress& p, const ct::Agent<>& current, const auto&) {
							last = p;
							last.step += completed;
							if ((p.event == ct::OptimizerEvent::start && completed) || last_logged_step == last.step)
								return;
							const auto best_cost = select_best ?
							    std::optional(full_tree_cost(scope.root, std::min(best_window_cost, p.best_cost))) : std::nullopt;
							write_curve(curve, last.step ? "update" : "start", run, component, previous_steps,
							            last, current.tree_cost(), best_cost,
							            std::chrono::duration<double>(std::chrono::steady_clock::now() - run_start).count());
							last_logged_step = last.step;
						};
					}
					if (save_phases || save_interval > 0.) {
						optimizer.save_interval_steps = save_interval > 0. ? 0 : phase.steps;
						optimizer.callbacks.save_interval_s = save_interval > 0. ? save_interval : std::numeric_limits<double>::max();
						optimizer.callbacks.save = [&](const ct::AnnealingProgress& p, const ct::Agent<>& current, const auto&) {
							if (p.event == ct::OptimizerEvent::start) return;
							if (save_interval > 0.)
								example::output_file(name + ".checkpoint.tree") << current.tree().compact_tree();
							if (save_phases && p.event == ct::OptimizerEvent::finish && p.step == phase.steps) {
								example::output_file(name + "." + phase.name + ".tree") << current.tree().compact_tree();
								if (completed + p.step == limit)
									example::output_file(name + ".terminal.tree") << current.tree().compact_tree();
							}
						};
					}
					agent.optimize(scope, optimizer, scope.window_cost(), rand);
					if (select_best && optimizer.result.best_cost < best_window_cost) {
						best_window_cost = optimizer.result.best_cost;
						best = optimizer.best_tree();
						result.best_step = completed + optimizer.result.best_step;
						time_to_best = phase_start + optimizer.result.time_to_best_s;
					}
					result.stats += optimizer.result.stats;
					completed += optimizer.result.stats.attempted;
					if (optimizer.result.stats.attempted < phase.steps) break;
				}
				if (select_best) {
					agent.restore(scope, *best);
					agent.fix_ancestors(scope);
					last_best = agent.tree_cost();
				}
			}
			const double elapsed = timer.elapsed();
			const double final_cost = agent.tree_cost();
			if (output)
				write_curve(curve, select_best ? "best" : "terminal", run, component, previous_steps, last, final_cost,
				            select_best ? std::optional(last_best) : std::nullopt,
				            std::chrono::duration<double>(std::chrono::steady_clock::now() - run_start).count());
			summary << ct::cost_domain::to_log(initial_cost) << '\t';
			if (select_best) summary << ct::cost_domain::to_log(last_best);
			else summary << "nan";
			summary << '\t' << result.stats.attempted << '\t' << result.stats.proposed << '\t' << result.stats.accepted << '\t'
			        << result.stats.uphill_accepted << '\t' << result.best_step << '\t' << time_to_best << '\t'
			        << elapsed << '\t' << run << '\t' << component << '\t' << ct::cost_domain::to_log(final_cost) << '\t'
			        << option.get<std::string>("sa_return_state") << '\n' << std::flush;
			if (output) std::cerr << "completed: run=" << run << " component=" << component << " updates=" << result.stats.attempted << " accepted=" << result.stats.accepted
			          << " uphill_accepted=" << result.stats.uphill_accepted << " best_step=" << result.best_step
			          << " final_cost_log10=" << std::setprecision(17) << ct::cost_domain::to_log(final_cost) << '\n';
			previous_steps += result.stats.attempted;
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
