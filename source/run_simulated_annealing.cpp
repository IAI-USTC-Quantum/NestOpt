#include "run_common.hpp"
#include "search_history.hpp"
#include "nestopt/reference_optimizer/annealing.hpp"
#include <chrono>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string_view>
#include <vector>

namespace ct = nestopt;
namespace h = example::history;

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
	    {"sa_total_steps", static_cast<long long>(ct::AnnealingOptimizer<>::default_steps)},
	    {"sa_warmup_steps", 0LL}, {"sa_hold_steps", 0LL},
	    {"sa_warmup_temperatures", std::vector<double>{}},
	    {"sa_energy", std::string("global")}, {"sa_connected", true}, {"log_interval_steps", 100000},
	    {"sa_output", true}, {"sa_return_state", std::string("best")},
	    {"sa_save_interval_s", 0.}, {"sa_save_times_s", std::vector<double>{}}, {"sa_save_phase_trees", true}}, false);
	example::validate_nonnegative(option, {"sa_initial_temperature", "sa_final_temperature", "log_interval_s", "sa_save_interval_s"});
	const auto total = option.get<long long>("sa_total_steps");
	if (total < 1)
		throw std::invalid_argument("sa_total_steps must be positive");
	if (option.get<double>("log_interval_s") == 0.)
		throw std::invalid_argument("log_interval_s must be positive");
	if (option.get<int>("log_interval_steps") < 0)
		throw std::invalid_argument("log_interval_steps must be nonnegative");
	double previous_save = 0.;
	for (const auto seconds : option.get<std::vector<double>>("sa_save_times_s")) {
		if (!std::isfinite(seconds) || seconds <= previous_save)
			throw std::invalid_argument("sa_save_times_s must be positive and strictly increasing");
		previous_save = seconds;
	}
	const auto warmup = option.get<long long>("sa_warmup_steps"), hold = option.get<long long>("sa_hold_steps");
	if (warmup < 0 || hold < 0 || warmup > total || hold > total - warmup)
		throw std::invalid_argument("SA warmup and hold steps must be nonnegative and fit in sa_total_steps");
	const auto& state = option.get<std::string>("sa_return_state");
	if (state != "best" && state != "terminal")
		throw std::invalid_argument("sa_return_state must be best or terminal");
	const auto schedule = read_schedule(option);
	const auto& temperatures = option.get<std::vector<double>>("sa_warmup_temperatures");
	if (!temperatures.empty()) {
		if (warmup < static_cast<long long>(temperatures.size()) || temperatures.back() != schedule.initial_temperature)
			throw std::invalid_argument("warmup needs at least one step per temperature and must end at sa_initial_temperature");
		double previous = temperatures.front();
		for (const auto temperature : temperatures) {
			if (!std::isfinite(temperature) || temperature < schedule.initial_temperature || temperature > previous)
				throw std::invalid_argument("sa_warmup_temperatures must be finite, positive and nonincreasing");
			previous = temperature;
		}
	}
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

void write_curve(h::Writer& curve, h::SaEvent event, std::size_t run, std::size_t component,
                 const ct::AnnealingProgress& update, const ct::Agent<>& agent, double elapsed,
                 h::SaPhase phase = h::SaPhase::none) {
	h::Record row;
	row.attempt = update.step;
	row.run = h::u32(run);
	row.component = h::u32(component);
	row.cost = h::single(ct::cost_domain::to_log(agent.tree_cost()));
	row.weight = h::single(ct::cost_domain::weight_score_to_log(agent.tree().tree->val.hist_max_weight));
	row.elapsed = h::single(elapsed);
	row.temperature = h::single(update.temperature);
	row.accepted = update.accepted;
	row.proposed = update.proposed;
	row.phase = phase;
	row.event = event;
	curve.append(row);
	curve.flush();
}

example::Result run(const OPTION::Option& option, h::Writer& curve) {
	auto rand = example::make_random_engine(option.get<int>("seed"));
	ct::Agent agent;
	auto tree = example::initialize_tree(agent, option, rand);
	agent.work_on(*tree);
	auto window = tree->preprocessed_window();
	ct::prepare_connected_search(agent, window, rand);
	const auto schedule = read_schedule(option);
	const auto floor = option.get<double>("component_floor_fraction");
	auto warmup_temperatures = option.get<std::vector<double>>("sa_warmup_temperatures");
	if (warmup_temperatures.empty()) warmup_temperatures.push_back(schedule.initial_temperature);
	const auto warmups = component_attempts(agent, option.get<long long>("sa_warmup_steps"), floor);
	const auto holds = component_attempts(agent, option.get<long long>("sa_hold_steps"), floor);
	const auto cooling = component_attempts(agent, option.get<long long>("sa_total_steps") -
	    option.get<long long>("sa_warmup_steps") - option.get<long long>("sa_hold_steps"), floor);
	const auto log_stride = static_cast<std::size_t>(option.get<int>("log_interval_steps"));
	const bool save_phases = option.get<bool>("sa_save_phase_trees");
	const bool output = option.get<bool>("sa_output");
	const bool select_best = option.get<std::string>("sa_return_state") == "best";
	const auto save_interval = option.get<double>("sa_save_interval_s");
	const auto& save_times = option.get<std::vector<double>>("sa_save_times_s");
	const auto prefix = option.get<std::string>("output_prefix");
	auto checkpoints = save_times.empty() ? std::ofstream{} : example::output_file(prefix + ".time_checkpoints.tsv");
	if (checkpoints.is_open())
		checkpoints << std::setprecision(17)
		            << "checkpoint\ttarget_s\telapsed_s\trun\tcomponent\tattempt\tcost_log10\tweight_log10\ttree_file\n";
	auto summary = example::output_file(prefix + ".annealing.tsv");
	summary << std::setprecision(17)
	        << "initial_cost_log10\tbest_cost_log10\tattempted\tproposed\taccepted\tuphill_accepted\t"
	           "best_step\ttime_to_best_s\telapsed_s\trun\tcomponent\tfinal_cost_log10\tselected_state\n";
	auto restarts = example::output_file(prefix + ".restarts.tsv");
	auto components = example::component_summary(option);
	example::run_restarts(agent, window, option.get<int>("restarts"), restarts, [&](std::size_t run) {
		const auto run_start = std::chrono::steady_clock::now();
		std::size_t next_save = 0, final_component = 0, final_attempt = 0;
		const auto save_checkpoint = [&](const std::string& label, double target, double elapsed,
		                                 std::size_t component, std::size_t attempt, const ct::Agent<>& current) {
			const auto path = prefix + ".run" + std::to_string(run) + "." + label + ".tree";
			example::output_file(path) << current.tree().compact_tree();
			checkpoints << label << '\t' << target << '\t' << elapsed << '\t' << run << '\t' << component << '\t'
			            << attempt << '\t' << ct::cost_domain::to_log(current.tree_cost()) << '\t'
			            << ct::cost_domain::weight_score_to_log(current.tree().tree->val.hist_max_weight) << '\t'
			            << path << '\n' << std::flush;
		};
		example::run_components(agent, window, option, run, components,
		    [&](ct::TreeWindow<>& scope, std::size_t component, TIMER::BudgetTimer& timer) {
			const auto start = std::chrono::steady_clock::now();
			const double initial_cost = agent.tree_cost();
			double last_best = agent.tree_cost(), time_to_best = 0.;
			bool has_best = false;
			ct::AnnealingProgress last{};
			auto active_phase = h::SaPhase::none;
			ct::AnnealingResult result;
			const auto limit = warmups[component] + cooling[component] + holds[component];
			if (scope.leaves->size() <= 2 || limit == 0) {
				if (output)
					write_curve(curve, h::SaEvent::start, run, component, last, agent,
					            std::chrono::duration<double>(start - run_start).count());
				if (scope.leaves->size() > 2 && example::use_component_exact(agent, scope) && !timer.expired()) {
					example::optimize_component_exact(agent, scope, rand);
					last_best = agent.tree_cost();
					if (last_best < initial_cost)
						time_to_best = timer.elapsed();
					if (output)
						write_curve(curve, h::SaEvent::exact, run, component, last, agent,
						            std::chrono::duration<double>(std::chrono::steady_clock::now() - run_start).count());
				}
				result.initial_cost = initial_cost;
				result.best_cost = last_best;
				has_best = select_best;
			} else {
				struct Phase { std::string name; h::SaPhase id; std::size_t steps; double first, last, factor; bool track_best = false; };
				const auto n = cooling[component];
				const auto intervals = n ? (warmups[component] ? n : n - 1) : 0;
				const double factor = intervals && schedule.initial_temperature != schedule.final_temperature ?
				    std::exp((std::log(schedule.final_temperature) - std::log(schedule.initial_temperature)) / intervals) : 1.;
				const double first_cool = warmups[component] ?
				    std::max(schedule.final_temperature, schedule.initial_temperature * factor) : schedule.initial_temperature;
				std::vector<Phase> phases;
				const auto stages = warmup_temperatures.size();
				for (std::size_t i = 0; i < stages; ++i) {
					const auto steps = warmups[component] / stages + (i < warmups[component] % stages);
					const auto label = i + 1 == stages ? "warm" : "warm" + std::to_string(i + 1);
					const auto temperature = warmup_temperatures[i];
					phases.push_back({label, h::SaPhase::warm, steps, temperature, temperature, 1.});
				}
				phases.push_back({"cool", h::SaPhase::cool, n, first_cool, std::min(first_cool, schedule.final_temperature), factor});
				phases.push_back({"hold", h::SaPhase::hold, holds[component], schedule.final_temperature, schedule.final_temperature, 1., select_best});
				std::optional<std::size_t> last_logged_step;
				std::size_t completed = 0;
				last.temperature = warmup_temperatures.front();
				const auto name = prefix + ".run" + std::to_string(run) + ".component" + std::to_string(component);
				for (const auto& phase : phases) {
					if (!phase.steps || timer.expired()) continue;
					active_phase = phase.id;
					ct::AnnealingOptimizer optimizer;
					optimizer.schedule = {phase.first, phase.last, schedule.connected, schedule.energy, phase.factor};
					optimizer.best_policy = phase.track_best ? ct::AnnealingBestPolicy::track : ct::AnnealingBestPolicy::none;
					optimizer.stop = {phase.steps, timer.split({1.}).front().budget()};
					const double phase_start = timer.elapsed();
					double next_periodic_save = save_interval;
					if (output) {
						optimizer.output_interval_steps = log_stride;
						optimizer.callbacks.output_interval_s = log_stride ? 0. : option.get<double>("log_interval_s");
						optimizer.callbacks.output = [&](const ct::AnnealingProgress& p, const ct::Agent<>& current, const auto&) {
							last = p;
							last.step += completed;
							if ((p.event == ct::OptimizerEvent::start && completed) || last_logged_step == last.step)
								return;
							write_curve(curve, last.step ? h::SaEvent::update : h::SaEvent::start, run, component,
							            last, current,
							            std::chrono::duration<double>(std::chrono::steady_clock::now() - run_start).count(), phase.id);
							last_logged_step = last.step;
						};
					}
					if (save_phases || save_interval > 0. || !save_times.empty()) {
						const double save_poll = save_times.empty() ? save_interval :
						    std::min(std::min(.1, save_times.front()), save_interval > 0. ? save_interval : .1);
						optimizer.save_interval_steps = save_poll > 0. ? 0 : phase.steps;
						optimizer.callbacks.save_interval_s = save_poll;
						optimizer.callbacks.save = [&](const ct::AnnealingProgress& p, const ct::Agent<>& current, const auto&) {
							if (p.event == ct::OptimizerEvent::start) {
								if (save_phases && !warmups[component] && std::string_view(phase.name) == "cool")
									example::output_file(name + ".warm.tree") << current.tree().compact_tree();
								return;
							}
							const double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - run_start).count();
							while (next_save < save_times.size() && elapsed >= save_times[next_save]) {
								std::ostringstream label;
								label << "time" << std::setprecision(12) << save_times[next_save] << 's';
								save_checkpoint(label.str(), save_times[next_save], elapsed, component, completed + p.step, current);
								++next_save;
							}
							const double phase_elapsed = timer.elapsed() - phase_start;
							if (save_interval > 0. && (phase_elapsed >= next_periodic_save || p.event == ct::OptimizerEvent::finish)) {
								example::output_file(name + ".checkpoint.tree") << current.tree().compact_tree();
								next_periodic_save = (std::floor(phase_elapsed / save_interval) + 1.) * save_interval;
							}
							if (save_phases && p.event == ct::OptimizerEvent::finish && p.step == phase.steps) {
								example::output_file(name + "." + phase.name + ".tree") << current.tree().compact_tree();
								if (completed + p.step == limit)
									example::output_file(name + ".terminal.tree") << current.tree().compact_tree();
							}
						};
					}
					agent.optimize(scope, optimizer, scope.window_cost(), rand);
					if (phase.track_best) {
						// The hold's entry state and later states are its only best candidates.
						agent.restore(scope, optimizer.best_tree());
						agent.fix_ancestors(scope);
						last_best = agent.tree_cost();
						has_best = true;
						result.best_step = completed + optimizer.result.best_step;
						time_to_best = phase_start + optimizer.result.time_to_best_s;
					}
					result.stats += optimizer.result.stats;
					completed += optimizer.result.stats.attempted;
					if (optimizer.result.stats.attempted < phase.steps) break;
				}
			}
			const double elapsed = timer.elapsed();
			const double final_cost = agent.tree_cost();
			final_component = component;
			final_attempt = result.stats.attempted;
			if (output)
				write_curve(curve, has_best ? h::SaEvent::best : h::SaEvent::terminal, run, component, last, agent,
				            std::chrono::duration<double>(std::chrono::steady_clock::now() - run_start).count(), active_phase);
			summary << ct::cost_domain::to_log(initial_cost) << '\t';
			if (has_best) summary << ct::cost_domain::to_log(last_best);
			else summary << "nan";
			summary << '\t' << result.stats.attempted << '\t' << result.stats.proposed << '\t' << result.stats.accepted << '\t'
			        << result.stats.uphill_accepted << '\t' << result.best_step << '\t' << time_to_best << '\t'
			        << elapsed << '\t' << run << '\t' << component << '\t' << ct::cost_domain::to_log(final_cost) << '\t'
			        << (has_best ? "best" : "terminal") << '\n' << std::flush;
			if (output) std::cerr << "completed: run=" << run << " component=" << component << " updates=" << result.stats.attempted << " accepted=" << result.stats.accepted
			          << " uphill_accepted=" << result.stats.uphill_accepted << " best_step=" << result.best_step
			          << " final_cost_log10=" << std::setprecision(17) << ct::cost_domain::to_log(final_cost) << '\n';
		});
		if (!save_times.empty())
			save_checkpoint("final", option.get<double>("time_limit_s"),
			                std::chrono::duration<double>(std::chrono::steady_clock::now() - run_start).count(),
			                final_component, final_attempt, agent);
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
		auto stream = example::output_file(prefix + ".bin", std::ios::out | std::ios::binary);
		h::Writer curve(stream, h::Kind::sa);
		auto result = run(option, curve);
		curve.flush();
		stream.close();
		example::write_result(option, result, ".bin");
		std::cout << "annealing: " << prefix << ".annealing.tsv\n";
	} catch (const std::exception& error) {
		std::cerr << "simulated_annealing: " << error.what() << '\n';
		return 1;
	}
}
