#ifndef NESTOPT_EXAMPLE_RUN_COMMON_HPP
#define NESTOPT_EXAMPLE_RUN_COMMON_HPP

#include "nestopt/agent.hpp"
#include "nestopt/component_search.hpp"
#include "nestopt/builders/greedy.hpp"
#include "nestopt/builders/random.hpp"
#include "nestopt/builders/random_cluster.hpp"
#include "nestopt/preprocess/preprocess.hpp"
#include "nestopt/optimizers/exact.hpp"
#include <option/option.hpp>
#include <timer/budget_timer.hpp>

#include <bit>
#include <chrono>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <initializer_list>
#include <iostream>
#include <limits>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>

namespace example {

inline std::default_random_engine make_random_engine(int seed) {
	// Mix adjacent user seeds before initializing engines with correlated first draws.
	std::seed_seq sequence{0xc07eU, static_cast<unsigned>(seed)};
	return std::default_random_engine(sequence);
}

inline void validate_nonnegative(const OPTION::Option& option, std::initializer_list<const char*> keys) {
	for (const auto* key : keys) {
		const double value = option.get<double>(key);
		if ((std::bit_cast<std::uint64_t>(value) & 0x7ff0000000000000ULL) == 0x7ff0000000000000ULL || value < 0.)
			throw std::invalid_argument(std::string(key) + " must be finite and nonnegative");
	}
}

inline OPTION::Option read_options(const char* path, const OPTION::Option& program_defaults,
                                   bool local_options = true) {
	std::ifstream input(path);
	if (!input)
		throw std::runtime_error("cannot open option file: " + std::string(path));
	const nestopt::RandomClusterCoarsenBuilder rcc;
	const nestopt::GreedyBuilder greedy;
	OPTION::Option defaults{
	    {"mode", std::string("new")}, {"tensor_file", std::string("tn/peps12_12.txt")},
	    {"snapshot_input", std::string("result.snapshot")}, {"output_prefix", std::string("result")},
	    {"tree_input", std::string("result.tree")}, {"seed", 4}, {"restarts", 0},
	    {"require_connected_output", true}, {"time_limit_s", 0.}, {"component_floor_fraction", 0.1},
	    {"builder", std::string("random")}, {"build_trials", 1},
	    {"greedy_costmod", greedy.costmod}, {"greedy_temperature", greedy.temperature},
	    {"max_cluster_size", rcc.max_cluster_size}, {"cluster_beta", rcc.cluster_beta},
	    {"seed_beta", rcc.seed_beta}, {"singleton_merge_beta", rcc.singleton_merge_beta}};
	if (local_options) {
		defaults.set("size_0", 6);
		defaults.set("step_0", 1000);
		defaults.set("randomness", 0.01);
		defaults.set("exact_connected", true);
	}
	for (const auto& [key, value] : program_defaults)
		defaults.set(key, value);
	OPTION::Option option;
	input >> option;
	for (auto& [key, value] : option) {
		if (!defaults.contains(key))
			throw std::invalid_argument("unknown option: " + key);
		if (std::holds_alternative<long long>(defaults.at(key)) && std::holds_alternative<int>(value))
			value = static_cast<long long>(std::get<int>(value));
		if (value.index() != defaults.at(key).index())
			throw std::invalid_argument("invalid option type: " + key);
	}
	for (const auto& [key, value] : defaults)
		if (!option.contains(key))
			option.set(key, value);
	const auto& mode = option.get<std::string>("mode");
	if (mode != "new" && mode != "load" && mode != "resume")
		throw std::invalid_argument("mode must be new, load or resume");
	const auto preprocessing = nestopt::parse_preprocess_mode(option.get<std::string>("preprocess"));
	option.set("preprocess", std::string(nestopt::preprocess_mode_name(preprocessing)));
	if (local_options) {
		const int size = option.get<int>("size_0");
		if (size < 3)
			throw std::invalid_argument("size_0 must be at least 3");
		if (size >= std::numeric_limits<int>::digits ||
		    (std::size_t{1} << size) > std::numeric_limits<int>::max() / size)
			throw std::invalid_argument("size_0 exceeds the exact kernel's bitmask or table size");
		if (option.get<int>("step_0") < 0)
			throw std::invalid_argument("step_0 must be nonnegative");
		validate_nonnegative(option, {"randomness", "time_limit_s"});
	}
	if (option.get<int>("seed") < 0)
		throw std::invalid_argument("seed must be nonnegative");
	if (option.get<int>("restarts") < 0)
		throw std::invalid_argument("restarts must be nonnegative");
	validate_nonnegative(option, {"time_limit_s", "component_floor_fraction"});
	if (option.get<double>("component_floor_fraction") > 1.)
		throw std::invalid_argument("component_floor_fraction must be between zero and one");
	const auto& builder = option.get<std::string>("builder");
	if (builder != "random" && builder != "rcc" && builder != "greedy")
		throw std::invalid_argument("builder must be random, rcc or greedy");
	nestopt::GreedyBuilder{option.get<double>("greedy_costmod"), option.get<double>("greedy_temperature")}.validate();
	if (option.get<int>("build_trials") < 1 || option.get<int>("max_cluster_size") < 1)
		throw std::invalid_argument("build_trials and max_cluster_size must be positive");
	validate_nonnegative(option, {"cluster_beta", "seed_beta", "singleton_merge_beta"});
	return option;
}

template <typename Builder>
void build_initial_tree(nestopt::Agent<>& agent, Builder&& builder,
                        const OPTION::Option& option, std::default_random_engine& rand) {
	const int trials = option.get<int>("build_trials");
	const auto mode = nestopt::parse_preprocess_mode(option.get<std::string>("preprocess"));
	agent.build_tree(nestopt::Preprocess<int>{mode}, builder, rand, trials);
}

inline void build_initial_tree(nestopt::Agent<>& agent, const OPTION::Option& option,
                               std::default_random_engine& rand) {
	if (option.get<std::string>("builder") == "random") {
		build_initial_tree(agent, nestopt::RandomBuilder{}, option, rand);
	} else if (option.get<std::string>("builder") == "greedy") {
		build_initial_tree(agent, nestopt::GreedyBuilder{option.get<double>("greedy_costmod"),
		                                               option.get<double>("greedy_temperature")}, option, rand);
	} else {
		nestopt::RandomClusterCoarsenBuilder builder;
		builder.max_cluster_size = option.get<int>("max_cluster_size");
		builder.cluster_beta = option.get<double>("cluster_beta");
		builder.seed_beta = option.get<double>("seed_beta");
		builder.singleton_merge_beta = option.get<double>("singleton_merge_beta");
		build_initial_tree(agent, builder, option, rand);
	}
}

inline std::unique_ptr<nestopt::Tree<>> initialize_tree(
    nestopt::Agent<>& agent, const OPTION::Option& option, std::default_random_engine& rand) {
	agent.set_require_connected_output(option.get<bool>("require_connected_output"));
	const auto& mode = option.get<std::string>("mode");
	if (mode == "resume") {
		std::ifstream input(option.get<std::string>("snapshot_input"));
		if (!input)
			throw std::runtime_error("cannot open snapshot: " + option.get<std::string>("snapshot_input"));
		auto tree = nestopt::Tree<>::read(input);
		tree->fix_cost();
		return tree;
	}
	std::ifstream input(option.get<std::string>("tensor_file"));
	nestopt::TensorNetwork network;
	if (!(input >> network))
		throw std::runtime_error("cannot read tensor network: " + option.get<std::string>("tensor_file"));
	auto tree = std::make_unique<nestopt::Tree<>>(network);
	if (mode == "load") {
		std::ifstream tree_input(option.get<std::string>("tree_input"));
		nestopt::CompactTree compact_tree;
		if (!(tree_input >> compact_tree))
			throw std::runtime_error("cannot read contraction tree: " + option.get<std::string>("tree_input"));
		tree->load_tree(compact_tree);
	} else {
		agent.work_on(*tree);
		build_initial_tree(agent, option, rand);
	}
	return tree;
}

inline std::ofstream output_file(const std::filesystem::path& path,
                                std::ios::openmode mode = std::ios::out) {
	if (path.has_parent_path())
		std::filesystem::create_directories(path.parent_path());
	std::ofstream output(path, mode);
	if (!output)
		throw std::runtime_error("cannot open output file: " + path.string());
	output.exceptions(std::ios::badbit | std::ios::failbit);
	return output;
}

inline constexpr std::size_t component_exact_size = 16;

inline bool use_component_exact(const nestopt::Agent<>& agent, const nestopt::TreeWindow<>& window) {
	return agent.require_connected_output() && window.leaves->size() <= component_exact_size;
}

inline bool optimize_component_exact(nestopt::Agent<>& agent, nestopt::TreeWindow<>& window,
                                     std::default_random_engine& rand) {
	struct Optimizer : nestopt::CountedOptimizer {
		bool run(nestopt::Agent<>& current, double cost, std::default_random_engine& random) {
			nestopt::ExactOptimizer exact;
			exact.randomness = 0.;
			const bool result = exact.run(current, cost, random);
			// Repair the component before its ancestors, while frontier counts are active.
			current.fix_cost(true);
			return result;
		}
	} optimizer;
	return agent.optimize(window, optimizer, window.window_cost(), rand);
}

// One Agent visits component windows serially. Only time, not iteration counts,
// is divided; each callback retains its optimizer's own stopping conditions.
template <typename Search>
void run_components(nestopt::Agent<>& agent, nestopt::TreeWindow<>& whole,
                    const OPTION::Option& option, std::size_t run, std::ostream& summary,
                    Search&& search) {
	auto& tree = agent.tree();
	const bool separated = agent.require_connected_output();
	std::vector<nestopt::TreeWindow<>> windows;
	if (separated)
		windows = tree.component_windows();
	else
		windows.emplace_back(whole);
	std::vector<double> weights;
	for (const auto& window : windows) {
		const double size = window.leaves->size();
		weights.push_back(size >= 3. ? size * size : 0.);
	}
	TIMER::BudgetTimer total;
	if (option.get<double>("time_limit_s") > 0.)
		total = TIMER::BudgetTimer(option.get<double>("time_limit_s"));
	auto timers = total.split(weights, option.get<double>("component_floor_fraction"));
	try {
		for (std::size_t i = 0; i < windows.size(); ++i) {
			auto& window = windows[i];
			if (separated)
				agent.work_on(tree, window.root);
			const double initial = agent.component_cost();
			auto& timer = timers[i];
			timer.start();
			search(window, i, timer);
			whole.connected = whole.connected && window.connected;
			agent.fix_ancestors(window);
			agent.validate_connected_tree();
			summary << std::setprecision(17) << run << '\t' << i << '\t' << window.leaves->size() << '\t'
			        << timer.budget().value_or(0.) << '\t' << timer.elapsed() << '\t'
			        << nestopt::cost_domain::to_log(initial) << '\t'
			        << nestopt::cost_domain::to_log(agent.component_cost()) << '\t'
			        << nestopt::cost_domain::to_log(agent.tree_cost()) << '\t'
			        << (window.leaves->size() <= 2 ? "trivial" : use_component_exact(agent, window) ? "exact" : "iterative")
			        << '\n' << std::flush;
		}
	} catch (...) {
		agent.work_on(tree);
		throw;
	}
	agent.work_on(tree);
}

inline std::ofstream component_summary(const OPTION::Option& option) {
	auto output = output_file(option.get<std::string>("output_prefix") + ".components.tsv");
	output << "run\tcomponent\tsize\tbudget_s\telapsed_s\tinitial_component_cost_log10\t"
	          "final_component_cost_log10\ttree_cost_log10\tmethod\n";
	return output;
}

// A restart repeats a complete search from the same tree, not its builder.
// The callback owns the optimizer and RNG; this policy does not reseed either.
template <typename Agent, typename Search>
std::size_t run_restarts(Agent& agent, typename Agent::Window& window, int restarts,
                         std::ostream& summary, Search&& search) {
	if (restarts < 0)
		throw std::invalid_argument("restarts must be nonnegative");
	using Clock = std::chrono::steady_clock;
	const auto start = Clock::now();
	agent.validate_connected_tree();
	const auto initial = agent.back_up(window);
	auto best = initial;
	const double initial_cost = agent.tree_cost();
	double best_cost = initial_cost;
	std::size_t best_run = 0;
	summary << std::setprecision(17)
	        << "run\tinitial_cost_log10\tfinal_cost_log10\tbest_cost_log10\tbest_run\telapsed_s\ttotal_elapsed_s\n";
	for (std::size_t run = 0; run <= static_cast<std::size_t>(restarts); ++run) {
		const auto run_start = Clock::now();
		if (run != 0) {
			agent.restore(window, initial);
			agent.fix_ancestors(window);
		}
		search(run);
		const double cost = agent.tree_cost();
		if (run == 0 || cost < best_cost) {
			best = agent.back_up(window);
			best_cost = cost;
			best_run = run;
		}
		const auto now = Clock::now();
		summary << run << '\t' << nestopt::cost_domain::to_log(initial_cost) << '\t'
		        << nestopt::cost_domain::to_log(cost) << '\t' << nestopt::cost_domain::to_log(best_cost) << '\t'
		        << best_run << '\t' << std::chrono::duration<double>(now - run_start).count() << '\t'
		        << std::chrono::duration<double>(now - start).count() << '\n' << std::flush;
	}
	agent.restore(window, best);
	agent.fix_ancestors(window);
	std::cerr << "searches=" << static_cast<std::size_t>(restarts) + 1 << " best_run=" << best_run
	          << " final_cost_log10=" << std::setprecision(17) << nestopt::cost_domain::to_log(best_cost)
	          << " total_elapsed_s=" << std::chrono::duration<double>(Clock::now() - start).count() << '\n';
	return best_run;
}

struct Result {
	std::unique_ptr<nestopt::Tree<>> tree;
	nestopt::CompactTree compact_tree;
};

inline void write_result(const OPTION::Option& option, const Result& result,
                         const char* curve_extension = ".csv") {
	const auto prefix = option.get<std::string>("output_prefix");
	auto snapshot = output_file(prefix + ".snapshot");
	result.tree->write(snapshot);
	snapshot.close();
	auto tree_output = output_file(prefix + ".tree");
	tree_output << result.compact_tree;
	tree_output.close();
	auto settings = output_file(prefix + ".option");
	settings << std::setprecision(17) << option;
	settings.close();
	const auto preprocessing = result.tree->preprocessing_summary();
	const bool has_preprocessing = preprocessing.contractions != 0;
	const double preprocessing_log10 = has_preprocessing ?
	                                        nestopt::cost_domain::to_log(preprocessing.total_cost) :
	                                        0.;
	const double final_log10 = nestopt::cost_domain::to_log(result.tree->contraction_cost());
	auto preprocessing_output = output_file(prefix + ".preprocess.tsv");
	preprocessing_output << std::setprecision(17)
	                     << "configured_mode\tcontractions\tpreprocess_cost_log10\t"
	                        "final_cost_log10\tlog10_preprocess_fraction\n"
	                     << option.get<std::string>("preprocess") << '\t'
	                     << preprocessing.contractions << '\t';
	if (has_preprocessing)
		preprocessing_output << preprocessing_log10;
	else
		preprocessing_output << "-inf";
	preprocessing_output << '\t' << final_log10 << '\t';
	if (has_preprocessing)
		preprocessing_output << preprocessing_log10 - final_log10;
	else
		preprocessing_output << "-inf";
	preprocessing_output << '\n';
	preprocessing_output.close();
	std::cerr << "preprocessing: mode=" << option.get<std::string>("preprocess")
	          << " contractions=" << preprocessing.contractions << " cost_log10=";
	if (has_preprocessing)
		std::cerr << preprocessing_log10 << " log10_fraction=" << preprocessing_log10 - final_log10;
	else
		std::cerr << "-inf log10_fraction=-inf";
	std::cerr << '\n';
	std::cout << "snapshot: " << prefix << ".snapshot\ntree: " << prefix << ".tree\n"
	          << "curve: " << prefix << curve_extension << "\noptions: " << prefix << ".option\n"
	          << "preprocessing: " << prefix << ".preprocess.tsv\n"
	          << "restarts: " << prefix << ".restarts.tsv\n";
}

} // namespace example

#endif
