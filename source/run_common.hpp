#ifndef NESTOPT_EXAMPLE_RUN_COMMON_HPP
#define NESTOPT_EXAMPLE_RUN_COMMON_HPP

#include "nestopt/agent.hpp"
#include "nestopt/builders/random.hpp"
#include "nestopt/builders/random_cluster.hpp"
#include "nestopt/preprocess/preprocess.hpp"
#include <option/option.hpp>

#include <bit>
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

inline void validate_nonnegative(const OPTION::Option& option, std::initializer_list<const char*> keys) {
	for (const auto* key : keys) {
		const double value = option.get<double>(key);
		if ((std::bit_cast<std::uint64_t>(value) & 0x7ff0000000000000ULL) == 0x7ff0000000000000ULL || value < 0.)
			throw std::invalid_argument(std::string(key) + " must be finite and nonnegative");
	}
}

inline OPTION::Option read_options(const char* path, const OPTION::Option& program_defaults) {
	std::ifstream input(path);
	if (!input)
		throw std::runtime_error("cannot open option file: " + std::string(path));
	const nestopt::RandomClusterCoarsenBuilder rcc;
	OPTION::Option defaults{
	    {"mode", std::string("new")}, {"tensor_file", std::string("tn/peps12_12.txt")},
	    {"snapshot_input", std::string("result.snapshot")}, {"output_prefix", std::string("result")},
	    {"tree_input", std::string("result.tree")}, {"seed", 4}, {"size_0", 6}, {"step_0", 1000},
	    {"time_limit_s", 0.}, {"randomness", 0.01}, {"exact_connected", true},
	    {"builder", std::string("random")}, {"build_trials", 1},
	    {"max_cluster_size", rcc.max_cluster_size}, {"cluster_beta", rcc.cluster_beta},
	    {"seed_beta", rcc.seed_beta}, {"singleton_merge_beta", rcc.singleton_merge_beta}};
	for (const auto& [key, value] : program_defaults)
		defaults.set(key, value);
	OPTION::Option option;
	input >> option;
	for (const auto& [key, value] : option) {
		if (!defaults.contains(key))
			throw std::invalid_argument("unknown option: " + key);
		if (value.index() != defaults.at(key).index())
			throw std::invalid_argument("invalid option type: " + key);
	}
	for (const auto& [key, value] : defaults)
		if (!option.contains(key))
			option.set(key, value);
	const auto& mode = option.get<std::string>("mode");
	if (mode != "new" && mode != "load" && mode != "resume")
		throw std::invalid_argument("mode must be new, load or resume");
	(void)nestopt::parse_preprocess_mode(option.get<std::string>("preprocess"));
	const int size = option.get<int>("size_0");
	if (size < 3)
		throw std::invalid_argument("size_0 must be at least 3");
	if (size >= std::numeric_limits<int>::digits ||
	    (std::size_t{1} << size) > std::numeric_limits<int>::max() / size)
		throw std::invalid_argument("size_0 exceeds the exact kernel's bitmask or table size");
	if (option.get<int>("step_0") < 0 || option.get<int>("seed") < 0)
		throw std::invalid_argument("step_0/seed must be nonnegative");
	const auto& builder = option.get<std::string>("builder");
	if (builder != "random" && builder != "rcc")
		throw std::invalid_argument("builder must be random or rcc");
	if (option.get<int>("build_trials") < 1 || option.get<int>("max_cluster_size") < 1)
		throw std::invalid_argument("build_trials and max_cluster_size must be positive");
	validate_nonnegative(option, {"randomness", "time_limit_s", "cluster_beta", "seed_beta", "singleton_merge_beta"});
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
	const auto& mode = option.get<std::string>("mode");
	if (mode == "resume") {
		std::ifstream input(option.get<std::string>("snapshot_input"));
		if (!input)
			throw std::runtime_error("cannot open snapshot: " + option.get<std::string>("snapshot_input"));
		return agent.load_tree(input);
	}
	std::ifstream input(option.get<std::string>("tensor_file"));
	nestopt::TensorNetwork network;
	if (!(input >> network))
		throw std::runtime_error("cannot read tensor network: " + option.get<std::string>("tensor_file"));
	auto tree = std::make_unique<nestopt::Tree<>>(network);
	agent.work_on(*tree);
	if (mode == "load") {
		std::ifstream tree_input(option.get<std::string>("tree_input"));
		nestopt::CompactTree compact_tree;
		if (!(tree_input >> compact_tree))
			throw std::runtime_error("cannot read contraction tree: " + option.get<std::string>("tree_input"));
		agent.load_tree(compact_tree);
	} else {
		build_initial_tree(agent, option, rand);
	}
	return tree;
}

inline std::ofstream output_file(const std::filesystem::path& path) {
	if (path.has_parent_path())
		std::filesystem::create_directories(path.parent_path());
	std::ofstream output(path);
	if (!output)
		throw std::runtime_error("cannot open output file: " + path.string());
	output.exceptions(std::ios::badbit | std::ios::failbit);
	return output;
}

struct Result {
	std::unique_ptr<nestopt::Tree<>> tree;
	nestopt::CompactTree compact_tree;
};

inline void write_result(const OPTION::Option& option, const Result& result) {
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
	          << "curve: " << prefix << ".csv\noptions: " << prefix << ".option\n"
	          << "preprocessing: " << prefix << ".preprocess.tsv\n";
}

} // namespace example

#endif
