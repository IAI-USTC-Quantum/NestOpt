#include "solver_report.hpp"

#include <charconv>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <string_view>

namespace {
constexpr char usage[] = "Usage: nestopt NETWORK SECONDS [SEED [OUTPUT.tree]]";
}

int main(int argc, char** argv) {
	try {
		if (argc == 2 && (std::string_view(argv[1]) == "--help" || std::string_view(argv[1]) == "-h")) {
			std::cout << usage << "\n\nFind a contraction order for a tensor network on one CPU core.\n"
			          << "  NETWORK      Text file of bond dimensions and tensor indices.\n"
			          << "  SECONDS      Search budget in seconds (at least 1).\n"
			          << "  SEED         Nonnegative integer (default: 1).\n"
			          << "  OUTPUT.tree  Where to write the contraction order (default: stdout).\n"
			          << "Search time and cost are reported on stderr.\n\n"
			          << "Example: nestopt network.txt 30 > result.tree\n";
			return 0;
		}
		if (argc < 3 || argc > 5) {
			std::cerr << usage << "\nSee 'nestopt --help' for arguments and an example.\n";
			return 1;
		}
		char* end = nullptr;
		const double budget = std::strtod(argv[2], &end);
		if (end == argv[2] || *end != '\0') throw std::invalid_argument("invalid budget in seconds: " + std::string(argv[2]));
		nestopt::solver::validate_budget(budget);
		unsigned seed = 1;
		if (argc >= 4) {
			const std::string_view text = argv[3];
			const auto [p, error] = std::from_chars(text.data(), text.data() + text.size(), seed);
			if (error != std::errc{} || p != text.data() + text.size())
				throw std::invalid_argument("seed must be a nonnegative integer");
		}
		std::ifstream input(argv[1]);
		if (!input) throw std::runtime_error("cannot open network file: " + std::string(argv[1]));
		nestopt::TensorNetwork network;
		if (!(input >> network)) throw std::runtime_error("invalid tensor network: " + std::string(argv[1]) +
			" (expected a scale, bond dimensions, and zero-based tensor index lists)");
		std::seed_seq sequence{0xc07eU, seed};
		std::default_random_engine rng(sequence);
		const auto result = nestopt::solver::solve(network, budget, rng);
		if (argc == 5) {
			std::ofstream out(argv[4]);
			if (!(out << result.tree) || !out.flush()) throw std::runtime_error("cannot write output tree: " + std::string(argv[4]));
		} else if (!(std::cout << result.tree) || !std::cout.flush()) {
			throw std::runtime_error("cannot write output tree to stdout");
		}
		std::cerr << std::setprecision(10) << "reduced_size=" << result.reduced_size << " seed=" << seed
		          << " budget_s=" << budget << " elapsed_s=" << result.elapsed_s
		          << " initial_log10_F=" << result.greedy_cost_log10 << " final_log10_F=" << result.cost_log10 << '\n';
		for (const auto& run : result.runs) example::report_solver_run(std::cerr, run);
	} catch (const std::exception& error) {
		std::cerr << "nestopt: " << error.what() << '\n';
		return 1;
	}
}
