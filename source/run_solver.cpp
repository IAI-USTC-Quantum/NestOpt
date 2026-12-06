#include "solver_report.hpp"

#include <charconv>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <string>

int main(int argc, char** argv) {
	try {
		if (argc < 3 || argc > 5)
			throw std::invalid_argument("usage: solver.out NETWORK SECONDS [SEED [OUTPUT.tree]]");
		const std::string budget_text = argv[2];
		std::size_t end = 0;
		const double budget = std::stod(budget_text, &end);
		if (end != budget_text.size()) throw std::invalid_argument("invalid budget in seconds");
		nestopt::solver::validate_budget(budget);
		unsigned seed = 1;
		if (argc >= 4) {
			const std::string_view text = argv[3];
			const auto [p, error] = std::from_chars(text.data(), text.data() + text.size(), seed);
			if (error != std::errc{} || p != text.data() + text.size())
				throw std::invalid_argument("seed must be a nonnegative integer");
		}
		std::ifstream input(argv[1]);
		nestopt::TensorNetwork network;
		if (!(input >> network)) throw std::runtime_error("cannot read tensor network: " + std::string(argv[1]));
		std::seed_seq sequence{0xc07eU, seed};
		std::default_random_engine rng(sequence);
		const auto result = nestopt::solver::solve(network, budget, rng);
		if (argc == 5) {
			std::ofstream out(argv[4]);
			if (!(out << result.tree) || !out.flush()) throw std::runtime_error("cannot write output tree");
		} else {
			std::cout << result.tree;
		}
		std::cerr << std::setprecision(10) << "reduced_size=" << result.reduced_size << " seed=" << seed
		          << " budget_s=" << budget << " elapsed_s=" << result.elapsed_s
		          << " initial_log10_F=" << result.greedy_cost_log10 << " final_log10_F=" << result.cost_log10 << '\n';
		for (const auto& run : result.runs) example::report_solver_run(std::cerr, run);
	} catch (const std::exception& error) {
		std::cerr << "solver: " << error.what() << '\n';
		return 1;
	}
}
