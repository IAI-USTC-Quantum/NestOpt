#include "nestopt/reference_optimizer/annealing_local.hpp"
#include "nestopt/reference_optimizer/nested.hpp"

#include <chrono>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>

namespace ct = nestopt;

int main(int argc, char** argv) {
	try {
		const char* usage = "usage: transfer.out network input.tree output.tree alpha seed seconds "
		    "{lo window | nlo outer_window inner_window inner_steps | "
		    "nlo-sa outer_window inner_window sa_rotations inner_steps}";
		if (argc < 8) throw std::invalid_argument(usage);
		const std::string mode = argv[7];
		if (!((mode == "lo" && argc == 9) || (mode == "nlo" && argc == 11) || (mode == "nlo-sa" && argc == 12)))
			throw std::invalid_argument(usage);
		if (std::filesystem::exists(argv[3]) && std::filesystem::equivalent(argv[2], argv[3]))
			throw std::invalid_argument("output tree would overwrite its starting tree");
		const ct::AllPermuteCost objective(std::stod(argv[4]));
		std::default_random_engine rng(std::stoul(argv[5]));
		const double seconds = std::stod(argv[6]);
		if (!(seconds > 0. && std::isfinite(seconds))) throw std::invalid_argument("invalid search duration");
		auto count = [](const char* arg, int minimum) {
			const int n = std::stoi(arg);
			if (n < minimum) throw std::invalid_argument("invalid window size or step count");
			return static_cast<std::size_t>(n);
		};
		std::ifstream net_file(argv[1]), tree_file(argv[2]);
		ct::TensorNetwork net;
		ct::CompactTree initial;
		if (!(net_file >> net) || !(tree_file >> initial)) throw std::runtime_error("cannot read network or initial tree");
		ct::Tree tree(net);
		tree.load_tree(initial);
		ct::Agent agent;
		agent.work_on(tree);
		auto scope = tree.global_window();
		if (!scope.connected) throw std::invalid_argument("transfer pilot expects a connected contraction tree");

		ct::CompactTree best = initial;
		double best_score = 0.;
		std::size_t best_step = 0;
		std::cout << std::setprecision(17) << "attempt\tseconds\tlog10_F\tlog10_all_permute_elements\tlog10_score\tbest_attempt\n";
		const auto start = std::chrono::steady_clock::now();
		auto record = [&](std::size_t step, ct::OptimizerEvent event) {
			double q = ct::cost_domain::additive_zero();
			for (const auto* n : *scope.internal_nodes)
				q = ct::cost_domain::combine_cost(q, objective.transfer(n->val.this_weight,
				    n->left_child->val.this_weight, n->right_child->val.this_weight));
			const double f = tree.contraction_cost(), score = objective.combine(f, q);
			const bool improved = event == ct::OptimizerEvent::start || score < best_score;
			if (improved) {
				best_score = score;
				best_step = step;
				best = tree.compact_tree();
			}
			if (improved || event == ct::OptimizerEvent::finish) {
				const double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count();
				std::cout << step << '\t' << elapsed << '\t' << ct::cost_domain::to_log(f) << '\t'
				          << ct::cost_domain::to_log(q) << '\t' << ct::cost_domain::to_log(score) << '\t' << best_step << '\n';
			}
		};
		if (mode == "lo") {
			ct::LocalOptimizer lo;
			lo.size = count(argv[8], 3);
			lo.stop = {std::nullopt, seconds};
			lo.exact.transfer = objective;
			lo.callbacks.output = [&](const auto& p, const auto&, const auto&) { record(p.steps, p.event); };
			agent.optimize(scope, lo, scope.window_cost(), rng);
		} else {
			auto run_nested = [&](auto& nlo, auto& local, std::size_t inner_steps) {
				nlo.size = count(argv[8], 3);
				local.size = count(argv[9], 3);
				if (local.size > nlo.size) throw std::invalid_argument("inner window exceeds outer window");
				local.stop.max_steps = inner_steps;
				nlo.stop = {std::nullopt, seconds};
				nlo.transfer = local.exact.transfer = objective;
				nlo.callbacks.output = [&](const auto& p, const auto&, const auto&) { record(p.step, p.event); };
				agent.optimize(scope, nlo, scope.window_cost(), rng);
			};
			if (mode == "nlo") {
				ct::NestedOptimizer nlo;
				run_nested(nlo, nlo.inner, count(argv[10], 1));
			} else {
				ct::NestedOptimizer<ct::AnnealingLocalOptimizer<>> nlo;
				// SA keeps its local FLOP energy at T=1; only LO and the outer search use the joint objective.
				nlo.inner.sa.stop.max_steps = count(argv[10], 1);
				run_nested(nlo, nlo.inner.lo, count(argv[11], 1));
			}
		}
		std::ofstream out(argv[3]);
		out.exceptions(std::ios::badbit | std::ios::failbit);
		out << std::setprecision(17) << best;
		out.close();
	} catch (const std::exception& e) {
		std::cerr << e.what() << '\n';
		return 1;
	}
}
