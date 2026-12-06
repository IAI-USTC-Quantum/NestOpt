#include "nestopt/reference_optimizer/annealing.hpp"
#include "nestopt/reference_optimizer/nested.hpp"

#include <chrono>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <string>

namespace ct = nestopt;

int main(int argc, char** argv) {
	try {
		const char* usage = "usage: squeeze.out network input.tree output.tree target_log2 ceiling_log2 seed "
		    "{lo window steps | sa initial_T final_T rotations | nlo outer inner inner_steps attempts}";
		if (argc < 8) throw std::invalid_argument(usage);
		const std::string mode = argv[7];
		if (!((mode == "lo" && argc == 10) || (mode == "sa" && argc == 11) ||
		      (mode == "nlo" && argc == 12))) throw std::invalid_argument(usage);
		if (std::filesystem::exists(argv[3]) && std::filesystem::equivalent(argv[2], argv[3]))
			throw std::invalid_argument("output tree would overwrite the starting tree");
		auto positive = [](const char* text) {
			const int value = std::stoi(text);
			if (value <= 0) throw std::invalid_argument("expected a positive window size or step count");
			return static_cast<std::size_t>(value);
		};
		const ct::Squeeze objective(std::stod(argv[4]), std::stod(argv[5]));
		std::default_random_engine rng(std::stoul(argv[6]));
		std::ifstream input(argv[1]), input_tree(argv[2]);
		ct::TensorNetwork network;
		ct::CompactTree order;
		if (!(input >> network) || !(input_tree >> order)) throw std::runtime_error("cannot read inputs");
		ct::Tree tree(network);
		tree.load_tree(order);
		ct::Agent agent;
		agent.work_on(tree);
		auto scope = tree.global_window();
		if (!scope.connected) throw std::invalid_argument("supply a connected contraction tree");
		const auto start = std::chrono::steady_clock::now();
		std::cout << "step\tseconds\tinternal\tover_target\tover_ceiling\tmax_log2\tlog10_flops\n";
		std::cout << std::setprecision(12);
		std::int64_t prior = -1;
		auto report = [&](std::size_t step, ct::OptimizerEvent event) {
			const auto& nodes = *scope.internal_nodes;
			const auto score = objective.score(nodes);
			if (event == ct::OptimizerEvent::update && score == prior) return;
			prior = score;
			std::size_t over = 0, above_ceiling = 0;
			double largest = 0.;
			for (const auto* node : nodes) {
				const double w = node->val.this_weight;
				over += objective.over_target(w);
				above_ceiling += objective.over_ceiling(w);
				largest = std::max(largest, ct::cost_domain::weight_score_to_log(w));
			}
			const double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
			std::cout << step << '\t' << elapsed << '\t' << nodes.size() << '\t' << over << '\t'
			          << above_ceiling << '\t' << largest * std::numbers::ln10 / std::numbers::ln2
			          << '\t' << ct::cost_domain::to_log(tree.contraction_cost()) << '\n';
		};
		if (mode == "lo") {
			ct::LocalOptimizer lo;
			lo.size = positive(argv[8]);
			lo.stop.max_steps = positive(argv[9]);
			lo.exact.squeeze = objective;
			lo.callbacks.output = [&](const auto& p, const auto&, const auto&) { report(p.steps, p.event); };
			agent.optimize(scope, lo, scope.window_cost(), rng);
		} else if (mode == "sa") {
			ct::AnnealingOptimizer sa;
			sa.squeeze = objective;
			sa.schedule.initial_temperature = std::stod(argv[8]);
			sa.schedule.final_temperature = std::stod(argv[9]);
			sa.stop.max_steps = positive(argv[10]);
			sa.schedule.cooling_factor = sa.schedule.initial_temperature == sa.schedule.final_temperature ? 1. :
			    std::pow(sa.schedule.final_temperature / sa.schedule.initial_temperature,
			        1. / std::max<std::size_t>(1, *sa.stop.max_steps - 1));
			sa.best_policy = ct::AnnealingBestPolicy::restore;
			sa.output_interval_steps = 1000;
			sa.callbacks.output = [&](const auto& p, const auto&, const auto&) { report(p.step, p.event); };
			agent.optimize(scope, sa, scope.window_cost(), rng);
		} else {
			ct::NestedOptimizer nlo;
			nlo.squeeze = nlo.inner.exact.squeeze = objective;
			nlo.size = positive(argv[8]);
			nlo.inner.size = positive(argv[9]);
			nlo.inner.stop.max_steps = positive(argv[10]);
			nlo.stop.max_steps = positive(argv[11]);
			nlo.callbacks.output = [&](const auto& p, const auto&, const auto&) { report(p.step, p.event); };
			agent.optimize(scope, nlo, scope.window_cost(), rng);
		}
		tree.validate();
		std::ofstream out(argv[3]);
		out.exceptions(std::ios::badbit | std::ios::failbit);
		out << tree.compact_tree();
		out.close();
	} catch (const std::exception& e) {
		std::cerr << e.what() << '\n';
		return 1;
	}
}
