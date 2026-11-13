#include "run_common.hpp"
#include "nestopt/comparison_optimizer/cotengra_annealing.hpp"
#include "nestopt/comparison_optimizer/cotengra_forest.hpp"

namespace ct = nestopt;

namespace {

ct::CotengraSubtreeSearch read_search(const std::string& value) {
	if (value == "random") return ct::CotengraSubtreeSearch::random;
	if (value == "bfs") return ct::CotengraSubtreeSearch::bfs;
	if (value == "dfs") return ct::CotengraSubtreeSearch::dfs;
	throw std::invalid_argument("subtree_search must contain random, bfs or dfs");
}

ct::CotengraRootSelection read_selection(const std::string& value) {
	if (value == "random") return ct::CotengraRootSelection::random;
	if (value == "max") return ct::CotengraRootSelection::maximum;
	if (value == "min") return ct::CotengraRootSelection::minimum;
	if (value == "descend") return ct::CotengraRootSelection::descend;
	throw std::invalid_argument("subtree_select must contain random, max, min or descend");
}

ct::CotengraForestOptimizer<> make_forest(const OPTION::Option& option) {
	ct::CotengraForestOptimizer<> optimizer;
	optimizer.options.num_trees = option.get<int>("forest_num_trees");
	optimizer.options.keep_fraction = option.get<double>("forest_keep_fraction");
	optimizer.num_restarts = option.get<int>("forest_num_restarts");
	optimizer.subtree.options.size = option.get<int>("subtree_size");
	optimizer.subtree.stop.max_steps = option.get<int>("subtree_maxiter");
	optimizer.secondary_weight = option.get<double>("secondary_weight");
	optimizer.searches.clear();
	for (const auto& value : option.get<std::vector<std::string>>("subtree_search"))
		optimizer.searches.push_back(read_search(value));
	optimizer.selections.clear();
	for (const auto& value : option.get<std::vector<std::string>>("subtree_select"))
		optimizer.selections.push_back(read_selection(value));
	optimizer.weights.clear();
	for (const auto& value : option.get<std::vector<std::string>>("subtree_weight")) {
		if (value != "flops" && value != "size")
			throw std::invalid_argument("subtree_weight must contain flops or size");
		optimizer.weights.push_back(value == "flops" ? ct::RootWeight::flops : ct::RootWeight::size);
	}
	optimizer.weight_powers = option.get<std::vector<double>>("subtree_weight_pwr");
	if (option.get<double>("time_limit_s") > 0.)
		optimizer.stop.time_limit_s = option.get<double>("time_limit_s");
	return optimizer;
}

OPTION::Option read_options(const char* path) {
	auto option = example::read_options(path, {
	    {"algorithm", std::string("forest")}, {"preprocess", std::string("none")}, {"log_interval_s", 0.1},
	    {"forest_num_trees", 8}, {"forest_num_restarts", 10}, {"forest_keep_fraction", 0.5},
	    {"subtree_size", 10}, {"subtree_maxiter", 100}, {"secondary_weight", 0.001},
	    {"subtree_search", std::vector<std::string>{"random", "bfs"}},
	    {"subtree_select", std::vector<std::string>{"random"}},
	    {"subtree_weight", std::vector<std::string>{"flops", "size"}},
	    {"subtree_weight_pwr", std::vector<double>{2.}},
	    {"sa_tstart", 2.}, {"sa_tfinal", 0.05}, {"sa_tsteps", 50}, {"sa_numiter", 50}}, false);
	const auto& method = option.get<std::string>("algorithm");
	if (method != "forest" && method != "sa")
		throw std::invalid_argument("algorithm must be forest or sa");
	example::validate_nonnegative(option, {"time_limit_s", "log_interval_s", "secondary_weight"});
	if (option.get<double>("log_interval_s") <= 0.)
		throw std::invalid_argument("log_interval_s must be positive");
	if (method == "sa") {
		if (option.get<int>("sa_tsteps") < 1 || option.get<int>("sa_numiter") < 1)
			throw std::invalid_argument("sa_tsteps and sa_numiter must be positive");
		if (option.get<bool>("require_connected_output"))
			throw std::invalid_argument("Cotengra SA requires require_connected_output l 0");
	} else {
		if (option.get<int>("forest_num_trees") < 1 || option.get<int>("forest_num_restarts") < 1 ||
		    option.get<int>("subtree_size") < 2 || option.get<int>("subtree_maxiter") < 1)
			throw std::invalid_argument("invalid forest counts or subtree size");
		(void)make_forest(option);
	}
	return option;
}

example::Result run(const OPTION::Option& option) {
	auto rand = example::make_random_engine(option.get<int>("seed"));
	ct::Agent agent;
	auto tree = example::initialize_tree(agent, option, rand);
	agent.work_on(*tree);
	auto window = tree->preprocessed_window();
	ct::prepare_connected_search(agent, window, rand);
	const auto prefix = option.get<std::string>("output_prefix");
	const auto method = option.get<std::string>("algorithm");
	auto curve = example::output_file(prefix + ".csv");
	auto summary = example::output_file(prefix + ".comparison.tsv");
	auto restarts = example::output_file(prefix + ".restarts.tsv");
	curve << std::setprecision(17) << "run,generation,tree,elapsed_s,cost_log10,best_cost_log10\n";
	summary << std::setprecision(17) << "run\talgorithm\tinitial_cost_log10\tfinal_cost_log10\tbest_cost_log10\ttime_to_best_s\telapsed_s\twork\n";
	double overall_best = agent.tree_cost();
	auto overall_best_tree = agent.compact_tree();
	example::run_restarts(agent, window, option.get<int>("restarts"), restarts, [&](std::size_t run) {
		const auto start = std::chrono::steady_clock::now();
		const double initial = agent.tree_cost();
		double best = initial, time_to_best = 0., next_log = 0.;
		const auto elapsed = [&] { return std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count(); };
		const auto report = [&](const auto& current, const ct::OptimizerIdentifier& id, bool force) {
			const double now = elapsed(), cost = current.tree_cost();
			const bool improved = cost < best;
			if (improved) { best = cost; time_to_best = now; }
			if (cost < overall_best) {
				overall_best = cost;
				overall_best_tree = current.compact_tree();
			}
			if (force || improved || now >= next_log) {
				curve << run << ',';
				if (!id.empty()) curve << id.back().generation;
				curve << ',';
				if (!id.empty()) curve << id.back().tree;
				curve << ',' << now << ',' << ct::cost_domain::to_log(cost) << ',' << ct::cost_domain::to_log(best) << '\n';
				next_log = now + option.get<double>("log_interval_s");
			}
		};
		report(agent, {}, true);
		std::size_t work = 0;
		if (method == "sa") {
			ct::CotengraAnnealingOptimizer optimizer;
			optimizer.schedule = {option.get<double>("sa_tstart"), option.get<double>("sa_tfinal"),
			    static_cast<std::size_t>(option.get<int>("sa_tsteps")), static_cast<std::size_t>(option.get<int>("sa_numiter"))};
			if (option.get<double>("time_limit_s") > 0.) optimizer.stop.time_limit_s = option.get<double>("time_limit_s");
			optimizer.callbacks.output = [&](const auto& progress, const auto& current, const auto& id) {
				report(current, id, progress.event == ct::OptimizerEvent::finish || progress.temperature_finished);
			};
			agent.optimize(window, optimizer, window.window_cost(), rand);
			work = optimizer.result.stats.attempted;
		} else {
			auto optimizer = make_forest(option);
			optimizer.subtree.callbacks.output = [&](const auto& progress, const auto& current, const auto& id) {
				report(current, id, false);
				if (progress.event == ct::OptimizerEvent::finish) work += progress.stats.solved;
			};
			optimizer.callbacks.output = [&](const auto& progress, const auto& current, const auto& id) {
				report(current, id, progress.batch_finished || progress.event == ct::OptimizerEvent::finish);
			};
			agent.optimize(window, optimizer, window.window_cost(), rand);
		}
		summary << run << '\t' << method << '\t' << ct::cost_domain::to_log(initial) << '\t'
		        << ct::cost_domain::to_log(agent.tree_cost()) << '\t' << ct::cost_domain::to_log(best) << '\t'
		        << time_to_best << '\t' << elapsed() << '\t' << work << '\n' << std::flush;
	});
	example::output_file(prefix + ".best.tree") << overall_best_tree;
	tree->validate();
	auto compact = tree->compact_tree();
	return {std::move(tree), std::move(compact)};
}

} // namespace

int main(int argc, char** argv) {
	try {
		if (argc != 2) throw std::invalid_argument("usage: cotengra.out option_file");
		const auto option = read_options(argv[1]);
		const auto result = run(option);
		example::write_result(option, result);
	} catch (const std::exception& error) {
		std::cerr << "cotengra comparison: " << error.what() << '\n';
		return 1;
	}
}
