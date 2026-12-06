#include "nestopt/reference_optimizer/slice_annealing.hpp"
#include "run_common.hpp"

#include <array>
#include <string_view>

namespace ct = nestopt;

namespace {
template<class T> T read_file(const std::string& name) {
	std::ifstream in(name);
	T value;
	if (!(in >> value)) throw std::runtime_error("cannot read " + name);
	return value;
}

void run(const char* file) {
	std::ifstream input(file);
	if (!input) throw std::runtime_error(std::string("cannot open option file: ") + file);
	OPTION::Option opt;
	input >> opt;
	const std::array<std::string_view, 9> keys{"tensor_file", "tree_input", "output_prefix", "seed", "num_slices",
	                                         "rounds", "rotations_per_round", "sa_tstart", "sa_tfinal"};
	for (const auto& [name, value] : opt)
		if (std::find(keys.begin(), keys.end(), name) == keys.end())
			throw std::invalid_argument("unknown slice SA option: " + name);
	for (auto key : keys)
		if (!opt.contains(std::string(key))) throw std::invalid_argument("missing option: " + std::string(key));
	const int k = opt.get<int>("num_slices"), rounds = opt.get<int>("rounds"),
	          rotations = opt.get<int>("rotations_per_round"), seed = opt.get<int>("seed");
	if (k < 1 || rounds < 1 || rotations < 0 || seed < 0)
		throw std::invalid_argument("num_slices and rounds must be positive; rotations_per_round and seed nonnegative");
	example::validate_nonnegative(opt, {"sa_tstart", "sa_tfinal"});
	ct::SliceAnnealingOptimizer sa;
	sa.num_slices = k;
	sa.rounds = rounds;
	sa.rotations_per_round = rotations;
	sa.initial_temperature = opt.get<double>("sa_tstart");
	sa.final_temperature = opt.get<double>("sa_tfinal");
	const auto tn = read_file<ct::TensorNetwork>(opt.get<std::string>("tensor_file"));
	const auto initial = read_file<ct::CompactTree>(opt.get<std::string>("tree_input"));
	if (!initial.slices.empty())
		std::cerr << "Using the input topology only; replacing " << initial.slices.size()
		          << " input cuts with " << k << " random cuts.\n";
	const auto& prefix = opt.get<std::string>("output_prefix");
	auto log = example::output_file(prefix + ".rounds.tsv");
	log << std::setprecision(17) << "round\ttemperature\telapsed_s\trotations_attempted\trotations_proposed\t"
	       "rotations_accepted\trelease_edge\tslice_edge\tswap_accepted\tbefore_swap_log10\t"
	       "proposed_log10\tcurrent_log10\tbest_log10\tbest_attempt\n";
	const auto start = std::chrono::steady_clock::now();
	sa.on_round = [&](const ct::SliceAnnealingRound& r) {
		const auto elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
		log << r.round << '\t' << r.temperature << '\t' << elapsed << '\t' << r.rotations.attempted << '\t'
		    << r.rotations.proposed << '\t' << r.rotations.accepted << '\t' << r.exchange.released << '\t'
		    << r.exchange.sliced << '\t' << r.exchange.accepted << '\t' << r.exchange.before << '\t'
		    << r.exchange.proposed << '\t' << r.current_log10 << '\t' << r.best_log10 << '\t' << r.best_attempt
		    << '\n' << std::flush;
	};
	auto rng = example::make_random_engine(seed);
	const auto result = sa.run(tn, initial.contractions, rng);
	example::output_file(prefix + ".best.tree") << result.best_tree;
	example::output_file(prefix + ".tree") << result.final_tree;
	auto summary = example::output_file(prefix + ".summary.tsv");
	summary << std::setprecision(17) << "seed\tinitial_log10\tbest_log10\tfinal_log10\tbest_attempt\t"
	           "rotations_attempted\trotations_accepted\tswaps_attempted\tswaps_accepted\tinitial_cut_ids\n"
	        << seed << '\t' << result.initial_log10 << '\t' << result.best_log10 << '\t' << result.final_log10
	        << '\t' << result.best_attempt << '\t' << result.rotations.attempted << '\t' << result.rotations.accepted
	        << '\t' << result.swap_attempts << '\t' << result.swap_accepted << '\t';
	for (std::size_t i = 0; i < result.initial_cuts.size(); ++i)
		summary << (i ? "," : "") << result.initial_cuts[i];
	summary << '\n';
	std::cout << std::setprecision(12) << "log10(total FLOPs): initial=" << result.initial_log10
	          << " best=" << result.best_log10 << " final=" << result.final_log10 << "; swaps accepted="
	          << result.swap_accepted << '/' << result.swap_attempts << '\n';
}
} // namespace

int main(int argc, char** argv) {
	try {
		if (argc != 2) throw std::invalid_argument("usage: slice_annealing.out option_file");
		run(argv[1]);
	} catch (const std::exception& e) {
		std::cerr << "slice annealing: " << e.what() << '\n';
		return 1;
	}
}
