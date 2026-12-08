#include "nestopt/slice/search.hpp"

#include <charconv>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <string>
#include <string_view>

namespace fs = std::filesystem;
namespace sl = nestopt::slicing;

namespace {
constexpr auto usage = "Usage: nestopt-slice NETWORK INPUT.tree MAX_CUTS OUTPUT_DIR [-refine [ROUNDS]]"
                       " [--attempts N] [--inner-steps N] [--screen-steps N] [--seed N]";

unsigned number(std::string_view s, const char* field) {
	unsigned value;
	auto [end, ec] = std::from_chars(s.data(), s.data() + s.size(), value);
	if (ec != std::errc{} || end != s.data() + s.size())
		throw std::invalid_argument(std::string(field) + " must be a nonnegative integer");
	return value;
}

template <class T> T read(const fs::path& path) {
	std::ifstream in(path);
	T out;
	if (!(in >> out)) throw std::runtime_error("cannot read " + path.string());
	std::string extra;
	if (in >> extra) throw std::runtime_error("unexpected trailing data in " + path.string());
	return out;
}

void publish(const fs::path& stem, std::size_t start, const sl::Solution& sol, unsigned round) {
	const auto k = sol.tree.slices.size();
	const auto suffix = (k < 10 ? "_slice0" : "_slice") + std::to_string(k);
	auto dest = stem;
	if (k != start || !stem.filename().string().ends_with(suffix)) dest += suffix;
	dest += ".tree";
	auto tmp = dest;
	tmp += ".tmp";
	std::ofstream out(tmp);
	out.exceptions(std::ios::failbit | std::ios::badbit);
	out << sol.tree;
	out.close();
	fs::rename(tmp, dest);
	std::cerr << "cuts=" << k << " round=" << round << " log10_F_per_slice=" << sol.per_slice
	          << " log10_F_total=" << sol.total << " file=" << dest.string() << '\n';
}
}

int main(int argc, char** argv) try {
	if (argc == 2 && (std::string_view(argv[1]) == "--help" || std::string_view(argv[1]) == "-h")) {
		std::cout << usage << "\n\nSave NAME_sliceNN.tree for each total slice count from the input count to MAX_CUTS."
		          << "\nKeep the input stem when continuing: name_slice03.tree produces name_slice03_slice04.tree at four cuts. After each cut, run"
		          << " NLO(100,6) before choosing the next bond. OUTPUT_DIR must be new or empty.\n"
		          << "-refine   After the entire sweep, adjust bonds and transfer to neighboring counts"
		          << " (default: 2 rounds). Replace a file only if total cost decreases.\n"
		          << "Defaults: 600 NLO attempts per searchable component, 25000 inner LO(6) steps,"
		          << " 10000 LO(12) screening steps, seed 1.\n";
		return 0;
	}
	if (argc < 5) throw std::invalid_argument(usage);
	const unsigned max_cuts = number(argv[3], "MAX_CUTS");
	const fs::path dir(argv[4]);
	const auto stem = dir / fs::path(argv[2]).stem();
	unsigned rounds = 0, seed = 1;
	sl::Settings cfg;
	for (int i = 5; i < argc; ++i) {
		const std::string_view key(argv[i]);
		if (key == "-refine" || key == "--refine") {
			rounds = i + 1 < argc && argv[i + 1][0] != '-' ? number(argv[++i], "ROUNDS") : 2;
			if (!rounds) throw std::invalid_argument("ROUNDS must be positive");
		} else {
			if (i + 1 == argc) throw std::invalid_argument(usage);
			const auto value = number(argv[++i], "option value");
			if (key == "--seed") seed = value;
			else if (key == "--attempts" && value) cfg.attempts = value;
			else if (key == "--inner-steps" && value) cfg.inner_steps = value;
			else if (key == "--screen-steps" && value) cfg.screen_steps = value;
			else throw std::invalid_argument(usage);
		}
	}
	const auto net = read<nestopt::TensorNetwork>(argv[1]);
	const auto input = read<nestopt::CompactTree>(argv[2]);
	const auto dim = [&](int id) { return net.type == nestopt::TensorNetwork::Scale::log
	    ? net.log_bond_dimensions.at(id) : std::log10(net.bond_dimensions.at(id)); };
	std::size_t available = 0;
	for (std::size_t i = 0; i < net.bond_count(); ++i) available += dim(i) > 0.;
	if (max_cuts < input.slices.size() || max_cuts > available)
		throw std::invalid_argument("MAX_CUTS must be between the input slice count and the number of bonds with dimension > 1");
	for (const auto& cut : input.slices)
		if (dim(cut.edge) <= 0. || std::abs(dim(cut.edge) - cut.log_dimension) > 1.e-5)
			throw std::invalid_argument("sliced bond dimension does not match the network");
	std::vector<sl::Solution> levels{sl::evaluate(net, input)};
	if (fs::exists(dir) && (!fs::is_directory(dir) || !fs::is_empty(dir)))
		throw std::runtime_error("output directory is not empty: " + dir.string());
	fs::create_directories(dir);
	std::default_random_engine rng(seed);
	std::cerr << std::setprecision(12);
	const auto start = input.slices.size();
	publish(stem, start, levels.front(), 0);
	while (levels.back().tree.slices.size() < max_cuts) {
		auto next = sl::add_cut(net, levels.back(), cfg, rng);
		publish(stem, start, next, 0);
		if (rounds) levels.push_back(std::move(next));
		else levels.back() = std::move(next);
	}
	for (unsigned r = 0; r < rounds; ++r) {
		auto next = sl::envelope_round(net, levels, cfg, rng);
		for (std::size_t i = 0; i < next.size(); ++i) {
			if (sl::improves(next[i], levels[i])) publish(stem, start, next[i], r + 1);
			else next[i] = std::move(levels[i]);
		}
		levels = std::move(next);
	}
} catch (const std::exception& e) {
	std::cerr << "nestopt-slice: " << e.what() << '\n';
	return 1;
}
