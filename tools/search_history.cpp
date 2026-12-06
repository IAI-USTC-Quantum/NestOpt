#include "../source/search_history.hpp"

#include <filesystem>
#include <fstream>
#include <iostream>
#include <optional>
#include <system_error>
#include <tuple>
#include <fcntl.h>
#include <unistd.h>

namespace fs = std::filesystem;
namespace h = example::history;

constexpr std::string_view lo_header =
    "step,cost_log10,weight_log10,run,component,elapsed_s,best_cost_log10,best_weight_log10,best_step,accepted";
constexpr std::string_view nlo_header =
    "step,window,trial,accepted,before_cost_log10,proposed_cost_log10,cost_log10,weight_log10,run,"
    "before_acceptance_cost_log10,proposed_acceptance_cost_log10,component,elapsed_s,best_cost_log10,best_weight_log10,best_step";

template <typename T> T number(std::string_view text) {
	T value{};
	const auto [end, error] = std::from_chars(text.data(), text.data() + text.size(), value);
	if (error != std::errc{} || end != text.data() + text.size())
		throw std::runtime_error("invalid numeric field: " + std::string(text));
	return value;
}

class CsvReader {
	std::ifstream input_;
	std::string line_;
	std::optional<h::Record> previous_;
	std::optional<h::BestRecord> scope_best_;
	std::uint32_t trial_ = 0;
  public:
	h::Kind kind;
	std::optional<h::BestRecord> best;
	explicit CsvReader(const fs::path& path) : input_(path) {
		if (!std::getline(input_, line_))
			throw std::runtime_error("missing CSV header");
		if (line_ == lo_header)
			kind = h::Kind::lo;
		else if (line_ == nlo_header)
			kind = h::Kind::nlo;
		else
			throw std::runtime_error("unsupported CSV schema");
	}

	bool next(h::Record& row) {
		if (!std::getline(input_, line_)) {
			if (!input_.eof())
				throw std::runtime_error("CSV read failed");
			return false;
		}
		std::array<std::string_view, 16> fields;
		std::size_t start = 0, count = 0;
		for (;;) {
			if (count == fields.size())
				throw std::runtime_error("too many CSV fields");
			const auto end = line_.find(',', start);
			fields[count++] = std::string_view(line_).substr(start, end == std::string::npos ? end : end - start);
			if (end == std::string::npos)
				break;
			start = end + 1;
		}
		if (count != (kind == h::Kind::lo ? 10 : 16))
			throw std::runtime_error("incomplete CSV row");
		const auto integer = [&](unsigned i) { return number<std::uint32_t>(fields[i]); };
		const auto real = [&](unsigned i) {
			const double value = number<double>(fields[i]);
			if ((std::bit_cast<std::uint64_t>(value) & 0x7fffffffffffffffULL) > 0x7ff0000000000000ULL)
				throw std::runtime_error("NaN in CSV");
			return value;
		};
		row = {};
		row.attempt = integer(0);
		const bool nlo = kind == h::Kind::nlo;
		const double cost = real(nlo ? 6 : 1), weight = real(nlo ? 7 : 2), elapsed = real(nlo ? 12 : 5);
		row.cost = h::single(cost);
		row.weight = h::single(weight);
		row.elapsed = h::single(elapsed);
		row.run = integer(nlo ? 8 : 3);
		row.component = integer(nlo ? 11 : 4);
		const auto best_attempt = integer(nlo ? 15 : 8);
		const double best_cost = real(nlo ? 13 : 6), best_weight = real(nlo ? 14 : 7);
		const auto accepted = integer(nlo ? 3 : 9);
		if (accepted > 1 || elapsed < 0. || elapsed == std::numeric_limits<double>::infinity())
			throw std::runtime_error("invalid acceptance flag or time");
		row.accepted = accepted != 0;
		const bool same_scope = previous_ && previous_->run == row.run && previous_->component == row.component;
		if ((same_scope && row.attempt != std::uint64_t(previous_->attempt) + 1) ||
		    (!same_scope && row.attempt != 0))
			throw std::runtime_error("legacy CSV has missing attempts");
		if (!same_scope) {
			scope_best_.reset();
			trial_ = 0;
		}
		if (best_attempt == row.attempt)
			scope_best_ = h::BestRecord{row.run, row.component, h::u32(row.attempt), cost, weight, elapsed};
		if (!scope_best_ || scope_best_->attempt != best_attempt ||
		    scope_best_->cost != best_cost || scope_best_->weight != best_weight)
			throw std::runtime_error("best summary does not match its original attempt");
		if (!best || best_cost < best->cost ||
		    (best_cost == best->cost && best->run == row.run && best->component == row.component))
			best = scope_best_;
		if (nlo) {
			row.window = integer(1);
			const auto trial = integer(2);
			trial_ = row.attempt == 0 ? 0 : (same_scope && row.window == previous_->window ? trial_ + 1 : 1);
			if (trial != trial_)
				throw std::runtime_error("invalid legacy window/trial sequence");
			const auto before = h::single(real(4)), proposed = h::single(real(5));
			row.other_cost = row.accepted ? before : proposed;
			if (row.cost != (row.accepted ? proposed : before))
				throw std::runtime_error("current cost disagrees with acceptance flag");
		}
		previous_ = row;
		return true;
	}
};

struct Verification {
	std::uint64_t rows;
	std::uint32_t last_attempt;
	h::BestRecord best;
};

Verification verify(const fs::path& csv, const fs::path& binary) {
	CsvReader source(csv);
	std::ifstream input(binary, std::ios::binary);
	h::Reader reader(input);
	if (reader.kind != source.kind)
		throw std::runtime_error("method mismatch");
	h::Record expected, actual;
	std::uint64_t count = 0;
	std::uint32_t last_attempt = 0;
	while (source.next(expected)) {
		if (!reader.next(actual) ||
		    std::tie(expected.attempt, expected.run, expected.component, expected.cost, expected.weight,
		             expected.elapsed, expected.accepted, expected.window, expected.other_cost) !=
		    std::tie(actual.attempt, actual.run, actual.component, actual.cost, actual.weight,
		             actual.elapsed, actual.accepted, actual.window, actual.other_cost))
			throw std::runtime_error("verification mismatch at row " + std::to_string(count));
		last_attempt = expected.attempt;
		++count;
	}
	if (!count || reader.next(actual))
		throw std::runtime_error("record count mismatch");
	return {count, last_attempt, *source.best};
}

void sync_path(const fs::path& path) {
	const int fd = ::open(path.c_str(), O_RDONLY);
	if (fd < 0)
		throw std::system_error(errno, std::generic_category(), "open for fsync");
	const int result = ::fsync(fd), saved = errno;
	::close(fd);
	if (result != 0)
		throw std::system_error(saved, std::generic_category(), "fsync");
}

void create_exclusive(const fs::path& path) {
	const int fd = ::open(path.c_str(), O_CREAT | O_EXCL | O_WRONLY, 0644);
	if (fd < 0)
		throw std::system_error(errno, std::generic_category(), "create temporary file");
	::close(fd);
}

void publish(const fs::path& temporary, const fs::path& destination) {
	// Publish without replacing another process's output.
	if (::link(temporary.c_str(), destination.c_str()) != 0)
		throw std::system_error(errno, std::generic_category(), "publish output");
	fs::remove(temporary);
}

void convert(const fs::path& csv, const fs::path& binary, bool remove, bool verify_only,
             std::uint32_t trials, std::optional<std::uint32_t> expected_attempt) {
	fs::path best_path = binary;
	best_path.replace_extension(".best.tsv");
	if (csv == binary || csv == best_path || fs::is_symlink(csv) || fs::is_symlink(binary) ||
	    fs::is_symlink(best_path) || !fs::is_regular_file(csv))
		throw std::runtime_error("source and destinations must be distinct regular files");
	const auto original_size = fs::file_size(csv);
	const auto modified = fs::last_write_time(csv);
	const auto parent = binary.has_parent_path() ? binary.parent_path() : fs::path(".");
	const auto suffix = ".partial." + std::to_string(::getpid());
	const fs::path temporary = binary.string() + suffix, best_temporary = best_path.string() + suffix;
	bool own_binary = false, own_best = false;
	try {
		if (!verify_only) {
			if (fs::exists(binary))
				throw std::runtime_error("destination already exists; use verify to validate it");
			create_exclusive(temporary);
			own_binary = true;
			CsvReader source(csv);
			std::ofstream output(temporary, std::ios::binary);
			output.exceptions(std::ios::badbit | std::ios::failbit);
			h::Writer writer(output, source.kind, source.kind == h::Kind::nlo ? trials : 0);
			h::Record row;
			while (source.next(row))
				writer.append(row);
			writer.flush();
			output.close();
			sync_path(temporary);
		}
		const auto checked = verify(csv, verify_only ? binary : temporary);
		if (expected_attempt && checked.last_attempt != *expected_attempt)
			throw std::runtime_error("trajectory did not reach the expected attempt count");
		if (!fs::exists(best_path)) {
			create_exclusive(best_temporary);
			own_best = true;
			std::ofstream output(best_temporary);
			output.exceptions(std::ios::badbit | std::ios::failbit);
			h::write_best(output, checked.best);
			output.close();
			sync_path(best_temporary);
		}
		std::ifstream best_input(own_best ? best_temporary : best_path);
		if (h::read_best(best_input) != checked.best)
			throw std::runtime_error("best summary verification mismatch");
		if (fs::file_size(csv) != original_size || fs::last_write_time(csv) != modified)
			throw std::runtime_error("CSV changed during conversion; original retained");
		if (own_binary) {
			publish(temporary, binary);
			own_binary = false;
		} else {
			sync_path(binary);
		}
		if (own_best) {
			publish(best_temporary, best_path);
			own_best = false;
		} else {
			sync_path(best_path);
		}
		sync_path(parent);
		if (remove) {
			fs::remove(csv);
			sync_path(csv.has_parent_path() ? csv.parent_path() : fs::path("."));
		}
		std::cout << checked.rows << '\t' << original_size << '\t' << fs::file_size(binary)
		          << '\t' << fs::file_size(best_path) << '\n';
	} catch (...) {
		std::error_code ignored;
		if (own_binary) fs::remove(temporary, ignored);
		if (own_best) fs::remove(best_temporary, ignored);
		throw;
	}
}

void dump(const fs::path& binary, const fs::path& csv) {
	if (fs::exists(csv))
		throw std::runtime_error("dump destination exists");
	std::ifstream input(binary, std::ios::binary);
	h::Reader reader(input);
	std::ofstream output(csv);
	output.exceptions(std::ios::badbit | std::ios::failbit);
	output << std::setprecision(17);
	if (reader.kind == h::Kind::sa) {
		output << "event,run,step,total_steps,temperature,proposed,accepted,cost_log10,best_cost_log10,component,elapsed_s,weight_log10,phase\n";
		h::Record row;
		std::optional<std::pair<std::uint32_t, std::uint32_t>> scope;
		std::uint64_t previous_steps = 0, last_attempt = 0;
		while (reader.next(row)) {
			const auto next_scope = std::pair{row.run, row.component};
			if (scope != next_scope) {
				previous_steps = scope && scope->first == row.run ? previous_steps + last_attempt : 0;
				scope = next_scope;
			}
			output << h::sa_events[static_cast<unsigned>(row.event)] << ',' << row.run << ',' << row.attempt << ','
			       << previous_steps + row.attempt << ',' << row.temperature << ',' << row.proposed << ','
			       << row.accepted << ',' << row.cost << ',';
			// Best is not stored per sample; only the selected final state is known here.
			if (row.event == h::SaEvent::best) output << row.cost;
			else output << "nan";
			output << ',' << row.component << ',' << row.elapsed << ',' << row.weight << ','
			       << h::sa_phases[static_cast<unsigned>(row.phase)] << '\n';
			last_attempt = row.attempt;
		}
		output.close();
		return;
	}
	output << "step,cost_log10,weight_log10,run,component,elapsed_s,accepted";
	if (reader.kind == h::Kind::nlo)
		output << ",window,before_cost_log10,proposed_cost_log10,other_cost_log10";
	output << '\n';
	h::Record row;
	while (reader.next(row)) {
		output << row.attempt << ',' << row.cost << ',' << row.weight << ',' << row.run << ',' << row.component
		       << ',' << row.elapsed << ',' << row.accepted;
		if (reader.kind == h::Kind::nlo)
			output << ',' << row.window << ',' << (row.accepted ? row.other_cost : row.cost)
			       << ',' << (row.accepted ? row.cost : row.other_cost) << ',' << row.other_cost;
		output << '\n';
	}
	output.close();
}

int main(int argc, char** argv) {
	try {
		if (argc < 4)
			throw std::invalid_argument("usage: search_history.out convert|verify CSV BIN [--delete-source] [--trials N] [--expected-attempt N]; dump BIN CSV");
		const std::string mode = argv[1];
		bool remove = false;
		std::uint32_t trials = 0;
		std::optional<std::uint32_t> expected_attempt;
		for (int i = 4; i < argc; ++i) {
			const std::string flag = argv[i];
			if (flag == "--delete-source")
				remove = true;
			else if (flag == "--trials" && i + 1 < argc)
				trials = number<std::uint32_t>(argv[++i]);
			else if (flag == "--expected-attempt" && i + 1 < argc)
				expected_attempt = number<std::uint32_t>(argv[++i]);
			else
				throw std::invalid_argument("unknown option: " + flag);
		}
		if (mode == "dump" && argc == 4)
			dump(argv[2], argv[3]);
		else if (mode == "convert" || mode == "verify")
			convert(argv[2], argv[3], remove, mode == "verify", trials, expected_attempt);
		else
			throw std::invalid_argument("unknown action");
	} catch (const std::exception& error) {
		std::cerr << "search_history: " << error.what() << '\n';
		return 1;
	}
}
