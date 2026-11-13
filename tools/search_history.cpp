#include "../source/search_history.hpp"

#include <charconv>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <string_view>
#include <system_error>
#include <tuple>
#include <fcntl.h>
#include <sys/stat.h>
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
  public:
	h::Kind kind;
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
			const auto value = number<double>(fields[i]);
			const auto bits = std::bit_cast<std::uint64_t>(value) & 0x7fffffffffffffffULL;
			if (bits > 0x7ff0000000000000ULL)
				throw std::runtime_error("NaN in CSV");
			return h::single(value);
		};
		row = {};
		row.step = integer(0);
		const bool nlo = kind == h::Kind::nlo;
		row.cost = real(nlo ? 6 : 1);
		row.weight = real(nlo ? 7 : 2);
		row.run = integer(nlo ? 8 : 3);
		row.component = integer(nlo ? 11 : 4);
		row.elapsed = real(nlo ? 12 : 5);
		row.best_cost = real(nlo ? 13 : 6);
		row.best_weight = real(nlo ? 14 : 7);
		row.best_step = integer(nlo ? 15 : 8);
		const auto accepted = integer(nlo ? 3 : 9);
		if (accepted > 1)
			throw std::runtime_error("invalid acceptance flag");
		row.accepted = accepted != 0;
		if (nlo) {
			row.window = integer(1);
			row.trial = integer(2);
			const auto before = real(4), proposed = real(5);
			row.other_cost = row.accepted ? before : proposed;
			if (row.cost != (row.accepted ? proposed : before))
				throw std::runtime_error("current cost disagrees with acceptance flag");
		}
		return true;
	}
};

std::uint64_t verify(const fs::path& csv, const fs::path& binary) {
	CsvReader source(csv);
	std::ifstream input(binary, std::ios::binary);
	h::Reader reader(input);
	if (reader.kind != source.kind)
		throw std::runtime_error("method mismatch");
	h::Record expected, actual;
	std::uint64_t count = 0;
	while (source.next(expected)) {
		if (!reader.next(actual) ||
		    std::tie(expected.step, expected.run, expected.component, expected.cost, expected.weight,
		             expected.elapsed, expected.best_step, expected.accepted, expected.best_cost,
		             expected.best_weight, expected.window, expected.trial, expected.other_cost) !=
		    std::tie(actual.step, actual.run, actual.component, actual.cost, actual.weight,
		             actual.elapsed, actual.best_step, actual.accepted, actual.best_cost,
		             actual.best_weight, actual.window, actual.trial, actual.other_cost))
			throw std::runtime_error("verification mismatch at row " + std::to_string(count));
		++count;
	}
	if (!count || reader.next(actual))
		throw std::runtime_error("record count mismatch");
	return count;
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

void convert(const fs::path& csv, const fs::path& binary, bool remove, bool verify_only,
             std::uint32_t trials) {
	if (csv == binary || fs::is_symlink(csv) || fs::is_symlink(binary))
		throw std::runtime_error("source and destination must be distinct regular files");
	const auto original_size = fs::file_size(csv);
	const auto modified = fs::last_write_time(csv);
	const auto parent = binary.has_parent_path() ? binary.parent_path() : fs::path(".");
	const fs::path temporary = binary.string() + ".partial." + std::to_string(::getpid());
	std::uint64_t rows = 0;
	bool own_temporary = false;
	try {
		if (!verify_only) {
			if (fs::exists(binary))
				throw std::runtime_error("destination already exists; use verify to validate it");
			const int fd = ::open(temporary.c_str(), O_CREAT | O_EXCL | O_WRONLY, 0644);
			if (fd < 0)
				throw std::system_error(errno, std::generic_category(), "create temporary binary");
			::close(fd);
			own_temporary = true;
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
			rows = verify(csv, temporary);
		} else {
			rows = verify(csv, binary);
			sync_path(binary);
		}
		if (fs::file_size(csv) != original_size || fs::last_write_time(csv) != modified)
			throw std::runtime_error("CSV changed during conversion; original retained");
		if (!verify_only) {
			// link publishes without replacing an existing destination.
			if (::link(temporary.c_str(), binary.c_str()) != 0)
				throw std::system_error(errno, std::generic_category(), "publish binary");
			fs::remove(temporary);
			own_temporary = false;
		}
		sync_path(parent);
		if (remove) {
			fs::remove(csv);
			sync_path(csv.has_parent_path() ? csv.parent_path() : fs::path("."));
		}
		std::cout << rows << '\t' << original_size << '\t' << fs::file_size(binary) << '\n';
	} catch (...) {
		if (own_temporary) {
			std::error_code ignored;
			fs::remove(temporary, ignored);
		}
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
	output << "step,cost_log10,weight_log10,run,component,elapsed_s,best_cost_log10,best_weight_log10,best_step,accepted";
	if (reader.kind == h::Kind::nlo)
		output << ",window,trial,before_cost_log10,proposed_cost_log10,other_cost_log10";
	output << '\n';
	h::Record row;
	while (reader.next(row)) {
		output << row.step << ',' << row.cost << ',' << row.weight << ',' << row.run << ',' << row.component
		       << ',' << row.elapsed << ',' << row.best_cost << ',' << row.best_weight << ',' << row.best_step
		       << ',' << row.accepted;
		if (reader.kind == h::Kind::nlo)
			output << ',' << row.window << ',' << row.trial << ',' << (row.accepted ? row.other_cost : row.cost)
			       << ',' << (row.accepted ? row.cost : row.other_cost) << ',' << row.other_cost;
		output << '\n';
	}
	output.close();
}

int main(int argc, char** argv) {
	try {
		if (argc < 4)
			throw std::invalid_argument("usage: search_history.out convert|verify CSV BIN [--delete-source] [--trials N]; dump BIN CSV");
		const std::string mode = argv[1];
		bool remove = false;
		std::uint32_t trials = 0;
		for (int i = 4; i < argc; ++i) {
			const std::string flag = argv[i];
			if (flag == "--delete-source")
				remove = true;
			else if (flag == "--trials" && i + 1 < argc)
				trials = number<std::uint32_t>(argv[++i]);
			else
				throw std::invalid_argument("unknown option: " + flag);
		}
		if (mode == "dump" && argc == 4)
			dump(argv[2], argv[3]);
		else if (mode == "convert" || mode == "verify")
			convert(argv[2], argv[3], remove, mode == "verify", trials);
		else
			throw std::invalid_argument("unknown action");
	} catch (const std::exception& error) {
		std::cerr << "search_history: " << error.what() << '\n';
		return 1;
	}
}
