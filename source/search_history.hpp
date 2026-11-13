#ifndef NESTOPT_EXAMPLE_SEARCH_HISTORY_HPP
#define NESTOPT_EXAMPLE_SEARCH_HISTORY_HPP

#include <array>
#include <bit>
#include <charconv>
#include <cstdint>
#include <cstring>
#include <iomanip>
#include <istream>
#include <limits>
#include <ostream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace example::history {

enum class Kind : std::uint32_t { lo = 1, nlo = 2 };
inline constexpr std::array<char, 8> magic{'N', 'S', 'T', 'L', 'O', 'G', '2', '\0'};
inline constexpr std::uint32_t block_capacity = 256;
static_assert(sizeof(float) == 4 && std::numeric_limits<float>::is_iec559);

inline std::uint32_t u32(std::uint64_t value) {
	if (value > std::numeric_limits<std::uint32_t>::max())
		throw std::overflow_error("search history: integer exceeds uint32");
	return static_cast<std::uint32_t>(value);
}

inline void put(std::vector<char>& data, std::uint32_t value) {
	for (unsigned shift = 0; shift < 32; shift += 8)
		data.push_back(static_cast<char>((value >> shift) & 255));
}

inline std::uint32_t get(const char* data) {
	std::uint32_t value = 0;
	for (unsigned i = 0; i < 4; ++i)
		value |= std::uint32_t(static_cast<unsigned char>(data[i])) << (8 * i);
	return value;
}

inline float single(double value) {
	const float result = static_cast<float>(value);
	const auto exponent = std::bit_cast<std::uint64_t>(value) & 0x7ff0000000000000ULL;
	if (exponent != 0x7ff0000000000000ULL &&
	    (std::bit_cast<std::uint32_t>(result) & 0x7f800000U) == 0x7f800000U)
		throw std::overflow_error("search history: float32 overflow");
	return result;
}

struct Record {
	std::uint32_t attempt = 0, run = 0, component = 0, window = 0;
	float cost = 0, weight = 0, elapsed = 0, other_cost = 0;
	bool accepted = false;
};

struct BestRecord {
	std::uint32_t run = 0, component = 0, attempt = 0;
	double cost = 0., weight = 0., elapsed = 0.;
	bool operator==(const BestRecord&) const = default;
};

inline constexpr std::string_view best_header =
    "run\tcomponent\tbest_attempt\tbest_cost_log10\tbest_weight_log10\tbest_elapsed_s";

inline void write_best(std::ostream& out, const BestRecord& best) {
	out << best_header << '\n' << std::setprecision(17)
	    << best.run << '\t' << best.component << '\t' << best.attempt << '\t'
	    << best.cost << '\t' << best.weight << '\t' << best.elapsed << '\n';
}

inline BestRecord read_best(std::istream& in) {
	std::string line;
	if (!std::getline(in, line) || line != best_header)
		throw std::runtime_error("search history: invalid best summary header");
	BestRecord best;
	const auto field = [&](auto& value, char separator) {
		if (!std::getline(in, line, separator))
			throw std::runtime_error("search history: truncated best summary");
		const auto [end, error] = std::from_chars(line.data(), line.data() + line.size(), value);
		if (error != std::errc{} || end != line.data() + line.size())
			throw std::runtime_error("search history: invalid best summary value");
	};
	field(best.run, '\t'); field(best.component, '\t'); field(best.attempt, '\t');
	field(best.cost, '\t'); field(best.weight, '\t'); field(best.elapsed, '\n');
	if (in.peek() != std::char_traits<char>::eof())
		throw std::runtime_error("search history: unexpected best summary rows");
	return best;
}

// Attempts are explicit, so recording can skip updates without renumbering them.
class Writer {
	std::ostream& out_;
	Kind kind_;
	std::vector<char> records_;
	std::uint32_t run_ = 0, component_ = 0, first_ = 0, count_ = 0;
	std::uint64_t minimum_ = 0;
	bool started_ = false;

	void write_block() {
		if (!count_)
			return;
		std::vector<char> header;
		for (auto value : {run_, component_, first_, count_})
			put(header, value);
		out_.write(header.data(), header.size());
		out_.write(records_.data(), records_.size());
		if (!out_)
			throw std::runtime_error("search history: write failed");
		records_.clear();
		count_ = 0;
	}

  public:
	Writer(std::ostream& out, Kind kind, std::uint32_t trial_limit = 0) : out_(out), kind_(kind) {
		out_.write(magic.data(), magic.size());
		std::vector<char> header;
		for (auto value : {2U, static_cast<std::uint32_t>(kind), trial_limit, 0U})
			put(header, value);
		out_.write(header.data(), header.size());
		records_.reserve(block_capacity * (kind == Kind::lo ? 17 : 25));
	}

	void append(const Record& row) {
		if (!started_ || row.run != run_ || row.component != component_) {
			write_block();
			run_ = row.run;
			component_ = row.component;
			minimum_ = 0;
			started_ = true;
		}
		if (row.attempt < minimum_ || (minimum_ == 0 && row.attempt != 0))
			throw std::runtime_error("search history: attempts must start at zero and increase");
		if (!count_)
			first_ = row.attempt;
		put(records_, row.attempt);
		put(records_, std::bit_cast<std::uint32_t>(row.cost));
		put(records_, std::bit_cast<std::uint32_t>(row.weight));
		put(records_, std::bit_cast<std::uint32_t>(row.elapsed));
		records_.push_back(row.accepted ? 1 : 0);
		if (kind_ == Kind::nlo) {
			put(records_, row.window);
			put(records_, std::bit_cast<std::uint32_t>(row.other_cost));
		}
		minimum_ = std::uint64_t(row.attempt) + 1;
		if (++count_ == block_capacity)
			write_block();
	}

	void flush() {
		write_block();
		out_.flush();
		if (!out_)
			throw std::runtime_error("search history: flush failed");
	}
};

class Reader {
	std::istream& in_;
	std::vector<char> block_;
	std::uint32_t run_ = 0, component_ = 0, first_ = 0, count_ = 0, position_ = 0;
	std::uint64_t minimum_ = 0;
	bool started_ = false;

	void read(char* data, std::size_t size) {
		in_.read(data, size);
		if (std::size_t(in_.gcount()) != size)
			throw std::runtime_error("search history: truncated file");
	}

  public:
	Kind kind;
	std::uint32_t trial_limit;

	explicit Reader(std::istream& in) : in_(in) {
		std::array<char, 24> header;
		read(header.data(), header.size());
		if (std::memcmp(header.data(), magic.data(), magic.size()) || get(header.data() + 8) != 2 ||
		    get(header.data() + 20) != 0)
			throw std::runtime_error("search history: invalid file header");
		kind = static_cast<Kind>(get(header.data() + 12));
		if (kind != Kind::lo && kind != Kind::nlo)
			throw std::runtime_error("search history: unknown method");
		trial_limit = get(header.data() + 16);
	}

	bool next(Record& row) {
		const std::size_t stride = kind == Kind::lo ? 17 : 25;
		if (position_ == count_) {
			std::array<char, 16> header;
			in_.read(header.data(), header.size());
			if (in_.gcount() == 0 && in_.eof())
				return false;
			if (in_.gcount() != header.size())
				throw std::runtime_error("search history: truncated block header");
			const auto run = get(header.data()), component = get(header.data() + 4);
			if (!started_ || run != run_ || component != component_) {
				minimum_ = 0;
				started_ = true;
			}
			run_ = run;
			component_ = component;
			first_ = get(header.data() + 8);
			count_ = get(header.data() + 12);
			if (!count_ || count_ > block_capacity || first_ < minimum_)
				throw std::runtime_error("search history: invalid block sequence");
			block_.resize(count_ * stride);
			read(block_.data(), block_.size());
			position_ = 0;
		}
		const char* data = block_.data() + position_ * stride;
		row = {};
		row.run = run_;
		row.component = component_;
		row.attempt = get(data);
		row.cost = std::bit_cast<float>(get(data + 4));
		row.weight = std::bit_cast<float>(get(data + 8));
		row.elapsed = std::bit_cast<float>(get(data + 12));
		if (static_cast<unsigned char>(data[16]) > 1 || row.attempt < minimum_ ||
		    (minimum_ == 0 && row.attempt != 0) || (position_ == 0 && row.attempt != first_))
			throw std::runtime_error("search history: invalid record");
		minimum_ = std::uint64_t(row.attempt) + 1;
		++position_;
		row.accepted = data[16] != 0;
		if (kind == Kind::nlo) {
			row.window = get(data + 17);
			row.other_cost = std::bit_cast<float>(get(data + 21));
		}
		return true;
	}
};

} // namespace example::history

#endif
