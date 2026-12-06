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

enum class Kind : std::uint32_t { lo = 1, nlo = 2, sa = 3 };
enum class SaPhase : std::uint8_t { none, warm, cool, hold };
enum class SaEvent : std::uint8_t { start, update, exact, best, terminal };
inline constexpr std::array<std::string_view, 4> sa_phases{"none", "warm", "cool", "hold"};
inline constexpr std::array<std::string_view, 5> sa_events{"start", "update", "exact", "best", "terminal"};
inline constexpr std::size_t record_size(Kind kind, bool wide = false) {
	return kind == Kind::lo ? 17 : kind == Kind::nlo ? 25 : wide ? 28 : 24;
}
inline constexpr std::array<char, 8> magic{'N', 'S', 'T', 'L', 'O', 'G', '2', '\0'};
inline constexpr std::array<char, 8> sa_magic{'N', 'S', 'T', 'L', 'O', 'G', '3', '\0'};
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

inline void put64(std::vector<char>& data, std::uint64_t value) {
	put(data, static_cast<std::uint32_t>(value));
	put(data, static_cast<std::uint32_t>(value >> 32));
}

inline std::uint64_t get64(const char* data) {
	return get(data) | (std::uint64_t(get(data + 4)) << 32);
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
	std::uint64_t attempt = 0;
	std::uint32_t run = 0, component = 0, window = 0;
	float cost = 0, weight = 0, elapsed = 0, other_cost = 0;
	bool accepted = false;
	float temperature = 0;
	bool proposed = false;
	SaPhase phase = SaPhase::none;
	SaEvent event = SaEvent::start;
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
	std::uint32_t run_ = 0, component_ = 0, count_ = 0;
	std::uint64_t first_ = 0;
	std::uint64_t minimum_ = 0;
	bool started_ = false;

	void write_block() {
		if (!count_)
			return;
		std::vector<char> header;
		put(header, run_);
		put(header, component_);
		if (kind_ == Kind::sa) put64(header, first_);
		else put(header, u32(first_));
		put(header, count_);
		out_.write(header.data(), header.size());
		out_.write(records_.data(), records_.size());
		if (!out_)
			throw std::runtime_error("search history: write failed");
		records_.clear();
		count_ = 0;
	}

  public:
	Writer(std::ostream& out, Kind kind, std::uint32_t trial_limit = 0) : out_(out), kind_(kind) {
		const bool wide = kind_ == Kind::sa;
		const auto& signature = wide ? sa_magic : magic;
		out_.write(signature.data(), signature.size());
		std::vector<char> header;
		for (auto value : {wide ? 3U : 2U, static_cast<std::uint32_t>(kind), trial_limit, 0U})
			put(header, value);
		out_.write(header.data(), header.size());
		records_.reserve(block_capacity * record_size(kind, wide));
	}

	void append(const Record& row) {
		const bool new_scope = !started_ || row.run != run_ || row.component != component_;
		if (new_scope) {
			write_block();
			run_ = row.run;
			component_ = row.component;
			minimum_ = 0;
			started_ = true;
		}
		if (row.attempt < minimum_ || (new_scope && row.attempt != 0))
			throw std::runtime_error("search history: attempts must start at zero and increase");
		if (!count_)
			first_ = row.attempt;
		if (kind_ == Kind::sa) put64(records_, row.attempt);
		else put(records_, u32(row.attempt));
		put(records_, std::bit_cast<std::uint32_t>(row.cost));
		put(records_, std::bit_cast<std::uint32_t>(row.weight));
		put(records_, std::bit_cast<std::uint32_t>(row.elapsed));
		records_.push_back(row.accepted ? 1 : 0);
		if (kind_ == Kind::nlo) {
			put(records_, row.window);
			put(records_, std::bit_cast<std::uint32_t>(row.other_cost));
		}
		if (kind_ == Kind::sa) {
			put(records_, std::bit_cast<std::uint32_t>(row.temperature));
			records_.push_back(row.proposed ? 1 : 0);
			records_.push_back(static_cast<char>(row.phase));
			records_.push_back(static_cast<char>(row.event));
		}
		minimum_ = std::uint64_t(row.attempt) + (kind_ == Kind::sa ? 0 : 1);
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
	std::uint32_t run_ = 0, component_ = 0, count_ = 0, position_ = 0;
	std::uint64_t first_ = 0;
	std::uint64_t minimum_ = 0;
	bool wide_ = false;
	bool started_ = false;
	bool first_record_ = true;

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
		wide_ = !std::memcmp(header.data(), sa_magic.data(), sa_magic.size()) && get(header.data() + 8) == 3;
		const bool legacy = !std::memcmp(header.data(), magic.data(), magic.size()) && get(header.data() + 8) == 2;
		if ((!wide_ && !legacy) || get(header.data() + 20) != 0)
			throw std::runtime_error("search history: invalid file header");
		kind = static_cast<Kind>(get(header.data() + 12));
		if (kind != Kind::lo && kind != Kind::nlo && kind != Kind::sa)
			throw std::runtime_error("search history: unknown method");
		if (wide_ && kind != Kind::sa)
			throw std::runtime_error("search history: version 3 requires SA");
		trial_limit = get(header.data() + 16);
	}

	bool next(Record& row) {
		const std::size_t stride = record_size(kind, wide_);
		if (position_ == count_) {
			std::array<char, 20> header;
			const std::size_t size = wide_ ? 20 : 16;
			in_.read(header.data(), size);
			if (in_.gcount() == 0 && in_.eof())
				return false;
			if (in_.gcount() != size)
				throw std::runtime_error("search history: truncated block header");
			const auto run = get(header.data()), component = get(header.data() + 4);
			if (!started_ || run != run_ || component != component_) {
				minimum_ = 0;
				first_record_ = true;
				started_ = true;
			}
			run_ = run;
			component_ = component;
			first_ = wide_ ? get64(header.data() + 8) : get(header.data() + 8);
			count_ = get(header.data() + (wide_ ? 16 : 12));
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
		row.attempt = wide_ ? get64(data) : get(data);
		if (wide_) data += 4;
		row.cost = std::bit_cast<float>(get(data + 4));
		row.weight = std::bit_cast<float>(get(data + 8));
		row.elapsed = std::bit_cast<float>(get(data + 12));
		if (static_cast<unsigned char>(data[16]) > 1 || row.attempt < minimum_ ||
		    (first_record_ && row.attempt != 0) || (position_ == 0 && row.attempt != first_))
			throw std::runtime_error("search history: invalid record");
		minimum_ = std::uint64_t(row.attempt) + (kind == Kind::sa ? 0 : 1);
		first_record_ = false;
		++position_;
		row.accepted = data[16] != 0;
		if (kind == Kind::nlo) {
			row.window = get(data + 17);
			row.other_cost = std::bit_cast<float>(get(data + 21));
		}
		if (kind == Kind::sa) {
			row.temperature = std::bit_cast<float>(get(data + 17));
			const auto proposed = static_cast<unsigned char>(data[21]);
			const auto phase = static_cast<unsigned char>(data[22]);
			const auto event = static_cast<unsigned char>(data[23]);
			if (proposed > 1 || phase >= sa_phases.size() || event >= sa_events.size())
				throw std::runtime_error("search history: invalid SA flags");
			row.proposed = proposed != 0;
			row.phase = static_cast<SaPhase>(phase);
			row.event = static_cast<SaEvent>(event);
		}
		return true;
	}
};

} // namespace example::history

#endif
