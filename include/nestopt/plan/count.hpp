#ifndef NESTOPT_PLAN_COUNT_HPP
#define NESTOPT_PLAN_COUNT_HPP

#include <algorithm>
#include <charconv>
#include <compare>
#include <cstddef>
#include <cstdint>
#include <ostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace nestopt::planning {

// Exact nonnegative counts: even a single intermediate can exceed 2^64 elements.
class Count {
	using Word = std::uint32_t;
	static constexpr Word base = 1000000000;
	std::vector<Word> words_;
	void trim() { while (!words_.empty() && !words_.back()) words_.pop_back(); }
public:
	Count(std::uint64_t value = 0) {
		while (value) { words_.push_back(value % base); value /= base; }
	}
	static Count from_rounded_double(double value) {
		char digits[320];
		const auto [end, ec] = std::to_chars(digits, digits + sizeof digits, value, std::chars_format::fixed, 0);
		if (ec != std::errc{} || digits[0] < '0' || digits[0] > '9')
			throw std::invalid_argument("bond dimension is out of range");
		Count result;
		for (const char* pos = end; pos != digits;) {
			const char* begin = pos - std::min<std::ptrdiff_t>(9, pos - digits);
			Word word{};
			if (std::from_chars(begin, pos, word).ec != std::errc{})
				throw std::invalid_argument("invalid bond dimension");
			result.words_.push_back(word);
			pos = begin;
		}
		result.trim();
		return result;
	}
	friend bool operator==(const Count&, const Count&) = default;
	friend std::strong_ordering operator<=>(const Count& a, const Count& b) {
		if (auto c = a.words_.size() <=> b.words_.size(); c != 0) return c;
		return std::lexicographical_compare_three_way(a.words_.rbegin(), a.words_.rend(), b.words_.rbegin(), b.words_.rend());
	}
	Count& operator+=(const Count& b) {
		words_.resize(std::max(words_.size(), b.words_.size()));
		Word carry = 0;
		for (std::size_t i = 0; i < words_.size(); ++i) {
			Word x = words_[i] + carry + (i < b.words_.size() ? b.words_[i] : 0);
			words_[i] = x >= base ? x - base : x;
			carry = x >= base;
		}
		if (carry) words_.push_back(carry);
		return *this;
	}
	Count& operator-=(const Count& b) {
		if (*this < b) throw std::logic_error("negative element count");
		Word borrow = 0;
		for (std::size_t i = 0; i < words_.size(); ++i) {
			const Word sub = (i < b.words_.size() ? b.words_[i] : 0) + borrow;
			borrow = words_[i] < sub;
			words_[i] = (borrow ? base : 0) + words_[i] - sub;
		}
		trim();
		return *this;
	}
	friend Count operator+(Count a, const Count& b) { return a += b; }
	friend Count operator-(Count a, const Count& b) { return a -= b; }
	friend Count operator*(const Count& a, const Count& b) {
		Count out;
		out.words_.resize(a.words_.size() + b.words_.size());
		for (std::size_t i = 0; i < a.words_.size(); ++i) {
			std::uint64_t carry = 0;
			for (std::size_t j = 0; j < b.words_.size(); ++j) {
				auto t = std::uint64_t(a.words_[i]) * b.words_[j] + out.words_[i+j] + carry;
				out.words_[i+j] = t % base;
				carry = t / base;
			}
			out.words_[i + b.words_.size()] = carry;
		}
		out.trim();
		return out;
	}
	friend std::ostream& operator<<(std::ostream& s, const Count& n) {
		if (n.words_.empty()) return s << '0';
		auto it = n.words_.rbegin();
		s << std::to_string(*it++);
		for (; it != n.words_.rend(); ++it) {
			auto digits = std::to_string(*it);
			s << std::string(9 - digits.size(), '0') << digits;
		}
		return s;
	}
};
} // namespace nestopt::planning
#endif
