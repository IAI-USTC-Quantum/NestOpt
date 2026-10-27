#ifndef NESTOPT_NUMERIC_LOGSUM_HPP
#define NESTOPT_NUMERIC_LOGSUM_HPP

#include <array>
#include <cmath>
#ifdef TN_LOGSUM_DUMP
#include <cstdint>
#include <cstdlib>
#include <fstream>
#endif

namespace nestopt {

#if defined(__GNUC__) || defined(__clang__)
#define NET_ALWAYS_INLINE [[gnu::always_inline]] inline
#else
#define NET_ALWAYS_INLINE inline
#endif

#ifdef TN_LOGSUM_DUMP

inline std::uint64_t logsum_dump_limit() {
	static const std::uint64_t value = [] {
		const char* env = std::getenv("TN_LOGSUM_DUMP_LIMIT");
		if (env == nullptr)
			return std::uint64_t{1000000};
		return static_cast<std::uint64_t>(std::strtoull(env, nullptr, 10));
	}();
	return value;
}

inline std::ofstream& logsum_dump_stream() {
	static std::ofstream out([] {
		const char* env = std::getenv("TN_LOGSUM_DUMP_FILE");
		return env == nullptr ? "logsum_data.txt" : env;
	}());
	static bool precision_set = false;
	if (!precision_set) {
		out.precision(17);
		precision_set = true;
	}
	return out;
}

inline std::uint64_t& logsum_dump_count() {
	static std::uint64_t value = 0;
	return value;
}

inline void logsum_dump_pair(const double a, const double b) {
	std::uint64_t& count = logsum_dump_count();
	if (count >= logsum_dump_limit())
		return;
	auto& out = logsum_dump_stream();
	if (out)
		out << "2 " << a << ' ' << b << '\n';
	++count;
}

inline void logsum_dump_triple(const double a, const double b, const double c) {
	std::uint64_t& count = logsum_dump_count();
	if (count >= logsum_dump_limit())
		return;
	auto& out = logsum_dump_stream();
	if (out)
		out << "3 " << a << ' ' << b << ' ' << c << '\n';
	++count;
}

#endif

inline double strict_exp_sum_log(const double a, const double b) {
	const double large = a > b ? a : b;
	return large + std::log10(std::pow(10., a - large) + std::pow(10., b - large));
}

inline double strict_exp_sum_log3(const double a, const double b, const double c) {
	double large = a > b ? a : b;
	if (c > large)
		large = c;
	return large + std::log10(std::pow(10., a - large) + std::pow(10., b - large) +
	                          std::pow(10., c - large));
}

struct exp_sum_log_delta_quad_table {
	std::array<double, 512> c0{};
	std::array<double, 512> c1{};
	std::array<double, 512> c2{};
};

inline constexpr std::array<double, 2> exp_sum_log_delta_bounds = {0., 8.};

inline constexpr int exp_sum_log_delta_segments = 512;
inline constexpr double exp_sum_log_delta_scale =
    exp_sum_log_delta_segments / exp_sum_log_delta_bounds[1];

inline exp_sum_log_delta_quad_table make_exp_sum_log_delta_quad_table() {
	exp_sum_log_delta_quad_table table;
	auto fill_segment = [&table](int i, double x0, double h) {
		const double x1 = x0 + h;
		const double xm = x0 + h * 0.5;
		const double r0 = std::pow(10., -x0);
		const double rm = std::pow(10., -xm);
		const double r1 = std::pow(10., -x1);
		const double f0 = std::log10(1. + r0);
		const double fm = std::log10(1. + rm);
		const double f1 = std::log10(1. + r1);
		table.c0[i] = f0;
		table.c2[i] = 2. * f1 - 4. * fm + 2. * f0;
		table.c1[i] = f1 - f0 - table.c2[i];
	};
	const double h0 = exp_sum_log_delta_bounds[1] / exp_sum_log_delta_segments;
	for (int j = 0; j < exp_sum_log_delta_segments; ++j)
		fill_segment(j, h0 * j, h0);
	return table;
}

inline const exp_sum_log_delta_quad_table& exp_sum_log_delta_quad() {
	static const auto table = make_exp_sum_log_delta_quad_table();
	return table;
}

NET_ALWAYS_INLINE double exp_sum_log_delta(const double diff) {
	if (diff >= exp_sum_log_delta_bounds[1])
		return 0.;
	const double x = diff * exp_sum_log_delta_scale;
	const int i = static_cast<int>(x);
	const double t = x - i;
	const auto& table = exp_sum_log_delta_quad();
	return (table.c2[i] * t + table.c1[i]) * t + table.c0[i];
}

// Return log_10(10^a + 10^b) using a direct quadratic approximation of
// log10(1 + 10^-diff).
NET_ALWAYS_INLINE double exp_sum_log(const double a, const double b) {
#ifdef TN_LOGSUM_DUMP
	logsum_dump_pair(a, b);
#endif
	double large;
	double diff;
	if (a > b) {
		large = a;
		diff = a - b;
	} else {
		large = b;
		diff = b - a;
	}
	return large + exp_sum_log_delta(diff);
}

NET_ALWAYS_INLINE double exp_sum_log3(const double a, const double b, const double c) {
#ifdef TN_LOGSUM_DUMP
	logsum_dump_triple(a, b, c);
#endif
	double large = a;
	double other1 = b;
	double other2 = c;
	if (other1 > large) {
		const double tmp = large;
		large = other1;
		other1 = tmp;
	}
	if (other2 > large) {
		const double tmp = large;
		large = other2;
		other2 = tmp;
	}
	const double first_sum = large + exp_sum_log_delta(large - other1);
	return first_sum + exp_sum_log_delta(first_sum - other2);
}

#undef NET_ALWAYS_INLINE

} // namespace nestopt

#endif
