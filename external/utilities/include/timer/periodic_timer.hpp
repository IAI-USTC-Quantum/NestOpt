#ifndef UTIL_PERIODIC_TIMER_HPP
#define UTIL_PERIODIC_TIMER_HPP

#include <bit>
#include <chrono>
#include <cstdint>
#include <stdexcept>

namespace TIMER {

class PeriodicTimer {
public:
	using Clock = std::chrono::steady_clock;
	using TimePoint = Clock::time_point;

	explicit PeriodicTimer(double interval_seconds) {
		const auto bits = std::bit_cast<std::uint64_t>(interval_seconds);
		if ((bits & 0x7ff0000000000000ULL) == 0x7ff0000000000000ULL || !(interval_seconds > 0.) ||
		    interval_seconds >= std::chrono::duration<double>(Clock::duration::max()).count())
			throw std::invalid_argument("periodic timer interval must be finite, positive and fit the clock duration");
		interval_ = std::chrono::ceil<Clock::duration>(std::chrono::duration<double>(interval_seconds));
	}

	void start(TimePoint now = Clock::now()) {
		last_boundary_ = now;
		started_ = true;
	}

	// Return true once per new period; missed periods are not replayed.
	bool check(TimePoint now = Clock::now()) {
		if (!started_)
			return false;
		const auto elapsed = now - last_boundary_;
		if (elapsed < interval_)
			return false;
		last_boundary_ += (elapsed / interval_) * interval_;
		return true;
	}

private:
	Clock::duration interval_;
	TimePoint last_boundary_{};
	bool started_ = false;
};

} // namespace TIMER

#endif
