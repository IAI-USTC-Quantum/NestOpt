#ifndef UTIL_PERIODIC_TIMER_HPP
#define UTIL_PERIODIC_TIMER_HPP

#include <chrono>
#include <cmath>
#include <stdexcept>

namespace TIMER {

class PeriodicTimer {
public:
	using Clock = std::chrono::steady_clock;
	using TimePoint = Clock::time_point;

	explicit PeriodicTimer(double interval_seconds) {
		if (!(interval_seconds > 0.) ||
		    interval_seconds >= std::chrono::duration<double>(Clock::duration::max()).count())
			throw std::invalid_argument("periodic timer interval must be finite, positive and fit the clock duration");
		interval_ = std::chrono::duration<double>(interval_seconds);
	}

	void start(TimePoint now = Clock::now()) {
		start_ = now;
		last_period_index_ = 0.;
		started_ = true;
	}

	// Return true once per new period; missed periods are not replayed.
	bool check(TimePoint now = Clock::now()) {
		if (!started_)
			return false;
		const double period_index = std::floor((now - start_) / interval_);
		if (period_index <= last_period_index_)
			return false;
		last_period_index_ = period_index;
		return true;
	}

private:
	std::chrono::duration<double> interval_;
	TimePoint start_{};
	double last_period_index_ = 0.;
	bool started_ = false;
};

} // namespace TIMER

#endif
