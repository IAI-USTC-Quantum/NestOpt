#ifndef UTIL_BUDGET_TIMER_HPP
#define UTIL_BUDGET_TIMER_HPP

#include <algorithm>
#include <chrono>
#include <cmath>
#include <optional>
#include <stdexcept>
#include <vector>

namespace TIMER {

class BudgetTimer {
public:
	using Clock = std::chrono::steady_clock;
	using TimePoint = Clock::time_point;

	BudgetTimer() = default;
	explicit BudgetTimer(double seconds) : budget_(seconds) {
		if (!(seconds >= 0.) || seconds >= std::chrono::duration<double>(Clock::duration::max()).count())
			throw std::invalid_argument("timer budget must be finite, nonnegative and fit the clock duration");
	}

	void start(TimePoint now = Clock::now()) { start_ = now; }
	std::optional<double> budget() const noexcept { return budget_; }
	double elapsed(TimePoint now = Clock::now()) const {
		return start_ ? std::chrono::duration<double>(now - *start_).count() : 0.;
	}
	bool expired(TimePoint now = Clock::now()) const {
		return budget_ && elapsed(now) >= *budget_;
	}

	// Split remaining time. Children start independently; zero weights get no time.
	std::vector<BudgetTimer> split(const std::vector<double>& weights, double floor_fraction = 0.,
	                              TimePoint now = Clock::now()) const {
		if (!(floor_fraction >= 0. && floor_fraction <= 1.))
			throw std::invalid_argument("timer floor fraction must be between zero and one");
		std::vector<BudgetTimer> timers(weights.size(), BudgetTimer(0.));
		double largest = 0.;
		std::size_t active = 0;
		for (double weight : weights) {
			if (!std::isfinite(weight) || weight < 0.)
				throw std::invalid_argument("timer weights must be finite and nonnegative");
			largest = std::max(largest, weight);
			active += weight > 0.;
		}
		if (!active)
			return timers;
		double sum = 0.;
		for (double weight : weights)
			sum += weight / largest;
		const double remaining = budget_ ? std::max(0., *budget_ - elapsed(now)) : 0.;
		for (std::size_t i = 0; i < weights.size(); ++i)
			if (weights[i] > 0.)
				timers[i] = budget_ ? BudgetTimer(remaining *
				    (floor_fraction / active + (1. - floor_fraction) * (weights[i] / largest) / sum)) : BudgetTimer();
		return timers;
	}

private:
	std::optional<double> budget_;
	std::optional<TimePoint> start_;
};

} // namespace TIMER

#endif
