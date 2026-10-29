#include <timer/periodic_timer.hpp>

#include <chrono>
#include <iostream>
#include <limits>
#include <stdexcept>

namespace {

void require(bool condition, const char* message) {
	if (!condition)
		throw std::runtime_error(message);
}

void check_periods() {
	using namespace std::chrono_literals;
	using Timer = TIMER::PeriodicTimer;
	const Timer::TimePoint start{};
	Timer timer(0.1);
	require(!timer.check(start + 1s), "timer must be inactive before start");
	timer.start(start);
	require(!timer.check(start), "start must not trigger an immediate event");
	require(!timer.check(start + 99ms), "timer fired before its first period");
	require(timer.check(start + 100ms), "timer missed its first period");
	require(!timer.check(start + 100ms), "timer fired twice in the same period");
	require(!timer.check(start + 199ms), "timer fired before its second period");
	require(timer.check(start + 200ms), "timer missed its second period");
	require(timer.check(start + 950ms), "timer must fire after skipped periods");
	require(!timer.check(start + 950ms), "missed periods must not be replayed");
	require(!timer.check(start + 999ms), "timer fired twice in a late period");
	require(timer.check(start + 1s), "late checks must not shift the period boundaries");
	timer.start(start + 2s);
	require(!timer.check(start + 2099ms), "restart must reset the period boundary");
	require(timer.check(start + 2100ms), "restarted timer missed its first period");

	Timer fractional(0.125);
	fractional.start(start);
	require(!fractional.check(start + 124ms), "fractional period fired early");
	require(fractional.check(start + 125ms), "fractional seconds were truncated");

	Timer tiny(1e-12);
	tiny.start(start);
	require(!tiny.check(start), "sub-tick interval must still require time to pass");
	require(tiny.check(start + Timer::Clock::duration{1}), "sub-tick periods must advance at the next observable tick");

	const double tick_seconds = std::chrono::duration<double>(Timer::Clock::duration{1}).count();
	Timer fractional_ticks(1.4 * tick_seconds);
	fractional_ticks.start(start);
	require(!fractional_ticks.check(start + Timer::Clock::duration{1}),
	        "fractional-tick interval fired before one complete period");
	require(fractional_ticks.check(start + Timer::Clock::duration{2}),
	        "fractional-tick interval missed its first observable period");
	require(fractional_ticks.check(start + Timer::Clock::duration{3}),
	        "period indexing must not accumulate an upward-rounded interval");

	Timer real_clock(3600.);
	real_clock.start();
	require(!real_clock.check(), "default arguments must use the same steady clock");
}

void check_invalid_intervals() {
	auto require_rejected = [](double interval) {
		bool rejected = false;
		try {
			TIMER::PeriodicTimer timer(interval);
		} catch (const std::invalid_argument&) {
			rejected = true;
		}
		require(rejected, "invalid periodic interval must be rejected");
	};
	for (double interval : {0., -0.1, std::numeric_limits<double>::max()})
		require_rejected(interval);
#if !defined(__FINITE_MATH_ONLY__) || __FINITE_MATH_ONLY__ == 0
	for (double interval : {std::numeric_limits<double>::infinity(),
	                        std::numeric_limits<double>::quiet_NaN()}) {
		require_rejected(interval);
	}
#endif
}

} // namespace

int main() {
	try {
		check_periods();
		check_invalid_intervals();
		std::cout << "periodic timer tests passed\n";
	} catch (const std::exception& error) {
		std::cerr << error.what() << '\n';
		return 1;
	}
}
