#include <timer/budget_timer.hpp>

#include <cmath>
#include <iostream>

namespace {
void require(bool value, const char* message) {
	if (!value)
		throw std::runtime_error(message);
}
void near(double value, double expected) {
	require(std::abs(value - expected) < 1e-10, "incorrect time allocation");
}
}

int main() {
	try {
		using Timer = TIMER::BudgetTimer;
		using namespace std::chrono_literals;
		const Timer::TimePoint origin{};
		Timer total(100.);
		auto timers = total.split({0., 1., 9.}, 0.2, origin);
		near(*timers[0].budget(), 0.);
		near(*timers[1].budget(), 18.);
		near(*timers[2].budget(), 82.);
		require(timers[0].expired(origin), "zero allocation must be expired");
		timers[1].start(origin);
		timers[2].start(origin + 20s);
		require(!timers[1].expired(origin + 17s) && timers[1].expired(origin + 18s), "budget boundary failed");
		near(timers[2].elapsed(origin + 25s), 5.);
		require(!timers[2].expired(origin + 25s), "child timer started with the previous component");
		total.start(origin);
		auto remaining = total.split({1., 9.}, 0.2, origin + 25s);
		near(*remaining[0].budget(), 13.5);
		near(*remaining[1].budget(), 61.5);
		auto exhausted = total.split({1., 9.}, 0.2, origin + 101s);
		require(exhausted[0].expired(origin) && exhausted[1].expired(origin), "expired parent created more time");
		auto unlimited = Timer{}.split({0., 9., 36.}, 0.1);
		require(unlimited[0].expired() && !unlimited[1].budget() && !unlimited[2].budget(), "unlimited split failed");
		auto equal = Timer(12.).split({1e300, 1e300}, 0.1);
		near(*equal[0].budget(), 6.);
		near(*equal[1].budget(), 6.);
		require(Timer(10.).split({0., 0.})[1].expired(), "empty allocation failed");
		bool rejected = false;
		try { total.split({1.}, 1.1); } catch (const std::invalid_argument&) { rejected = true; }
		require(rejected, "invalid floor fraction was accepted");
		std::cout << "Budget timer tests passed.\n";
	} catch (const std::exception& error) {
		std::cerr << error.what() << '\n';
		return 1;
	}
}
