#include <option/option.hpp>

#include <complex>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

void require(bool condition, const char* message) {
	if (!condition)
		throw std::runtime_error(message);
}

template <typename T> void check_item(const std::string& text, const T& expected) {
	std::istringstream input(text);
	OPTION::OptionItem item;
	OPTION::option_item_read(input, item);
	require(std::holds_alternative<T>(item) && std::get<T>(item) == expected,
	        "valid option item was not read correctly");
	require(!input.fail(), "valid scalar at EOF must not set failbit");
}

void check_invalid_item(const std::string& text) {
	std::istringstream input(text);
	OPTION::OptionItem item = 99;
	bool rejected = false;
	try {
		OPTION::option_item_read(input, item);
	} catch (const std::runtime_error&) {
		rejected = true;
	}
	require(rejected && item == OPTION::OptionItem(99),
	        "invalid input must fail before replacing the option item");
}

void check_options() {
	std::istringstream input(
	    "#comment\n  # spaced comment\n\n"
	    "flag l 1 # comment\ncount i 4\ncount i 8\nratio d 0.25\n"
	    "phase z (1, -2)\nname a sample\nlarge q 14720000000\n"
	    "flags lv 0,1\ncounts iv 1,2,3\nratios dv 0.25,0.5\n"
	    "phases zv (1, 2), (3, -4)\nnames av first,second\nempty iv # empty\n");
	OPTION::Option options;
	options.set_default("count", 99);
	input >> options;
	require(options.get<int>("count") == 8 && !options.is_default("count"),
	        "explicit values must replace defaults");
	require(options.size() == 12 && options.order.size() == options.size(),
	        "comments and repeated keys must not create extra entries");
	require(options.get<std::vector<int>>("empty").empty(), "empty vector must remain valid");
	std::stringstream encoded;
	encoded << options;
	OPTION::Option restored;
	encoded >> restored;
	require(restored.order == options.order && restored.size() == options.size(),
	        "option roundtrip must preserve order and size");
	for (const auto& [key, value] : options)
		require(restored.at(key) == value, "option roundtrip changed a value");

	for (const auto* bad : {"count", "count unknown 3", "count i nope", "count i 4oops", "count i 4 5"}) {
		std::istringstream broken(bad);
		bool rejected = false;
		try { broken >> options; } catch (const std::runtime_error&) { rejected = true; }
		require(rejected && options.get<int>("count") == 8 && options.order == restored.order,
		        "invalid row must preserve its existing value and order");
	}
}

} // namespace

int main() {
	try {
		check_item("l 1", true);
		check_item("i -7", -7);
		check_item("q 14720000000", 14720000000LL);
		check_item("i 4 \t# comment", 4);
		check_item("d 1.25e-2", 0.0125);
		check_item("a sample", std::string("sample"));
		check_item("z (1, -2)", std::complex<double>(1., -2.));
		check_item("lv 0,1", std::vector<bool>{false, true});
		check_item("iv 1, 2, -3 # comment", std::vector<int>{1, 2, -3});
		check_item("dv 0.25,0.5", std::vector<double>{0.25, 0.5});
		check_item("zv (1, 2), (3, -4)", std::vector<std::complex<double>>{{1., 2.}, {3., -4.}});
		check_item("av first,second # comment", std::vector<std::string>{"first", "second"});
		for (const auto* bad : {"", "u 1", "q 999999999999999999999999", "q 4oops", "i", "i nope", "i 4oops", "i 4 5",
		                        "i 999999999999999999999999", "l 2", "d", "d 0.1oops",
		                        "a", "a first second", "z (1,)", "z (1,2)junk",
		                        "iv 1 nope", "lv 0 2", "dv 1.2x", "zv (1,2)junk"})
			check_invalid_item(bad);
		check_options();
		std::cout << "option parsing tests passed\n";
	} catch (const std::exception& error) {
		std::cerr << error.what() << '\n';
		return 1;
	}
}
