#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <string>

#include "nestopt/numeric/logsum.hpp"

namespace {

double require_close(const std::string& name, double got, double expected, double tolerance) {
	const double error = std::abs(got - expected);
	if (!(error <= tolerance)) {
		std::cerr << name << " failed: got " << got << ", expected " << expected << ", error "
		          << error << ", tolerance " << tolerance << "\n";
		std::exit(1);
	}
	return error;
}

} // namespace

int main() {
	constexpr double tol_contract_two = 2e-7;
	constexpr double tol_contract_three = 2e-7;
	double max_contract_two = 0.;
	double max_contract_three_dense = 0.;
	double max_contract_three_coarse = 0.;
	double max_contract_two_strict = 0.;
	double max_contract_three_strict = 0.;

	const std::array<std::pair<double, double>, 12> two_cases{{
	    {0., 0.},
	    {1., 0.},
	    {0., 1.},
	    {10., 9.999},
	    {10., 1.},
	    {10., -5.},
	    {-3., -3.1},
	    {-20., -20.},
	    {40., 39.5},
	    {100., 99.999},
	    {100., 70.},
	    {-100., -130.},
	}};

	for (const auto& [a, b] : two_cases) {
		const double expected = nestopt::strict_exp_sum_log(a, b);
		max_contract_two =
		    std::max(max_contract_two, require_close("exp_sum_log", nestopt::exp_sum_log(a, b),
		                                             expected, tol_contract_two));
		max_contract_two = std::max(max_contract_two,
		                            require_close("exp_sum_log symmetric", nestopt::exp_sum_log(b, a),
		                                          expected, tol_contract_two));
	}

	const std::array<std::array<double, 3>, 12> three_cases{{
	    {0., 0., 0.},
	    {1., 0., -1.},
	    {0., 1., -1.},
	    {-1., 0., 1.},
	    {10., 9.999, 9.5},
	    {10., 1., -5.},
	    {-3., -3.1, -3.2},
	    {-20., -20., -25.},
	    {40., 39.5, 38.},
	    {100., 99.999, 99.5},
	    {100., 70., 50.},
	    {-100., -130., -140.},
	}};

	for (const auto& v : three_cases) {
		const double a = v[0];
		const double b = v[1];
		const double c = v[2];
		const double expected = nestopt::strict_exp_sum_log3(a, b, c);
		max_contract_three_dense = std::max(
		    max_contract_three_dense, require_close("exp_sum_log3", nestopt::exp_sum_log3(a, b, c),
		                                            expected, tol_contract_three));
		max_contract_three_dense =
		    std::max(max_contract_three_dense,
		             require_close("exp_sum_log3 permutation", nestopt::exp_sum_log3(c, a, b), expected,
		                           tol_contract_three));
	}

	for (int i = 0; i <= 30000; ++i) {
		const double d = 30. * i / 30000.;
		max_contract_two = std::max(
		    max_contract_two, require_close("exp_sum_log sweep", nestopt::exp_sum_log(0., -d),
		                                    nestopt::strict_exp_sum_log(0., -d), tol_contract_two));
	}

	for (int i = 0; i <= 300000; ++i) {
		const double d = 30. * i / 300000.;
		max_contract_two_strict =
		    std::max(max_contract_two_strict,
		             require_close("exp_sum_log strict sweep", nestopt::exp_sum_log(0., -d),
		                           nestopt::strict_exp_sum_log(0., -d), tol_contract_two));
	}

	for (int i = 0; i <= 600; ++i) {
		const double d1 = 3. * i / 600.;
		for (int j = 0; j <= 600; ++j) {
			const double d2 = 3. * j / 600.;
			max_contract_three_dense =
			    std::max(max_contract_three_dense,
			             require_close("exp_sum_log3 dense sweep", nestopt::exp_sum_log3(0., -d1, -d2),
			                           nestopt::strict_exp_sum_log3(0., -d1, -d2), tol_contract_three));
		}
	}

	for (int i = 0; i <= 600; ++i) {
		const double d1 = 30. * i / 600.;
		for (int j = 0; j <= 600; ++j) {
			const double d2 = 30. * j / 600.;
			max_contract_three_coarse =
			    std::max(max_contract_three_coarse,
			             require_close("exp_sum_log3 coarse sweep", nestopt::exp_sum_log3(0., -d1, -d2),
			                           nestopt::strict_exp_sum_log3(0., -d1, -d2), tol_contract_three));
		}
	}

	for (int i = 0; i <= 3000; ++i) {
		const double d1 = 30. * i / 3000.;
		for (int j = 0; j <= 3000; ++j) {
			const double d2 = 30. * j / 3000.;
			max_contract_three_strict =
			    std::max(max_contract_three_strict,
			             require_close("exp_sum_log3 strict sweep", nestopt::exp_sum_log3(0., -d1, -d2),
			                           nestopt::strict_exp_sum_log3(0., -d1, -d2), tol_contract_three));
		}
	}

	std::cout << "max_error exp_sum_log " << max_contract_two << "\n";
	std::cout << "max_error exp_sum_log strict " << max_contract_two_strict << "\n";
	std::cout << "max_error exp_sum_log3 dense " << max_contract_three_dense << "\n";
	std::cout << "max_error exp_sum_log3 coarse " << max_contract_three_coarse << "\n";
	std::cout << "max_error exp_sum_log3 strict " << max_contract_three_strict << "\n";
	std::cout << "logsum unit tests passed\n";
	return 0;
}
