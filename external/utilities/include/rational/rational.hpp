/**
 * \file rational.hpp
 * 
 * \brief This libirary is for the purpose to manipulate rational numbers
 * at run-time.
 *
 * Copyright (C) 2023 Wang Chao<1023649157@qq.com>
 *
 * This program is free software: you can redistribute it and/or modify
 * it under the terms of the GNU General Public License as published by
 * the Free Software Foundation, either version 3 of the License, or
 * any later version.
 *
 * This program is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
 * GNU General Public License for more details.
 *
 * You should have received a copy of the GNU General Public License
 * along with this program.  If not, see <https://www.gnu.org/licenses/>.
 */

#ifndef UTIL_RATIONAL_HPP
#define UTIL_RATIONAL_HPP
#include <numeric>
#include <ostream>


namespace rational {

	struct rational {
		// a rational number = numerator / denominator
		int numerator = 0;
		int denominator = 1;

		rational() = default;
		rational(const int & num){
			numerator = num;
			denominator = 1;
		}
		rational(const int & num, const int & denom){
			int gcd_val;
			if (num == 0 && denom == 0) {
				numerator = 0;
				denominator = 0;
			} else if (num == 0 && denom > 0) {
				numerator = 0;
				denominator = 1;
			} else if (num == 0 && denom < 0) {
				numerator = 0;
				denominator = 1;
			} else if (num > 0 && denom == 0) {
				numerator = 1;
				denominator = 0;
			} else if (num < 0 && denom == 0) {
				numerator = -1;
				denominator = 0;
			} else {
				gcd_val = std::gcd(num, denom);
				if (denom < 0) {
					numerator = -num / gcd_val;
					denominator = -denom / gcd_val;
				} else {
					numerator = num / gcd_val;
					denominator = denom / gcd_val;
				}
			}
		}
		rational(const rational &) = default;
		rational & operator=(const rational &) = default;
		rational(rational &&) = default;
		rational & operator=(rational &&) = default;
		~rational() = default;

		explicit operator int() const{
			return numerator / denominator;
		}
		explicit operator double() const{
			return double(numerator) / double(denominator);
		}
	};

	inline bool operator<(const rational & a, const rational & b) {
		return a.numerator * b.denominator < a.denominator * b.numerator;
	}

	inline bool operator<=(const rational & a, const rational & b) {
		return a.numerator * b.denominator <= a.denominator * b.numerator;
	}

	inline bool operator>(const rational & a, const rational & b) {
		return a.numerator * b.denominator > a.denominator * b.numerator;
	}

	inline bool operator>=(const rational & a, const rational & b) {
		return a.numerator * b.denominator >= a.denominator * b.numerator;
	}

	inline bool operator==(const rational & a, const rational & b) {
		return a.numerator * b.denominator == a.denominator * b.numerator;
	}

	inline bool operator!=(const rational & a, const rational & b) {
		return a.numerator * b.denominator != a.denominator * b.numerator;
	}

	template<typename OS>
	OS && operator<<(OS && os, const rational & a) {
		os << a.numerator << '/' << a.denominator;
		return std::forward<OS>(os);
	}
	
	template<typename IS>
	IS && operator>>(IS && is, rational & a) {
		int num, denom;
		char slash;
		is >> num >> slash >> denom;
		a = rational(num,denom);
		return std::forward<IS>(is);
	}

	inline rational operator+(const rational & a, const rational & b) {
		return rational(a.numerator * b.denominator + a.denominator * b.numerator, a.denominator * b.denominator);
	}

	inline rational operator-(const rational & a, const rational & b) {
		return rational(a.numerator * b.denominator - a.denominator * b.numerator, a.denominator * b.denominator);
	}

	inline rational operator-(const rational & a) {
		return rational(-a.numerator, a.denominator);
	}

	inline rational operator*(const rational & a, const rational & b) {
		return rational(a.numerator * b.numerator, a.denominator * b.denominator);
	}

	inline rational operator/(const rational & a, const rational & b) {
		return rational(a.numerator * b.denominator, a.denominator * b.numerator);
	}

	inline rational & operator+=(rational & a, const rational & b) {
		a = a + b;
		return a;
	}

	inline rational & operator-=(rational & a, const rational & b) {
		a = a - b;
		return a;
	}

	inline rational & operator*=(rational & a, const rational & b) {
		a = a * b;
		return a;
	}

	inline rational & operator/=(rational & a, const rational & b) {
		a = a / b;
		return a;
	}

} // namespace net
#endif