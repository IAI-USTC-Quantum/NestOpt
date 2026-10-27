/**
 * \file type.hpp
 * 
 * \brief Template for complex data types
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

#ifndef UTIL_TYPE_HPP
#define UTIL_TYPE_HPP

#include <complex>
#include <type_traits>

namespace ref_io {

	// Real<T> is the real type associated to the type T
	template<typename T>
	struct Real{
		using Type = T;
	};

	template<typename T>
	struct Real<std::complex<T>>{
		using Type = T;
	};

	template<typename T>
	using Real_t = typename Real<T>::Type;

} 
#endif