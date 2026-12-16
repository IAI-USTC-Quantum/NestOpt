/**
 * \file type.hpp
 * 
 * \brief Template for complex data types
 *
 * Copyright (C) 2023 Wang Chao<1023649157@qq.com>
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