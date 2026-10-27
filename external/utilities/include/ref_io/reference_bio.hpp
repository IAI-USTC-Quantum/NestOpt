/**
 * \file defalut_bio.hpp
 * 
 * \brief To privide binary I/O functions for common C++ data types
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


#ifndef UTIL_REFIO_BIO_HPP
#define UTIL_REFIO_BIO_HPP

#include <map>
#include <set>
#include <utility>
#include <tuple>
#include <vector>
#include <variant>
#include <string>
#include <sstream>
#include <type_traits>
#include "type.hpp"

namespace ref_io{


	template <typename OS, typename T>
	OS && write_bin(OS && os, const T & m) {
		if constexpr(std::is_scalar_v<Real_t<T>>)
			os.write(reinterpret_cast<const char *>(&m), sizeof m);
		else // for atomic data type that is not scalar, string or monostate, we refer to < operator
			os < m;
		return std::forward<OS>(os);
	}

	template <typename IS, typename T>
	IS && read_bin(IS && is, T & m) {
		if constexpr(std::is_scalar_v<Real_t<T>>)
			is.read(reinterpret_cast<char *>(&m), sizeof m);
		else // for atomic data type that is not scalar, string or monostate, we refer to > operator
			is > m;
		return std::forward<IS>(is);
	}

	template <typename OS>
	OS && write_bin(OS && os, const std::string & m) {
		std::size_t len = m.size();
		write_bin(os, len);
		os.write(&m[0], len);
		return std::forward<OS>(os);
	}

	template <typename IS>
	IS && read_bin(IS && is, std::string & m) {
		std::size_t len;
		//std::cout<<"this is called"<<std::flush;
		read_bin(is, len);
		//std::cout<<len<<std::flush;
		m.resize(len);
		is.read(&m[0], len);
		return std::forward<IS>(is);
	}

	template <typename OS>
	OS && write_bin(OS && os, const std::monostate & m) {
		return std::forward<OS>(os);
	}

	template <typename IS>
	IS && read_bin(IS && is, std::monostate & m) {
		return std::forward<IS>(is);
	}


	template <typename OS, typename T>
	OS && write_bin(OS && os, const std::set<T> & m);
	template <typename IS, typename T>
	IS && read_bin(IS && is, std::set<T> & m);

	template <typename OS, typename T, typename V>
	OS && write_bin(OS && os, const std::pair<T, V> & m);
	template <typename IS, typename T, typename V>
	IS && read_bin(IS && is, std::pair<T, V> & m);

	template <typename OS, typename... V>
	OS && write_bin(OS && os, const std::tuple<V...> & m);
	template <typename IS, typename... V>
	IS && read_bin(IS && is, std::tuple<V...> & m);

	template <typename OS, typename T, typename V>
	OS && write_bin(OS && os, const std::map<T, V> & m);
	template <typename IS, typename T, typename V>
	IS && read_bin(IS && is, std::map<T, V> & m);

	template <typename OS, typename T>
	OS && write_bin(OS && os, const std::vector<T> & m);
	template <typename IS, typename T>
	IS && read_bin(IS && is, std::vector<T> & m);


	template <typename OS, typename T, typename V>
	OS && write_bin(OS && os, const std::map<T, V> & m) {
		std::size_t len = m.size();
		write_bin(os, len);
		for (auto & i : m) {
			write_bin(write_bin(os, i.first), i.second);
		}
		return std::forward<OS>(os);
	}

	template <typename IS, typename T, typename V>
	IS && read_bin(IS && is, std::map<T, V> & m) {
		std::size_t len;
		read_bin(is, len);
		T a;
		V b;
		m.clear();
		for (std::size_t i = 0; i < len; ++i) {
			read_bin(read_bin(is, a), b);
			m[a] = b;
		}
		return std::forward<IS>(is);
	}

	template <typename OS, typename T>
	OS && write_bin(OS && os, const std::set<T> & m) {
		std::size_t len = m.size();
		write_bin(os, len);
		for (auto & i : m) {
			write_bin(os, i);
		}
		return std::forward<OS>(os);
	}

	template <typename IS, typename T>
	IS && read_bin(IS && is, std::set<T> & m) {
		std::size_t len;
		read_bin(is, len);
		T a;
		m.clear();
		for (std::size_t i = 0; i < len; ++i) {
			read_bin(is, a);
			m.insert(a);
		}
		return std::forward<IS>(is);
	}

	template <typename OS, typename T, typename V>
	OS && write_bin(OS && os, const std::pair<T, V> & m) {
		write_bin(os, m.first);
		write_bin(os, m.second);
		return std::forward<OS>(os);
	}

	template <typename IS, typename T, typename V>
	IS && read_bin(IS && is, std::pair<T, V> & m) {
		read_bin(is, m.first);
		read_bin(is, m.second);
		return std::forward<IS>(is);
	}

	template <typename OS, typename... V>
	OS && write_bin(OS && os, const std::tuple<V...> & m) {
		std::apply([&](auto const&... ms){((write_bin(os << ' ', ms)), ...);},m);
		return std::forward<OS>(os);
	}

	template <typename IS, typename... V>
	IS && read_bin(IS && is, std::tuple<V...> & m) {
		std::apply([&](auto &... ms){((read_bin(is, ms)), ...);},m);
		return std::forward<IS>(is);
	}

	template <typename OS, typename T>
	OS && write_bin(OS && os, const std::vector<T> & m) {
		std::size_t len = m.size();
		write_bin(os, len);
		if constexpr(std::is_scalar_v<Real_t<T>>)
			os.write(reinterpret_cast<const char *>(&m[0]), len * (sizeof m[0]));
		else 
			for (auto & i : m) {
				write_bin(os, i);
			}
		return std::forward<OS>(os);
	}

	template <typename IS, typename T>
	IS && read_bin(IS && is, std::vector<T> & m) {
		std::size_t len;
		T a;
		read_bin(is, len);
		if constexpr(std::is_scalar_v<Real_t<T>>){
			m.resize(len);
			is.read(reinterpret_cast<char *>(&m[0]), len * (sizeof m[0]));
		} else {
			m.clear();
			m.reserve(len);
			for (std::size_t i = 0; i < len; ++i) {
				read_bin(is, a);
				m.push_back(a);
			}
		}
		return std::forward<IS>(is);
	}

	template <typename T>
	std::string serialize(const T & m){
		std::stringstream ss;
		write_bin(ss,m);
		return ss.str();
	}

	template <typename T>
	T & unserialize(T & m, const std::string & str){
		std::stringstream ss(str);
		read_bin(ss,m);
		return m;
	}

}
#endif