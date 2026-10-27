/**
 * \file defalut_io.hpp
 * 
 * \brief To privide text I/O functions for common C++ data types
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

#ifndef UTIL_REFIO_IO_HPP
#define UTIL_REFIO_IO_HPP

#include <map>
#include <set>
#include <utility>
#include <tuple>
#include <vector>
#include <variant>

namespace ref_io{

	template <typename OS>
	OS && write_text(OS && os, const std::monostate & m) {
		return std::forward<OS>(os);
	}

	template <typename IS>
	IS && read_text(IS && is, std::monostate & m) {
		return std::forward<IS>(is);
	}

	template <typename OS, typename T>
	OS && write_text(OS && os, const T & m) {
		os << m; // for atomic data type that is not monostate, we refer to << operator
		return std::forward<OS>(os);
	}

	template <typename IS, typename T>
	IS && read_text(IS && is, T & m) {
		is >> m; // for atomic data type that is not monostate, we refer to >> operator
		return std::forward<IS>(is);
	}

	template <typename OS, typename T, typename V>
	OS && write_text(OS && os, const std::map<T, V> & m);
	template <typename IS, typename T, typename V>
	IS && read_text(IS && is, std::map<T, V> & m);

	template <typename OS, typename T>
	OS && write_text(OS && os, const std::vector<T> & m);
	template <typename IS, typename T>
	IS && read_text(IS && is, std::vector<T> & m);

	template <typename OS, typename T>
	OS && write_text(OS && os, const std::set<T> & m);
	template <typename IS, typename T>
	IS && read_text(IS && is, std::set<T> & m);

	template <typename OS, typename T, typename V>
	OS && write_text(OS && os, const std::pair<T, V> & m);
	template <typename IS, typename T, typename V>
	IS && read_text(IS && is, std::pair<T, V> & m);

	template <typename OS, typename... V>
	OS && write_text(OS && os, const std::tuple<V...> & m);
	template <typename IS, typename... V>
	IS && read_text(IS && is, std::tuple<V...> & m);


	template <typename OS, typename T, typename V>
	OS && write_text(OS && os, const std::map<T, V> & m) {
		os << m.size();
		for (auto & i : m) {
			write_text(write_text(os << ' ', i.first) << ' ', i.second);
		}
		return std::forward<OS>(os);
	}

	template <typename IS, typename T, typename V>
	IS && read_text(IS && is, std::map<T, V> & m) {
		int len;
		is >> len;
		T a;
		V b;
		m.clear();
		for (int i = 0; i < len; ++i) {
			read_text(read_text(is, a), b);
			m[a] = b;
		}
		return std::forward<IS>(is);
	}

	template <typename OS, typename T>
	OS && write_text(OS && os, const std::vector<T> & m) {
		os << m.size();
		for (auto & i : m) {
			write_text(os << ' ', i);
		}
		return std::forward<OS>(os);
	}

	template <typename IS, typename T>
	IS && read_text(IS && is, std::vector<T> & m) {
		int len;
		is >> len;
		T a;
		m.clear();
		for (int i = 0; i < len; ++i) {
			read_text(is, a);
			m.push_back(a);
		}
		return std::forward<IS>(is);
	}

	template <typename OS, typename T, typename V>
	OS && write_text(OS && os, const std::pair<T,V> & m) {
		write_text(os << ' ', m.first);
		write_text(os << ' ', m.second);
		return std::forward<OS>(os);
	}

	template <typename IS, typename T, typename V>
	IS && read_text(IS && is, std::pair<T,V> & m) {
		read_text(is, m.first);
		read_text(is, m.second);
		return std::forward<IS>(is);
	}

	template <typename OS, typename... V>
	OS && write_text(OS && os, const std::tuple<V...> & m) {
		std::apply([&](auto const&... ms){((write_text(os << ' ', ms)), ...);},m);
		return std::forward<OS>(os);
	}

	template <typename IS, typename... V>
	IS && read_text(IS && is, std::tuple<V...> & m) {
		std::apply([&](auto &... ms){((read_text(is, ms)), ...);},m);
		return std::forward<IS>(is);
	}

	template <typename OS, typename T>
	OS && write_text(OS && os, const std::set<T> & m) {
		os << m.size();
		for (auto & i : m) {
			write_text(os << ' ', i);
		}
		return std::forward<OS>(os);
	}

	template <typename IS, typename T>
	IS && read_text(IS && is, std::set<T> & m) {
		int len;
		is >> len;
		T a;
		m.clear();
		for (int i = 0; i < len; ++i) {
			read_text(is, a);
			m.insert(a);
		}
		return std::forward<IS>(is);
	}

} 
#endif