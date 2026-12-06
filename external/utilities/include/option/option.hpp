/**
 * \file option.hpp
 * 
 * \brief This libirary is for the purpose to enable the use of input
 * parameters for a program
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

#ifndef UTIL_OPTION_HPP
#define UTIL_OPTION_HPP

#include <variant>
#include <map>
#include <complex>
#include <string>
#include <vector>
#include <sstream>
#include <cctype>
#include <algorithm>
#include <iomanip>
#include <stdexcept>
#include <type_traits>
#include <assert/assert.hpp>
namespace OPTION{

	template<typename T>
	class TypeAbbr{
	public:
		constexpr static const char* abbr = " ";
	};

	template<>
	class TypeAbbr<bool>{
	public:
		constexpr static const char* abbr = "l";
	};

	template<>
	class TypeAbbr<int>{
	public:
		constexpr static const char* abbr = "i";
	};

	template<>
	class TypeAbbr<long long>{
	public:
		constexpr static const char* abbr = "q";
	};

	template<>
	class TypeAbbr<double>{
	public:
		constexpr static const char* abbr = "d";
	};

	template<>
	class TypeAbbr<std::complex<double>>{
	public:
		constexpr static const char* abbr = "z";
	};

	template<>
	class TypeAbbr<std::string>{
	public:
		constexpr static const char* abbr = "a";
	};

	template<typename T>
	class TypeAbbr<std::vector<T>>{
	public:
		constexpr static const char* abbr = "";
	};

	template<>
	class TypeAbbr<std::vector<bool>>{
	public:
		constexpr static const char* abbr = "lv";
	};

	template<>
	class TypeAbbr<std::vector<int>>{
	public:
		constexpr static const char* abbr = "iv";
	};

	template<>
	class TypeAbbr<std::vector<double>>{
	public:
		constexpr static const char* abbr = "dv";
	};

	template<>
	class TypeAbbr<std::vector<std::complex<double>>>{
	public:
		constexpr static const char* abbr = "zv";
	};

	template<>
	class TypeAbbr<std::vector<std::string>>{
	public:
		constexpr static const char* abbr = "av";
	};

	template <typename T>
	struct IsOptionVector : std::false_type {};

	template <typename T>
	struct IsOptionVector<std::vector<T>> : std::true_type {};

	using OptionItem = std::variant<bool,int,double,std::complex<double>,std::string,
		std::vector<bool>,std::vector<int>,std::vector<double>,
		std::vector<std::complex<double>>,std::vector<std::string>,long long>;
	
	struct Option: public std::map<std::string, OptionItem>{
	public:
		using std::map<std::string, OptionItem>::map;

		template <typename IS>
		explicit Option(IS && is){
			is >> *this;
		};

		std::vector<std::string> order;
		std::map<std::string, bool> default_tag;
		template <typename Data>
		Data& get(const std::string & name){
			UTIL_ALWAYS_ASSERT("option", this->contains(name), "item " + name + " not found in option")
			auto pval = std::get_if<Data>(&(*this)[name]);
			UTIL_ALWAYS_ASSERT("option", pval, "item " + name + " of incorrect type " + TypeAbbr<Data>::abbr + " in option")
			return *pval;
		}
			
		template <typename Data>
		const Data& get(const std::string & name) const{
			UTIL_ALWAYS_ASSERT("option", this->contains(name), "item " + name + " not found in option")
			auto pval = std::get_if<Data>(&(this->at(name)));
			UTIL_ALWAYS_ASSERT("option", pval, "item " + name + " of incorrect type " + TypeAbbr<Data>::abbr + " in option")
			return *pval;
		}

		template <typename Data>
		Data get_or(const std::string & name, const Data & default_value) const{
			if(!this->contains(name))
				return default_value;
			return this->get<Data>(name);
		}

		bool is_default(const std::string & name) const{
			auto it = default_tag.find(name);
			return it != default_tag.end() && it->second;
		}

		template <typename Data>
		void set(const std::string & name, const Data & val){
			if(!this->contains(name))
				order.push_back(name);
			(*this)[name] = val;
			default_tag[name] = false;
		}

		template <typename Data>
		void set_default(const std::string & name, const Data & val){
			if(!this->contains(name)){
				order.push_back(name);
				(*this)[name] = val;
				default_tag[name] = true;
			}
		}
	};

	template <typename OS>
	OS && option_item_write(OS && os, const OptionItem & m) {
		std::visit([&](auto&& arg) {
			using T = std::decay_t<decltype(arg)>;
			os << " " << TypeAbbr<T>::abbr;
			if constexpr (IsOptionVector<T>::value) {
				for(const auto& item : arg)
					os << " " << item;
				os << '\n';
			}else
				os << " " << arg << '\n';
        }, m);
		return std::forward<OS>(os);
	}

	inline std::vector<std::string> option_vector_tokens(std::istream& is) {
		std::string rest;
		std::getline(is, rest);
		std::vector<std::string> tokens;
		std::string token;
		int paren_depth = 0;
		auto flush = [&](){
			if(!token.empty()){
				tokens.push_back(token);
				token.clear();
			}
		};
		for(char c : rest){
			if(paren_depth == 0 && c == '#')
				break;
			if(c == '(')
				++paren_depth;
			else if(c == ')' && paren_depth > 0)
				--paren_depth;
			if(paren_depth == 0 && (std::isspace(static_cast<unsigned char>(c)) || c == ','))
				flush();
			else
				token.push_back(c);
		}
		flush();
		return tokens;
	}

	template <typename T>
	std::vector<T> option_vector_read(std::istream& is) {
		std::vector<T> result;
		for(const auto& token : option_vector_tokens(is)) {
			std::stringstream ss(token);
			T value;
			if(!(ss >> value))
				throw std::runtime_error("invalid option vector item: " + token);
			ss >> std::ws;
			if(!ss.eof())
				throw std::runtime_error("invalid option vector item: " + token);
			result.push_back(value);
		}
		return result;
	}

	template <>
	inline std::vector<std::string> option_vector_read<std::string>(std::istream& is) {
		return option_vector_tokens(is);
	}

	template <typename T>
	T option_scalar_read(std::istream& is) {
		T value{};
		if(!(is >> value))
			throw std::runtime_error(std::string("invalid option value for type: ") + TypeAbbr<T>::abbr);
		if(!is.eof()) {
			is >> std::ws;
			if(!is.eof() && is.peek() != '#')
				throw std::runtime_error("extra characters after option value");
		}
		return value;
	}

	template <typename IS>
	IS && option_item_read(IS && is, OptionItem & m) {
		std::string type;
		if(!(is >> type))
			throw std::runtime_error("missing option type");
		if(type=="l"){
			m=OptionItem(option_scalar_read<bool>(is));
		}else if(type=="i"){
			m=OptionItem(option_scalar_read<int>(is));
		}else if(type=="q"){
			m=OptionItem(option_scalar_read<long long>(is));
		}else if(type=="a"){
			m=OptionItem(option_scalar_read<std::string>(is));
		}else if(type=="d"){
			m=OptionItem(option_scalar_read<double>(is));
		}else if(type=="z"){
			m=OptionItem(option_scalar_read<std::complex<double>>(is));
		}else if(type=="lv"){
			m=OptionItem(option_vector_read<bool>(is));
		}else if(type=="iv"){
			m=OptionItem(option_vector_read<int>(is));
		}else if(type=="av"){
			m=OptionItem(option_vector_read<std::string>(is));
		}else if(type=="dv"){
			m=OptionItem(option_vector_read<double>(is));
		}else if(type=="zv"){
			m=OptionItem(option_vector_read<std::complex<double>>(is));
		}else
			throw std::runtime_error("unknown option type: " + type);
		return std::forward<IS>(is);
	}

	template <typename OS>
	OS && operator<<(OS && os, const Option & m) {
		for(auto & key : m.order)
			option_item_write(os<<std::left<<std::setw(20)<<key<<std::setw(4),m.at(key));
		return std::forward<OS>(os);
	}

	template <typename IS>
	IS && operator>>(IS && is, Option & m) {
		for (std::string line; std::getline(is, line); ) {
			std::stringstream linestream(line);
			std::string name;
			if(!(linestream >> name) || name.front() == '#')
				continue;
			OptionItem val;
			option_item_read(linestream, val);
			m.set(name, val);
		}
		if(is.bad())
			throw std::runtime_error("cannot read option stream");
		return std::forward<IS>(is);
	}
}
#endif
