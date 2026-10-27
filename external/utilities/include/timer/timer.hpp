/**
 * \file timer.hpp
 * 
 * \brief This libirary is for the purpose to provide with a timer.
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

#ifndef UTIL_TIMER_HPP
#define UTIL_TIMER_HPP

#include <chrono>
#include <iostream>
#include <unordered_map>

namespace TIMER {
	struct time_record {
		std::chrono::steady_clock::time_point start_time;
		std::chrono::steady_clock::duration cumu_time = std::chrono::steady_clock::duration::zero();
		bool started = false;
	};

	struct timer {
		void del(const std::string & name) {
			records.erase(name);
		}
		void del() {
			records.clear();
		}
		template<typename Device>
		void print(Device && os) {
			std::chrono::duration<double> diff;
			os << "\n========================\n";
			for (auto & rec : records) 
				os << rec.first << "  " << get(rec.first) << "s\n";
			os << "========================\n\n";
		}
		int num() {
			return records.size();
		}
		void start(const std::string & name) {
			auto & rec = records[name];
			if (!rec.started) {
				rec.start_time = std::chrono::steady_clock::now();
				rec.started = true;
			}
		}
		void stop(const std::string & name) {
			auto & rec = records[name];
			if (rec.started) {
				rec.cumu_time += (std::chrono::steady_clock::now() - rec.start_time);
				rec.started = false;
			}
		}
		double get(const std::string & name) {
			time_record * rec;
			std::chrono::duration<double> diff;
			try {
				rec = &records.at(name);
			} catch (std::out_of_range err) {
				return 0;
			}
			if (rec->started) {
				diff = rec->cumu_time + (std::chrono::steady_clock::now() - rec->start_time);
			} else {
				diff = rec->cumu_time;
			}
			return diff.count();
		}
		void zero_out(const std::string & name) {
			if(!records.contains(name))
				return;
			auto & rec = records[name];
			rec.started = false;
			rec.cumu_time = std::chrono::steady_clock::duration::zero();
		}
		void zero_out() {
			for (auto & rec : records) {
				rec.second.started = false;
				rec.second.cumu_time = std::chrono::steady_clock::duration::zero();
			}
		}

	private:
		std::unordered_map<std::string, time_record> records;
	};

	struct timer_lite{

		template<typename Device>
		void print(Device && os) {
			std::chrono::duration<double> diff;
			os << "\n========================\n";
			for (int i = 0; i < records.size(); ++i)
				os << names[i] << "  " << get(i) << "s\n";
			os << "========================\n\n";
		}
		int num() {
			return records.size();
		}
		int regis(const std::string & name) {
			if(!name2ord.contains(name)){
				names.push_back(name);
				name2ord.insert({name,records.size()});
				records.push_back(time_record());
				return records.size() - 1;
			}else
				return name2ord[name];
		}
		void start(const int & ord) {
			auto & rec = records[ord];
			if (!rec.started) {
				rec.start_time = std::chrono::steady_clock::now();
				rec.started = true;
			}
		}
		void stop(const int & ord) {
			auto & rec = records[ord];
			if (rec.started) {
				rec.cumu_time += (std::chrono::steady_clock::now() - rec.start_time);
				rec.started = false;
			}
		}
		double get(const int & ord) {
			time_record * rec;
			std::chrono::duration<double> diff;
			rec = &records.at(ord);
			if (rec->started) {
				diff = rec->cumu_time + (std::chrono::steady_clock::now() - rec->start_time);
			} else {
				diff = rec->cumu_time;
			}
			return diff.count();
		}
		void zero_out(const int & ord) {
			if(ord >= records.size())
				return;
			auto & rec = records[ord];
			rec.started = false;
			rec.cumu_time = std::chrono::steady_clock::duration::zero();
		}
		void zero_out() {
			for (auto & rec : records) {
				rec.started = false;
				rec.cumu_time = std::chrono::steady_clock::duration::zero();
			}
		}

	private:
		std::unordered_map<std::string,int> name2ord;
		std::vector<std::string> names;
		std::vector<time_record> records;
	};

	inline timer benchmark;

	inline timer_lite benchmark_lite;
} // namespace TIMER
#endif
