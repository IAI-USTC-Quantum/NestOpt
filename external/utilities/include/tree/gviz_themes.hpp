/**
 * \file gviz_themes.hpp
 * 
 * \brief to provide with some gviz themes to visualize tree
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

#ifndef UTIL_GVIZ_THEMES_HPP
#define UTIL_GVIZ_THEMES_HPP
#include <string>
#include <map>
namespace tree {
	// use default plot color in matplotlib
	inline std::map<std::string,std::string> gviz_theme_dark1 = 
	{{"global_bgcolor" , "transparent" },
	{"global_fontcolor" , "white" },
	{"global_fontname" , "Monaco" },
	{"node_strokecolor" , "white" },
	{"node_fontcolor" , "white" },
	{"node_fontname" , "Monaco" },
	{"edge_strokecolor" , "white" },
	{"edge_fontcolor" , "white" },
	{"edge_fontname" , "Monaco" }};

	inline std::map<std::string,std::string> gviz_theme_light1 = 
	{{"global_bgcolor" , "white"},
	{"global_fontcolor" , "black"},
	{"global_fontname" , "Monaco"},
	{"node_strokecolor" , "black"},
	{"node_fontcolor" , "black"},
	{"node_fontname" , "Monaco"},
	{"edge_strokecolor" , "black"},
	{"edge_fontcolor" , "black"},
	{"edge_fontname" , "Monaco"}};


	inline std::map<std::string,std::string> gviz_theme_light2 =
	{{"global_bgcolor" , "transparent"},
	{"global_fontcolor" , "black"},
	{"global_fontname" , "Monaco"},
	{"node_strokecolor" , "black"},
	{"node_fontcolor" , "black"},
	{"node_fontname" , "Monaco"},
	{"edge_strokecolor" , "black"},
	{"edge_fontcolor" , "black"},
	{"edge_fontname" , "Monaco"}};

	inline auto gviz_theme = gviz_theme_dark1;
} // namespace net
#endif