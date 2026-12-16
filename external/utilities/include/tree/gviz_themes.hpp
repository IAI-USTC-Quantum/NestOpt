/**
 * \file gviz_themes.hpp
 * 
 * \brief to provide with some gviz themes to visualize tree
 *
 * Copyright (C) 2023 Wang Chao<1023649157@qq.com>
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