#ifndef UTIL_DRAW_GVIZ_HPP
#define UTIL_DRAW_GVIZ_HPP
#include <string>
#include <cstdlib>
#include <fstream>
#include <initializer_list>
#include <iostream>
#include <map>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#ifdef DRAW_GVIZ_USE_INNER_GRAPH_VIZ
	#include <graphviz/cgraph.h>
	#include <graphviz/gvc.h>
#endif
#ifdef DRAW_GVIZ_SHOW_FIG_USE_CLING
	#include <unistd.h>
#endif

namespace draw_gviz {

	enum Device {file, iTerm2,
#ifdef DRAW_GVIZ_SHOW_FIG_USE_CLING
				cling,
#endif
				gwenview, Preview, eog, user_defined};


	std::string base64_encode(const std::string & in);
	void pause(const bool paused);
	inline std::string user_defined_device = ""; //$1 for title. title.dot is in current file 
	inline Device default_device = iTerm2;

	std::string render(std::string dot_content, const std::string & engine);
	void show_fig_iterm2(const std::string & fig_content, bool tmux);
	bool show_mime(const std::map<std::string, std::string> & contentDict);

	inline void draw_file(const std::string & title, const std::string & dot_script, const bool paused) {
	#ifdef DRAW_GVIZ_USE_INNER_GRAPH_VIZ
		std::ofstream(title+".png", std::ios::binary) << render(dot_script, "neato");
	#else
		std::ofstream("."+title+".dot", std::ios::binary)<<dot_script;
		std::system(("neato -Tpng ./."+title+".dot > ./"+title+".png; rm ."+title+".dot").c_str());
	#endif
	}

	inline void draw_iTerm2(const std::string & title, const std::string & dot_script, const bool paused) {
	#ifdef DRAW_GVIZ_USE_INNER_GRAPH_VIZ
			//show_fig(render(gviz(title, contains, pos, label_bond), "sfdp"), false);
		show_fig_iterm2(render(dot_script, "neato"), false);
	#else
		std::ofstream("."+title+".dot")<<dot_script;
		std::system(("neato -Tpng ./."+title+".dot > ./."+title+".png; rm ."+title+".dot").c_str());
		std::ifstream fig_file("."+title+".png", std::ios::binary);
		std::string fileStr;

		std::istreambuf_iterator<char> inputIt(fig_file), emptyInputIt;
		std::back_insert_iterator<std::string> stringInsert(fileStr);

		std::copy(inputIt, emptyInputIt, stringInsert);
		show_fig_iterm2(fileStr, false);
		fig_file.close();
		std::system(("rm ."+title+".png").c_str());
	#endif
		pause(paused);
	}

#ifdef DRAW_GVIZ_SHOW_FIG_USE_CLING
	inline void draw_cling(const std::string & title, const std::string & dot_script, const bool paused) {
	#ifdef DRAW_GVIZ_USE_INNER_GRAPH_VIZ
			//show_fig(render(gviz(title, contains, pos, label_bond), "sfdp"), false);
		show_mime({{"text/html", "<img src='data:image/png;base64, " + base64_encode(render(dot_script, "neato")) + "'></img>"}});
	#else
		std::ofstream("."+title+".dot")<<dot_script;
		std::system(("neato -Tpng ./."+title+".dot > ./."+title+".png; rm ."+title+".dot").c_str());
		std::ifstream fig_file("."+title+".png", std::ios::binary);
		std::string fileStr;

		std::istreambuf_iterator<char> inputIt(fig_file), emptyInputIt;
		std::back_insert_iterator<std::string> stringInsert(fileStr);

		std::copy(inputIt, emptyInputIt, stringInsert);
		show_mime({{"text/html", "<img src='data:image/png;base64, " + base64_encode(fileStr) + "'></img>"}});
		fig_file.close();
		std::system(("rm ."+title+".png").c_str());
	#endif
		pause(paused);
	}
#endif

	inline void draw_gwenview(const std::string & title, const std::string & dot_script, const bool paused) {
	#ifdef DRAW_GVIZ_USE_INNER_GRAPH_VIZ
		std::ofstream("."+title+".png", std::ios::binary) << render(dot_script, "neato");
	#else
		std::ofstream("."+title+".dot")<<dot_script;
		std::system(("neato -Tpng ./."+title+".dot > ./."+title+".png; rm ."+title+".dot").c_str());
	#endif
		std::system(("gwenview ."+title+".png").c_str());
		pause(paused);
		std::system(("rm ."+title+".png").c_str());
	}

	inline void draw_Preview(const std::string & title, const std::string & dot_script, const bool paused) {
	#ifdef DRAW_GVIZ_USE_INNER_GRAPH_VIZ
		std::ofstream("."+title+".png", std::ios::binary) << render(dot_script, "neato");
	#else
		std::ofstream("."+title+".dot")<<dot_script;
		std::system(("neato -Tpng ./."+title+".dot > ./."+title+".png; rm ."+title+".dot").c_str());
	#endif
		std::system(("open -a Preview ."+title+".png").c_str());
		pause(paused);
		std::system(("rm ."+title+".png").c_str());
	}
	inline void draw_eog(const std::string & title, const std::string & dot_script, const bool paused) {
	#ifdef DRAW_GVIZ_USE_INNER_GRAPH_VIZ
		std::ofstream("."+title+".png", std::ios::binary) << render(dot_script, "neato");
	#else
		std::ofstream("."+title+".dot")<<dot_script;
		std::system(("neato -Tpng ./."+title+".dot > ./."+title+".png; rm ."+title+".dot").c_str());
	#endif
		std::system(("eog ."+title+".png").c_str());
		pause(paused);
		std::system(("rm ."+title+".png").c_str());
	}

	inline void draw_user_defined(const std::string & title, const std::string & dot_script, const bool paused) {
		std::ofstream("."+title+".dot")<<dot_script;
		std::string command=user_defined_device;
		for (std::string::size_type pos{}; command.npos != (pos = command.find("$0", pos)); pos += (title.length()+1))
			command.replace(pos, 2, "."+title);
		std::system(command.c_str());
		pause(paused);

	}

	inline void draw(const std::string & dot_script, const bool paused = true, const std::string & title = "figure", const Device device = default_device){

		switch(device){
		case file:
			draw_file(title,dot_script,paused);
			return;
		case iTerm2:
			draw_iTerm2(title,dot_script,paused);
			return;
#ifdef DRAW_GVIZ_SHOW_FIG_USE_CLING
		case cling:
			draw_cling(title,dot_script,paused);
			return;
#endif
		case gwenview:
			draw_gwenview(title,dot_script,paused);
			return;
		case Preview:
			draw_Preview(title,dot_script,paused);
			return;
		case eog:
			draw_eog(title,dot_script,paused);
			return;
		case user_defined:
			draw_user_defined(title,dot_script,paused);
			return;
		default:
			std::cout << "Device of showing the figure is unsupported!\n";
		}
	}

	#ifdef DRAW_GVIZ_USE_INNER_GRAPH_VIZ
	inline std::string render(std::string dot_content, const std::string & engine) {
		GVC_t * gvc;
		Agraph_t * g;
		char * cres;
		std::string res;
		unsigned int len;
		gvc = gvContext();
		g = agmemread(dot_content.c_str());
		gvLayout(gvc, g, engine.c_str());
		gvRenderData(gvc, g, "png", &cres, &len);
		res = std::string(cres, len);
		gvFreeRenderData(cres);
		gvFreeLayout(gvc, g);
		agclose(g);
		return res;
	}
	#endif

#ifdef DRAW_GVIZ_SHOW_FIG_USE_CLING
	extern int pipeToJupyterFD;
	// https://github.com/root-project/cling/blob/0c880f8472f5a313095203ccd35561b0097b13ec/tools/Jupyter/Kernel.cpp#L54
	inline bool show_mime(const std::map<std::string, std::string> & contentDict) {
		unsigned char sizeLong = sizeof(long);
		if (write(pipeToJupyterFD, &sizeLong, 1) != 1)
			return false;
		long dictSize = contentDict.size();
		if (write(pipeToJupyterFD, &dictSize, sizeof(long)) != sizeof(long))
			return false;

		for (auto iContent : contentDict) {
			const std::string & mimeType = iContent.first;
			long mimeTypeSize = (long)mimeType.size();
			if (write(pipeToJupyterFD, &mimeTypeSize, sizeof(long)) != sizeof(long))
				return false;
			if (write(pipeToJupyterFD, mimeType.c_str(), mimeType.size() + 1) != (long)(mimeType.size() + 1))
				return false;
			const std::string & mimeData = iContent.second;
			const long string_size = mimeData.size();
			if (write(pipeToJupyterFD, &string_size, sizeof(long)) != sizeof(long))
				return false;
			if (write(pipeToJupyterFD, mimeData.data(), string_size) != string_size)
				return false;
		}
		return true;
	}
#endif

	inline void show_fig_iterm2(const std::string & fig_content, bool tmux) {
		if (tmux) {
			std::cout << "\033Ptmux;\033\033]";
		} else {
			std::cout << "\033]";
		}
		std::cout << "1337;File=;inline=1:";
		std::cout << base64_encode(fig_content);
		if (tmux) {
			std::cout << "\a\033\\";
		} else {
			std::cout << "\a";
		}
		std::cout << "\n";
	}

	inline void pause(const bool paused){
		if(paused){
			std::cout << "\x1B[31mPaused.\x1B[0m Please press enter to continue.\n";
			std::cin.ignore(std::numeric_limits<std::streamsize>::max(), '\n');	
		}
	}

	// base64 functions are copied from
	// https://stackoverflow.com/questions/180947/base64-decode-snippet-in-c
	// originally by Manuel Martinez

	inline std::string base64_encode(const std::string & in) {
		std::string out;

		int val = 0, valb = -6;
		for (unsigned char c : in) {
			val = (val << 8) + c;
			valb += 8;
			while (valb >= 0) {
				out.push_back("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/"[(val >> valb) & 0x3F]);
				valb -= 6;
			}
		}
		if (valb > -6)
			out.push_back("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/"[((val << 8) >> (valb + 8)) & 0x3F]);
		while (out.size() % 4)
			out.push_back('=');
		return out;
	}

	inline std::string base64_decode(const std::string & in) {
		std::string out;

		std::vector<int> T(256, -1);
		for (int i = 0; i < 64; i++)
			T["ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/"[i]] = i;

		int val = 0, valb = -8;
		for (unsigned char c : in) {
			if (T[c] == -1)
				break;
			val = (val << 6) + T[c];
			valb += 6;
			if (valb >= 0) {
				out.push_back(char((val >> valb) & 0xFF));
				valb -= 8;
			}
		}
		return out;
	}
}
#endif
