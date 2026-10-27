#ifndef NET_GVIZ_HPP
#define NET_GVIZ_HPP

#include "gviz_themes.hpp"
#include "network.hpp"
#include "node.hpp"
#include <fstream>
#include <map>
#include <set>
#include <sstream>
#include <string>

namespace net {

	template <typename NodeVal, typename EdgeVal, typename NodeKey, typename EdgeKey, typename Trait>
	std::string Network<NodeVal, EdgeVal, NodeKey, EdgeKey, Trait>::gviz(
			const std::string & title,
			const bool label_bond,
			const std::vector<std::set<NodeKey, typename Trait::nodekey_less>> & groups,
			const std::map<NodeKey,std::pair<int,int>, typename Trait::nodekey_less> & pos) const {

		consistency(std::cout);
		
		std::stringstream dot_content;
		bool found;
		std::set<NodeKey, typename Trait::nodekey_less> drawn_nodes;
		int grp_num;

		grp_num=1;
		for (auto & g : groups) 
			if (g.size() > 0)
				grp_num++;

		std::string strokecolor,fontcolor,fontname;

		dot_content << "digraph G {\n";
		dot_content << "  scale=0.5\n";
		dot_content << "  dpi=100\n";
		dot_content << "  bgcolor=\"" << gviz_theme["global_bgcolor"] << "\"\n";
		dot_content << "  fontcolor=\"" << gviz_theme["global_fontcolor"] << "\"\n";
		dot_content << "  fontname=\"" << gviz_theme["global_fontname"] << "\"\n";
		dot_content << "  label = < <table border=\"0\" color=\""<<gviz_theme["global_bgcolor"]<<"\" cellborder=\"1\" cellspacing=\"4\"> <TR><TD COLSPAN=\""<<grp_num<<"\">"<<title<<"</TD></TR><TR>";

		dot_content<<"<TD>legend: </TD>";
		//dot_content<<"<TD color=\"red\" ><font color=\"blue\" face =\"Courier New\">legend :</font></TD>";

		strokecolor=gviz_theme["node_strokecolor"];
		fontcolor=gviz_theme["node_fontcolor"];
		fontname=gviz_theme["node_fontname"];
		dot_content << "<TD color=\""<<strokecolor<<"\" ><font color=\""<<fontcolor<<"\" face =\""<<fontname<<"\">default</font></TD>";
		for (int i = 0; i < groups.size(); ++i){
			strokecolor=gviz_theme["node_strokecolor"];
			fontcolor=gviz_theme["node_fontcolor"];
			fontname=gviz_theme["node_fontname"];
			if (groups[i].size() > 0) {
				if(gviz_theme.find("node_strokecolor_group"+ std::to_string(i))!=gviz_theme.end())
					strokecolor=gviz_theme["node_strokecolor_group"+ std::to_string(i)];
				if(gviz_theme.find("node_fontcolor_group"+ std::to_string(i))!=gviz_theme.end())
					fontcolor=gviz_theme["node_fontcolor_group"+ std::to_string(i)];
				if(gviz_theme.find("node_fontname_group"+ std::to_string(i))!=gviz_theme.end())
					fontname=gviz_theme["node_fontname_group"+ std::to_string(i)];
				dot_content << "<TD color=\""<<strokecolor<<"\" ><font color=\""<<fontcolor<<"\" face =\""<<fontname<<"\">group" << i<<"</font></TD>";
				break;
			}
		}

		dot_content << "</TR></table>>\n";

		for (auto & s_it : *this) {
			auto & nodekey1 = s_it.first;
			strokecolor=gviz_theme["node_strokecolor"];
			fontcolor=gviz_theme["node_fontcolor"];
			fontname=gviz_theme["node_fontname"];
			for (int i = 0; i < groups.size(); ++i)
				if (groups[i].contains(nodekey1)){
					if(gviz_theme.find("node_strokecolor_group"+ std::to_string(i))!=gviz_theme.end())
						strokecolor=gviz_theme["node_strokecolor_group"+ std::to_string(i)];
					if(gviz_theme.find("node_fontcolor_group"+ std::to_string(i))!=gviz_theme.end())
						fontcolor=gviz_theme["node_fontcolor_group"+ std::to_string(i)];
					if(gviz_theme.find("node_fontname_group"+ std::to_string(i))!=gviz_theme.end())
						fontname=gviz_theme["node_fontname_group"+ std::to_string(i)];
				}

			dot_content << "  " << Trait::nodekey_brief(nodekey1)
						<< " [ color=\"" << strokecolor << "\", label = \"" << Trait::nodekey_brief(nodekey1) << "\", fontcolor=\"" << fontcolor << "\", fontname=\"" << fontname<<"\"";
			auto search = pos.find(nodekey1);
			if(search != pos.end())
				dot_content << ", pos=\""<< std::to_string(3*search->second.first) << "," << std::to_string(2*search->second.second) << "!\"";
			dot_content << "]\n";

		}
		dot_content << "subgraph bond {\n";
		dot_content << "  edge[dir=none]\n";

		for (auto & s_it : *this) {
			auto & nodekey1 = s_it.first;
			for (auto & b_it : s_it.second.inds) {
				if(b_it.second.edge_size()!=1){
					auto & ind1 = b_it.first;
					auto & nodekey2 = b_it.second.nb_key();
					auto & ind2 = b_it.second.nb_ind()->first;
					if (drawn_nodes.count(nodekey2) == 0) {
						strokecolor=gviz_theme["edge_strokecolor"];
						fontcolor=gviz_theme["edge_fontcolor"];
						fontname=gviz_theme["edge_fontname"];
						for (int i = 0; i < groups.size(); ++i)
							if (groups[i].contains(nodekey1) && groups[i].contains(nodekey2)){
								if(gviz_theme.find("edge_strokecolor_group"+ std::to_string(i))!=gviz_theme.end())
									strokecolor=gviz_theme["edge_strokecolor_group"+ std::to_string(i)];
								if(gviz_theme.find("edge_fontcolor_group"+ std::to_string(i))!=gviz_theme.end())
									fontcolor=gviz_theme["edge_fontcolor_group"+ std::to_string(i)];
								if(gviz_theme.find("edge_fontname_group"+ std::to_string(i))!=gviz_theme.end())
									fontname=gviz_theme["edge_fontname_group"+ std::to_string(i)];
							}

						dot_content << "  " << Trait::nodekey_brief(nodekey1) << " -> " << Trait::nodekey_brief(nodekey2)
										<< " [fontcolor=\"" << fontcolor << "\", fontname=\"" << fontname  << "\", color=\"" << strokecolor<<"\"";
						if (label_bond)
							dot_content << ", taillabel = \"" << Trait::edgekey_brief(ind1) << "\",headlabel =\"" << Trait::edgekey_brief(ind2) << "\"";
						dot_content << ", len=10]\n";
					}
				}
			}
			drawn_nodes.insert(nodekey1);
		}

		dot_content << "}\n";

		dot_content << "}\n";

		//std::cout<<dot_content.str();
		return dot_content.str();
	}

} // namespace net
#endif