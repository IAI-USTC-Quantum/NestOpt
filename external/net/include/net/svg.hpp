#ifndef NET_SVG_HPP
#define NET_SVG_HPP

#include "network.hpp"
#include <draw_svg/draw_svg.hpp>
#include <map>
#include <string>

namespace net {

	// Convenience: convert a typed position map to a draw_svg layout policy
	template <typename NodeKey, typename Trait>
	draw_svg::layout_pos layout_pos(
		const std::map<NodeKey, std::pair<double, double>, typename Trait::nodekey_less>& pos) {
		std::map<std::string, std::pair<double, double>> result;
		for (const auto& [k, p] : pos) result[Trait::nodekey_brief(k)] = p;
		return draw_svg::layout_pos{std::move(result)};
	}

	template <typename NodeVal, typename EdgeVal, typename NodeKey, typename EdgeKey, typename Trait>
	std::string Network<NodeVal, EdgeVal, NodeKey, EdgeKey, Trait>::svg(
			const std::string& title,
			int width, int height,
			const std::map<NodeKey, std::pair<double, double>, typename Trait::nodekey_less>& pos,
			double node_radius,
			bool label_bond) const {
		return svg(title, width, height, node_radius, label_bond, net::layout_pos<NodeKey, Trait>(pos));
	}

	template <typename NodeVal, typename EdgeVal, typename NodeKey, typename EdgeKey, typename Trait>
	std::string Network<NodeVal, EdgeVal, NodeKey, EdgeKey, Trait>::svg(
			const std::string& title,
			int width, int height,
			double node_radius,
			bool label_bond) const {
		return svg(title, width, height, node_radius, label_bond, draw_svg::layout_spring{});
	}

	template <typename NodeVal, typename EdgeVal, typename NodeKey, typename EdgeKey, typename Trait>
	template <typename Layout>
	std::string Network<NodeVal, EdgeVal, NodeKey, EdgeKey, Trait>::svg(
			const std::string& title,
			int width, int height,
			double node_radius,
			bool label_bond,
			Layout layout) const {
		draw_svg::Digraph g;
		for (const auto& [k, v] : *this) g.add_node(Trait::nodekey_brief(k));

		std::set<const void*> seen;
		for (const auto& [k, node] : *this) {
			for (const auto& [ek, ind] : node.inds) {
				if (ind.edge_size() == 1) {
					g.add_dangling_edge(Trait::nodekey_brief(k), Trait::edgekey_brief(ek));
				} else if (ind.edge_size() == 2) {
					const void* edge_ptr = static_cast<const void*>(&*ind.edge_itr);
					if (!seen.insert(edge_ptr).second) continue;
					auto& nb = ind.nb_key();
					auto& nb_ek = ind.nb_ind()->first;
					std::string label = std::string(Trait::edgekey_brief(ek))
					                  + " / " + Trait::edgekey_brief(nb_ek);
					g.add_edge(Trait::nodekey_brief(k), Trait::nodekey_brief(nb), label);
				}
			}
		}

		return g.svg(width, height, title, node_radius, label_bond, layout);
	}

} // namespace net

#endif
