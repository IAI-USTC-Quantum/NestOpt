#ifndef DRAW_SVG_RENDER_HPP
#define DRAW_SVG_RENDER_HPP

#include "digraph.hpp"

#include <algorithm>
#include <cmath>
#include <map>
#include <sstream>
#include <string>
#include <utility>

namespace draw_svg {

inline std::string Digraph::render(int width, int height,
                                   const std::string& title,
                                   double node_radius, bool label_edges) const {
	std::stringstream s;

	s << R"(<svg xmlns="http://www.w3.org/2000/svg" width=")" << width
	  << R"(" height=")" << height
	  << R"(" viewBox="0 0 )" << width << " " << height << R"(">)"
	  << "\n";

	s << "  <rect width=\"100%\" height=\"100%\" fill=\"#fafafa\"/>\n";

	if (!title.empty()) {
		s << "  <text x=\"" << (width / 2) << "\" y=\"30\""
		  << R"( text-anchor="middle" font-family="Segoe UI,system-ui,sans-serif")"
		  << " font-size=\"18\" fill=\"#333\">"
		  << title << "</text>\n";
	}

	const char* edge_colors[] = {
		"#1565c0", "#c62828", "#2e7d32", "#f9a825",
		"#6a1b9a", "#d84315", "#00695c", "#ad1457"
	};
	const int num_edge_colors = sizeof(edge_colors) / sizeof(edge_colors[0]);
	int edge_idx = 0;

	auto get_pos = [&](const std::string& id) -> const Node* {
		auto it = node_index_.find(id);
		if (it != node_index_.end()) return &nodes_[it->second];
		return nullptr;
	};

	std::map<std::pair<std::string, std::string>, int> pair_total;
	for (const auto& e : edges_) {
		if (e.from == e.to) continue;
		auto key = (e.from < e.to) ? std::make_pair(e.from, e.to)
		                           : std::make_pair(e.to, e.from);
		pair_total[key]++;
	}
	std::map<std::pair<std::string, std::string>, int> pair_idx;

	for (const auto& e : edges_) {
		auto* n1 = get_pos(e.from);
		auto* n2 = get_pos(e.to);
		if (!n1 || !n2) continue;

		const char* color = edge_colors[edge_idx % num_edge_colors];
		++edge_idx;

		double x1 = n1->x, y1 = n1->y;
		double x2 = n2->x, y2 = n2->y;

		if (e.from == e.to) {
			double sx = x1 - node_radius * 0.7;
			double sy = y1 - node_radius * 0.7;
			double ex = x1 + node_radius * 0.7;
			double ey = y1 - node_radius * 0.7;
			double c1x = sx - 25.0, c1y = sy - 35.0;
			double c2x = ex + 25.0, c2y = ey - 35.0;
			s << "  <path d=\"M " << sx << "," << sy
			  << " C " << c1x << "," << c1y
			  << " " << c2x << "," << c2y
			  << " " << ex << "," << ey
			  << "\" stroke=\"" << color << "\" stroke-width=\"2\" fill=\"none\"/>\n";
			double tdx = ex - c2x, tdy = ey - c2y;
			double tlen = std::sqrt(tdx * tdx + tdy * tdy);
			if (tlen < 0.001) tlen = 0.001;
			double tux = tdx / tlen, tuy = tdy / tlen;
			double ah = 8.0;
			double ax1 = ex - tux * ah - tuy * ah * 0.5;
			double ay1 = ey - tuy * ah + tux * ah * 0.5;
			double ax2 = ex - tux * ah + tuy * ah * 0.5;
			double ay2 = ey - tuy * ah - tux * ah * 0.5;
			s << "  <polygon points=\"" << ex << "," << ey
			  << " " << ax1 << "," << ay1
			  << " " << ax2 << "," << ay2
			  << "\" fill=\"" << color << "\"/>\n";
			if (label_edges && !e.label.empty()) {
				double mx = x1, my = y1 - node_radius - 25.0;
				s << "  <rect x=\"" << (mx - e.label.size() * 3 - 4)
				  << "\" y=\"" << (my - 8)
				  << "\" width=\"" << (e.label.size() * 6 + 8)
				  << "\" height=\"14\" fill=\"#fafafa\" fill-opacity=\"0.9\" rx=\"2\"/>\n";
				s << "  <text x=\"" << mx << "\" y=\"" << (my + 3) << "\""
				  << R"( text-anchor="middle" font-family="Segoe UI,system-ui,sans-serif")"
				  << " font-size=\"10\" fill=\"" << color << "\">"
				  << e.label << "</text>\n";
			}
		} else {
			double dx = x2 - x1, dy = y2 - y1;
			double len = std::sqrt(dx * dx + dy * dy);
			if (len < 0.001) len = 0.001;
			double ux = dx / len, uy = dy / len;
			double sx = x1 + ux * node_radius;
			double sy = y1 + uy * node_radius;
			double ex = x2 - ux * node_radius;
			double ey = y2 - uy * node_radius;
			auto key = (e.from < e.to) ? std::make_pair(e.from, e.to)
			                           : std::make_pair(e.to, e.from);
			int total = pair_total[key];
			if (total > 1) {
				int idx = pair_idx[key]++;
				double px = -uy, py = ux;
				double off_step = std::min(55.0, len * 0.38);
				double off = (idx - (total - 1) / 2.0) * off_step;
				double cx = (sx + ex) / 2.0 + px * off;
				double cy = (sy + ey) / 2.0 + py * off;
				s << "  <path d=\"M " << sx << "," << sy
				  << " Q " << cx << "," << cy
				  << " " << ex << "," << ey
				  << "\" stroke=\"" << color << "\" stroke-width=\"2\" fill=\"none\"/>\n";
				double tdx = ex - cx, tdy = ey - cy;
				double tlen = std::sqrt(tdx * tdx + tdy * tdy);
				if (tlen < 0.001) tlen = 0.001;
				double tux = tdx / tlen, tuy = tdy / tlen;
				double ah = 8.0;
				double ax1 = ex - tux * ah - tuy * ah * 0.5;
				double ay1 = ey - tuy * ah + tux * ah * 0.5;
				double ax2 = ex - tux * ah + tuy * ah * 0.5;
				double ay2 = ey - tuy * ah - tux * ah * 0.5;
				s << "  <polygon points=\"" << ex << "," << ey
				  << " " << ax1 << "," << ay1
				  << " " << ax2 << "," << ay2
				  << "\" fill=\"" << color << "\"/>\n";
				if (label_edges && !e.label.empty()) {
					double t = 0.5 + (idx - (total - 1) / 2.0) * 0.18;
					double mt = 1.0 - t;
					double curve_mx = mt * mt * sx + 2.0 * mt * t * cx + t * t * ex;
					double curve_my = mt * mt * sy + 2.0 * mt * t * cy + t * t * ey;
					double mx = curve_mx + px * off * 0.55;
					double my = curve_my + py * off * 0.55;
					s << "  <rect x=\"" << (mx - e.label.size() * 3 - 4)
					  << "\" y=\"" << (my - 8)
					  << "\" width=\"" << (e.label.size() * 6 + 8)
					  << "\" height=\"14\" fill=\"#fafafa\" fill-opacity=\"0.9\" rx=\"2\"/>\n";
					s << "  <text x=\"" << mx << "\" y=\"" << (my + 3) << "\""
					  << R"( text-anchor="middle" font-family="Segoe UI,system-ui,sans-serif")"
					  << " font-size=\"10\" fill=\"" << color << "\">"
					  << e.label << "</text>\n";
				}
			} else {
				s << "  <line x1=\"" << sx << "\" y1=\"" << sy << "\""
				  << " x2=\"" << ex << "\" y2=\"" << ey << "\""
				  << " stroke=\"" << color << "\" stroke-width=\"2\"/>\n";
				double ah = 8.0;
				double ax1 = ex - ux * ah - uy * ah * 0.5;
				double ay1 = ey - uy * ah + ux * ah * 0.5;
				double ax2 = ex - ux * ah + uy * ah * 0.5;
				double ay2 = ey - uy * ah - ux * ah * 0.5;
				s << "  <polygon points=\"" << ex << "," << ey
				  << " " << ax1 << "," << ay1
				  << " " << ax2 << "," << ay2
				  << "\" fill=\"" << color << "\"/>\n";
				if (label_edges && !e.label.empty()) {
					double mx = (sx + ex) / 2.0, my = (sy + ey) / 2.0;
					s << "  <rect x=\"" << (mx - e.label.size() * 3 - 4)
					  << "\" y=\"" << (my - 8)
					  << "\" width=\"" << (e.label.size() * 6 + 8)
					  << "\" height=\"14\" fill=\"#fafafa\" fill-opacity=\"0.9\" rx=\"2\"/>\n";
					s << "  <text x=\"" << mx << "\" y=\"" << (my + 3) << "\""
					  << R"( text-anchor="middle" font-family="Segoe UI,system-ui,sans-serif")"
					  << " font-size=\"10\" fill=\"" << color << "\">"
					  << e.label << "</text>\n";
				}
			}
		}
	}

	int dangling_id = 0;
	for (const auto& de : dangling_) {
		auto* n = get_pos(de.node);
		if (!n) continue;
		double x = n->x, y = n->y;
		double angle = 2.0 * M_PI * dangling_id / 8.0;
		double r_out = node_radius + 30;
		s << "  <line x1=\"" << (x + std::cos(angle) * node_radius)
		  << "\" y1=\"" << (y + std::sin(angle) * node_radius) << "\""
		  << " x2=\"" << (x + std::cos(angle) * r_out) << "\""
		  << " y2=\"" << (y + std::sin(angle) * r_out) << "\""
		  << " stroke=\"#9e9e9e\" stroke-width=\"1\" stroke-dasharray=\"4 4\"/>\n";
		if (label_edges && !de.label.empty()) {
			double mx = (x + std::cos(angle) * node_radius
			           + x + std::cos(angle) * r_out) / 2.0;
			double my = (y + std::sin(angle) * node_radius
			           + y + std::sin(angle) * r_out) / 2.0;
			s << "  <text x=\"" << mx << "\" y=\"" << (my - 3) << "\""
			  << R"( text-anchor="middle" font-family="Segoe UI,system-ui,sans-serif")"
			  << " font-size=\"9\" fill=\"#757575\">"
			  << de.label << "</text>\n";
		}
		s << "  <circle cx=\"" << (x + std::cos(angle) * r_out)
		  << "\" cy=\"" << (y + std::sin(angle) * r_out)
		  << "\" r=\"3\" fill=\"none\" stroke=\"#9e9e9e\" stroke-dasharray=\"2 2\"/>\n";
		++dangling_id;
	}

	for (const auto& n : nodes_) {
		s << "  <circle cx=\"" << n.x << "\" cy=\"" << n.y << "\""
		  << " r=\"" << node_radius << "\""
		  << " fill=\"#e3f2fd\" stroke=\"#1565c0\" stroke-width=\"2\"/>\n";
		s << "  <text x=\"" << n.x << "\" y=\"" << n.y << "\""
		  << R"( text-anchor="middle" dominant-baseline="central")"
		  << R"( font-family="Segoe UI,system-ui,sans-serif")"
		  << " font-size=\"14\" font-weight=\"500\" fill=\"#0d47a1\">"
		  << n.label << "</text>\n";
	}

	s << "</svg>\n";
	return s.str();
}

} // namespace draw_svg

#endif
