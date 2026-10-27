#ifndef DRAW_SVG_LAYOUT_HPP
#define DRAW_SVG_LAYOUT_HPP

#include "digraph.hpp"

#include <algorithm>
#include <cmath>
#include <map>
#include <utility>

namespace draw_svg {

// -----------------------------------------------------------------------
// Layout policies
// -----------------------------------------------------------------------

struct layout_none {
	void operator()(Digraph&, int, int) const {}
};

struct layout_circle {
	double cx, cy, radius;
	layout_circle(double cx_, double cy_, double r_) : cx(cx_), cy(cy_), radius(r_) {}
	void operator()(Digraph& g, int, int) const;
};

struct layout_spring {
	int iterations = 300;
	double ideal_length = 0.0;
	void operator()(Digraph& g, int width, int height) const;
};

struct layout_pos {
	std::map<std::string, std::pair<double, double>> positions;
	layout_pos() = default;
	layout_pos(std::map<std::string, std::pair<double, double>> pos) : positions(std::move(pos)) {}
	void operator()(Digraph& g, int, int) const {
		for (const auto& [id, p] : positions) {
			auto it = g.node_index_.find(id);
			if (it != g.node_index_.end()) {
				g.nodes_[it->second].x = p.first;
				g.nodes_[it->second].y = p.second;
			}
		}
	}
};

// -----------------------------------------------------------------------
// layout_circle
// -----------------------------------------------------------------------

inline void Digraph::layout_circle(double cx, double cy, double radius) {
	int n = static_cast<int>(nodes_.size());
	for (int i = 0; i < n; ++i) {
		double angle = 2.0 * M_PI * i / n - M_PI / 2.0;
		nodes_[i].x = cx + radius * std::cos(angle);
		nodes_[i].y = cy + radius * std::sin(angle);
	}
}

inline void layout_circle::operator()(Digraph& g, int, int) const {
	g.layout_circle(cx, cy, radius);
}

// -----------------------------------------------------------------------
// layout_spring
// -----------------------------------------------------------------------

inline void Digraph::layout_spring(int width, int height, int iterations,
                                   double ideal_length) {
	if (nodes_.empty()) return;

	if (ideal_length <= 0) {
		ideal_length = std::sqrt(width * width + height * height)
		             / (2.0 * nodes_.size() + 4.0);
	}

	for (std::size_t i = 0; i < nodes_.size(); ++i) {
		double angle = 2.0 * M_PI * i / nodes_.size();
		nodes_[i].x = width / 2.0 + 10.0 * std::cos(angle);
		nodes_[i].y = height / 2.0 + 10.0 * std::sin(angle);
	}

	std::vector<std::vector<std::size_t>> adj(nodes_.size());
	for (const auto& e : edges_) {
		if (e.from == e.to) continue;
		auto fi = node_index_.at(e.from);
		auto ti = node_index_.at(e.to);
		adj[fi].push_back(ti);
		adj[ti].push_back(fi);
	}
	for (auto& nbs : adj) {
		std::sort(nbs.begin(), nbs.end());
		nbs.erase(std::unique(nbs.begin(), nbs.end()), nbs.end());
	}

	double temperature = std::min(width, height) / 10.0;
	double cooling = temperature / iterations;

	for (int iter = 0; iter < iterations; ++iter) {
		std::vector<std::pair<double, double>> force(nodes_.size(), {0, 0});

		for (std::size_t i = 0; i < nodes_.size(); ++i) {
			for (std::size_t j = i + 1; j < nodes_.size(); ++j) {
				double dx = nodes_[i].x - nodes_[j].x;
				double dy = nodes_[i].y - nodes_[j].y;
				double dist_sq = dx * dx + dy * dy;
				if (dist_sq < 1.0) dist_sq = 1.0;
				double dist = std::sqrt(dist_sq);
				double f = (ideal_length * ideal_length) / dist;
				double fx = (dx / dist) * f;
				double fy = (dy / dist) * f;
				force[i].first  += fx; force[i].second += fy;
				force[j].first  -= fx; force[j].second -= fy;
			}
		}

		for (std::size_t i = 0; i < nodes_.size(); ++i) {
			for (std::size_t j : adj[i]) {
				if (j <= i) continue;
				double dx = nodes_[j].x - nodes_[i].x;
				double dy = nodes_[j].y - nodes_[i].y;
				double dist = std::sqrt(dx * dx + dy * dy);
				if (dist < 0.001) dist = 0.001;
				double f = (dist * dist) / ideal_length;
				double fx = (dx / dist) * f;
				double fy = (dy / dist) * f;
				force[i].first  += fx; force[i].second += fy;
				force[j].first  -= fx; force[j].second -= fy;
			}
		}

		double k_ang = ideal_length * 0.3;
		for (std::size_t a = 0; a < nodes_.size(); ++a) {
			if (adj[a].size() < 2) continue;
			for (std::size_t ii = 0; ii < adj[a].size(); ++ii) {
				for (std::size_t jj = ii + 1; jj < adj[a].size(); ++jj) {
					std::size_t b = adj[a][ii];
					std::size_t c = adj[a][jj];
					double abx = nodes_[b].x - nodes_[a].x;
					double aby = nodes_[b].y - nodes_[a].y;
					double acx = nodes_[c].x - nodes_[a].x;
					double acy = nodes_[c].y - nodes_[a].y;
					double len_ab = std::sqrt(abx * abx + aby * aby);
					double len_ac = std::sqrt(acx * acx + acy * acy);
					if (len_ab < 0.001) len_ab = 0.001;
					if (len_ac < 0.001) len_ac = 0.001;
					double dir_bx = abx / len_ab, dir_by = aby / len_ab;
					double dir_cx = acx / len_ac, dir_cy = acy / len_ac;
					double dot   = dir_bx * dir_cx + dir_by * dir_cy;
					double cross = dir_bx * dir_cy - dir_by * dir_cx;
					if (dot <= 0) continue;
					double f_ang = k_ang * dot;
					double perp_bx = -dir_by, perp_by =  dir_bx;
					double perp_cx = -dir_cy, perp_cy =  dir_cx;
					double sign = (cross > 0) ? -1.0 : 1.0;
					force[b].first  += sign * perp_bx * f_ang;
					force[b].second += sign * perp_by * f_ang;
					force[c].first  -= sign * perp_cx * f_ang;
					force[c].second -= sign * perp_cy * f_ang;
				}
			}
		}

		for (std::size_t i = 0; i < nodes_.size(); ++i) {
			double fx = force[i].first, fy = force[i].second;
			double mag = std::sqrt(fx * fx + fy * fy);
			double scale = (mag > temperature) ? (temperature / mag) : 1.0;
			nodes_[i].x += fx * scale;
			nodes_[i].y += fy * scale;
			double margin = ideal_length;
			nodes_[i].x = std::max(margin, std::min(width  - margin, nodes_[i].x));
			nodes_[i].y = std::max(margin, std::min(height - margin, nodes_[i].y));
		}

		temperature -= cooling;
		if (temperature < 0.1) temperature = 0.1;
	}

	double min_x = width, min_y = height, max_x = 0, max_y = 0;
	for (const auto& n : nodes_) {
		min_x = std::min(min_x, n.x); min_y = std::min(min_y, n.y);
		max_x = std::max(max_x, n.x); max_y = std::max(max_y, n.y);
	}
	double span_x = max_x - min_x, span_y = max_y - min_y;
	if (span_x > 1.0 && span_y > 1.0) {
		double margin = ideal_length;
		double scale = std::min((width  - 2.0 * margin) / span_x,
		                        (height - 2.0 * margin) / span_y);
		for (auto& n : nodes_) {
			n.x = margin + (n.x - min_x) * scale;
			n.y = margin + (n.y - min_y) * scale;
		}
	}
}

inline void layout_spring::operator()(Digraph& g, int width, int height) const {
	g.layout_spring(width, height, iterations, ideal_length);
}

} // namespace draw_svg

#endif
