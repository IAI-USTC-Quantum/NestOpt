#ifndef DRAW_SVG_DIGRAPH_HPP
#define DRAW_SVG_DIGRAPH_HPP

#include <string>
#include <unordered_map>
#include <vector>

namespace draw_svg {

struct Node {
	std::string id;
	std::string label;
	double x = 0;
	double y = 0;
};

struct Edge {
	std::string from;
	std::string to;
	std::string label;
};

struct DanglingEdge {
	std::string node;
	std::string label;
};

// Forward declarations --------------------------------------------------
struct layout_none;
struct layout_circle;
struct layout_spring;
struct layout_pos;

// -----------------------------------------------------------------------
// Digraph
// -----------------------------------------------------------------------

class Digraph {
	friend struct layout_circle;
	friend struct layout_spring;
	friend struct layout_pos;

public:
	// Building
	void add_node(const std::string& id, const std::string& label = "");
	void add_edge(const std::string& from, const std::string& to,
	              const std::string& label = "");
	void add_dangling_edge(const std::string& node,
	                       const std::string& label = "");

	// Direct layout (alternative to passing a policy to svg())
	void layout_circle(double cx, double cy, double radius);
	void layout_spring(int width, int height, int iterations = 300,
	                   double ideal_length = 0.0);

	// Render with optional layout policy applied first
	template <typename Layout = layout_none>
	std::string svg(int width, int height, const std::string& title = "",
	                double node_radius = 25, bool label_edges = true,
	                Layout layout = {}) {
		layout(*this, width, height);
		return render(width, height, title, node_radius, label_edges);
	}

private:
	std::vector<Node> nodes_;
	std::vector<Edge> edges_;
	std::vector<DanglingEdge> dangling_;
	std::unordered_map<std::string, std::size_t> node_index_;

	std::string render(int width, int height, const std::string& title,
	                   double node_radius, bool label_edges) const;
};

// =======================================================================
// Inline implementation
// =======================================================================

inline void Digraph::add_node(const std::string& id, const std::string& label) {
	if (node_index_.count(id)) return;
	node_index_[id] = nodes_.size();
	nodes_.push_back({id, label.empty() ? id : label, 0.0, 0.0});
}

inline void Digraph::add_edge(const std::string& from, const std::string& to,
                              const std::string& label) {
	add_node(from);
	add_node(to);
	edges_.push_back({from, to, label});
}

inline void Digraph::add_dangling_edge(const std::string& node,
                                       const std::string& label) {
	add_node(node);
	dangling_.push_back({node, label});
}

} // namespace draw_svg

#endif
