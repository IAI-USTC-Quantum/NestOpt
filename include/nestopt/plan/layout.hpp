#ifndef NESTOPT_PLAN_LAYOUT_HPP
#define NESTOPT_PLAN_LAYOUT_HPP

#include "nestopt/plan/count.hpp"
#include <array>
#include <iterator>
#include <numeric>
#include <tuple>
#include <unordered_map>
#include <unordered_set>

namespace nestopt::planning {
using Axes = std::vector<int>;
using Dimensions = std::vector<Count>;
using Children = std::array<int, 2>;

struct Contract {
	int out, left, right;
	Count m, k, n;
	Dimensions shape;
};

namespace detail {
using AxisSet = std::unordered_set<int>;
using Strides = std::unordered_map<int, Count>;
using Priority = std::tuple<int, int, int>;

template<class Pred> Axes select(const Axes& order, Pred pred) {
	Axes out;
	for (int e : order) if (pred(e)) out.push_back(e);
	return out;
}
inline Axes join(Axes a, const Axes& b) { a.insert(a.end(), b.begin(), b.end()); return a; }
inline std::pair<Axes, Axes> split(const Axes& order, const AxisSet& shared) {
	std::pair<Axes, Axes> parts;
	for (int e : order) (shared.contains(e) ? parts.second : parts.first).push_back(e);
	return parts;
}
inline Count volume(const Axes& axes, const Dimensions& dims) {
	Count n = 1;
	for (int e : axes) n = n * dims[e];
	return n;
}
inline Dimensions shape(const Axes& axes, const Dimensions& dims) {
	Dimensions result;
	for (int e : axes) result.push_back(dims[e]);
	return result;
}
inline Strides strides(const Axes& order, const Dimensions& dims) {
	Strides result;
	Count stride = 1;
	for (auto i = order.rbegin(); i != order.rend(); ++i) {
		result.emplace(*i, stride);
		stride = stride * dims[*i];
	}
	return result;
}
inline bool flat(const Axes& axes, const Strides& offsets, const Dimensions& dims) {
	int prev = -1;
	for (int e : axes) {
		if (dims[e] == 1) continue;
		if (prev >= 0 && offsets.at(prev) != dims[e] * offsets.at(e)) return false;
		prev = e;
	}
	return true;
}
inline Axes permutation(const Axes& from, const Axes& to) {
	Axes out;
	for (int e : to) out.push_back(static_cast<int>(std::find(from.begin(), from.end(), e) - from.begin()));
	return out;
}
struct State {
	Axes order;
	Count copies;
	Axes common;
	std::size_t left = 0, right = 0;
	bool flipped = false;
	Count local;
};
using Table = std::vector<State>;

struct Views {
	Axes free;
	std::vector<std::pair<Axes, std::size_t>> common;
	Count cheapest;
};
struct Choices {
	std::size_t best;
	std::vector<Views> views;
	std::vector<Axes> suggestions;

	const Views* group(const Axes& free) const {
		for (const auto& g : views) if (g.free == free) return &g;
		return nullptr;
	}
};

inline Choices choices(const Table& table, const AxisSet& shared, const Strides* raw,
                       const Dimensions& dims, const std::vector<Priority>& priority) {
	Choices c{};
	for (std::size_t i = 0; i < table.size(); ++i) {
		const auto& s = table[i];
		if (s.copies < table[c.best].copies) c.best = i;
		auto [free, k] = split(s.order, shared);
		Strides contiguous;
		if (!raw) contiguous = strides(s.order, dims);
		const auto& offsets = raw ? *raw : contiguous;
		if (!flat(free, offsets, dims) || !flat(k, offsets, dims)) continue;
		auto g = std::find_if(c.views.begin(), c.views.end(), [&](const auto& v){ return v.free == free; });
		if (g == c.views.end()) { c.views.push_back({free, {}, s.copies}); g = std::prev(c.views.end()); }
		g->cheapest = std::min(g->cheapest, s.copies);
		auto p = std::find_if(g->common.begin(), g->common.end(), [&](const auto& v){ return v.first == k; });
		if (p == g->common.end()) g->common.emplace_back(k, i);
		else if (s.copies < table[p->second].copies) p->second = i;
	}
	auto free = split(table[c.best].order, shared).first;
	c.suggestions.push_back(free);
	std::sort(free.begin(), free.end(), [&](int a, int b){ return priority[a] < priority[b]; });
	c.suggestions.push_back(free);
	std::stable_sort(c.views.begin(), c.views.end(), [](const auto& a, const auto& b){ return a.cheapest < b.cheapest; });
	for (std::size_t i = 0; i < std::min<std::size_t>(2, c.views.size()); ++i)
		c.suggestions.push_back(c.views[i].free);
	std::sort(c.suggestions.begin(), c.suggestions.end());
	c.suggestions.erase(std::unique(c.suggestions.begin(), c.suggestions.end()), c.suggestions.end());
	return c;
}

inline std::pair<std::size_t, Count> pick(const Table& t, std::size_t best, const Views* views,
                                          const Axes& k, const Count& size) {
	if (views) for (const auto& [order, i] : views->common)
		if (order == k && t[i].copies <= t[best].copies + size) return {i, 0};
	return {best, size};
}

inline Table combine(const Table& a, const Table& b, const Choices& ca, const Choices& cb,
                     const Count& size_a, const Count& size_b, const Axes& shared, const Axes* root) {
	Table out;
	for (const Axes& i : ca.suggestions) for (const Axes& j : cb.suggestions) {
		const auto* va = ca.group(i);
		const auto* vb = cb.group(j);
		std::vector<Axes> common{shared};
		for (auto* g : {va, vb}) if (g) for (const auto& entry : g->common)
			if (std::find(common.begin(), common.end(), entry.first) == common.end()) common.push_back(entry.first);
		for (const Axes& k : common) {
			auto [x, wx] = pick(a, ca.best, va, k, size_a);
			auto [y, wy] = pick(b, cb.best, vb, k, size_b);
			Count local = wx + wy, total = a[x].copies + b[y].copies + local;
			for (bool flip : {false, true}) {
				Axes order = flip ? join(j, i) : join(i, j);
				if (root && order != *root) continue;
				auto prev = std::find_if(out.begin(), out.end(), [&](const auto& s){ return s.order == order; });
				State candidate{std::move(order), total, k, x, y, flip, local};
				if (prev == out.end()) out.push_back(std::move(candidate));
				else if (std::tie(total, local) < std::tie(prev->copies, prev->local)) *prev = std::move(candidate);
			}
		}
	}
	return out;
}

struct Layout {
	std::vector<Contract> products;
	std::vector<Axes> operand_orders;
	std::vector<bool> packed;
	std::vector<Count> sizes;
	Axes output;
};

inline Layout optimize_layout(const std::vector<Children>& children, const Dimensions& dims,
                              const std::vector<Axes>& leaves, const std::vector<Axes>& raw) {
	const auto n = leaves.size(), nodes = children.size(), root = nodes - 1;
	std::vector<Axes> full = leaves, ref(nodes), shared(nodes);
	std::vector<Priority> priority(dims.size());
	std::vector<Strides> leaf_strides;
	auto nonunit = [&](int e){ return dims[e] != 1; };
	for (std::size_t v = 0; v < nodes; ++v) {
		if (v < n) leaf_strides.push_back(strides(raw[v], dims));
		else {
			auto [a, b] = children[v];
			AxisSet sa(full[a].begin(), full[a].end()), sb(full[b].begin(), full[b].end());
			auto [fa, k] = split(full[a], sb);
			full.push_back(join(std::move(fa), split(full[b], sa).first));
			shared[v] = select(k, nonunit);
			for (std::size_t p = 0; p < shared[v].size(); ++p)
				priority[shared[v][p]] = {1, -static_cast<int>(v), static_cast<int>(p)};
		}
		ref[v] = select(full[v], nonunit);
	}
	for (std::size_t p = 0; p < ref[root].size(); ++p) priority[ref[root][p]] = {0, 0, static_cast<int>(p)};
	Layout layout{{}, std::vector<Axes>(nodes), std::vector<bool>(nodes), {}, full[root]};
	std::vector<Table> table(nodes);
	for (std::size_t v = 0; v < nodes; ++v) {
		layout.sizes.push_back(volume(ref[v], dims));
		if (v < n) { table[v].push_back({ref[v], 0, {}, 0, 0, false, 0}); continue; }
		auto [a, b] = children[v];
		AxisSet common(shared[v].begin(), shared[v].end());
		auto options = [&](int c){ return choices(table[c], common, std::size_t(c) < n ? &leaf_strides[c] : nullptr, dims, priority); };
		table[v] = combine(table[a], table[b], options(a), options(b), layout.sizes[a], layout.sizes[b],
		                   shared[v], v == root ? &ref[v] : nullptr);
	}
	// Trace only the chosen states. Unit dimensions are restored to public shapes and permutations.
	std::vector<std::size_t> chosen(nodes, 0);
	auto actual = [&](std::size_t v) {
		if (v < n || v == root) return full[v];
		return join(table[v][chosen[v]].order, select(full[v], [&](int e){ return !nonunit(e); }));
	};
	for (std::size_t v = nodes; v-- > n;) {
		const auto& s = table[v].at(chosen[v]);
		auto [a, b] = children[v];
		chosen[a] = s.left;
		chosen[b] = s.right;
		if (s.flipped) std::swap(a, b);
		const Axes ax = actual(a), bx = actual(b);
		AxisSet sa(ax.begin(), ax.end()), sb(bx.begin(), bx.end());
		auto mid = s.order.begin() + (table[a][chosen[a]].order.size() - s.common.size());
		const Axes k = join(s.common, select(ax, [&](int e){ return !nonunit(e) && sb.contains(e); }));
		const Axes fa = join(Axes(s.order.begin(), mid), select(ax, [&](int e){ return !nonunit(e) && !sb.contains(e); }));
		const Axes fb = join(Axes(mid, s.order.end()), select(bx, [&](int e){ return !nonunit(e) && !sa.contains(e); }));
		auto needs_copy = [&](int c, const Axes& axes, const Axes& free) {
			const auto offsets = std::size_t(c) < n ? leaf_strides[c] : strides(axes, dims);
			return !flat(free, offsets, dims) || !flat(k, offsets, dims);
		};
		layout.packed[a] = needs_copy(a, ax, fa);
		layout.packed[b] = needs_copy(b, bx, fb);
		layout.operand_orders[a] = permutation(ax, join(fa, k));
		layout.operand_orders[b] = permutation(bx, join(k, fb));
		layout.products.push_back({static_cast<int>(v), a, b, volume(fa, dims), volume(k, dims), volume(fb, dims),
		                           shape(actual(v), dims)});
	}
	std::reverse(layout.products.begin(), layout.products.end());
	return layout;
}
} // namespace detail
} // namespace nestopt::planning
#endif
