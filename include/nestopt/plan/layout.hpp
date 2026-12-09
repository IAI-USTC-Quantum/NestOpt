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
enum class BatchLayout { outermost, strided };

struct Contract {
	int out, left, right;
	Count b, m, k, n;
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
inline std::tuple<Axes, Axes, Axes> split3(const Axes& order, const AxisSet& batch, const AxisSet& contracted) {
	Axes b, f, k;
	for (int e : order) {
		if (batch.contains(e)) b.push_back(e);
		else if (contracted.contains(e)) k.push_back(e);
		else f.push_back(e);
	}
	return {std::move(b), std::move(f), std::move(k)};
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
// Inputs b, free, k must contain only non-unit axes (dims[e] > 1).
inline bool can_view(const Axes& b, const Axes& free, const Axes& k, const Strides& offsets,
                     const Dimensions& dims, BatchLayout batch_layout) {
	if (!flat(b, offsets, dims) || !flat(free, offsets, dims) || !flat(k, offsets, dims))
		return false;
	if (b.empty()) return true;
	const Count& sb = offsets.at(b.back());
	if (batch_layout == BatchLayout::outermost) {
		if (!free.empty() && sb < offsets.at(free.front())) return false;
		if (!k.empty() && sb < offsets.at(k.front())) return false;
		return true;
	}
	// strided: allow (B,F,K), (B,K,F), (F,B,K), (K,B,F); forbid B innermost when both F and K are non-empty.
	if (!free.empty() && !k.empty() && sb < offsets.at(free.front()) && sb < offsets.at(k.front()))
		return false;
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
	Axes batch;
	Axes common;
	std::size_t left = 0, right = 0;
	bool flipped = false;
	Count local;
};
using Table = std::vector<State>;

struct Views {
	Axes free;
	std::vector<std::tuple<Axes, Axes, std::size_t>> matched;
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

inline Choices choices(const Table& table, const AxisSet& batch_set, const AxisSet& k_set,
                       const Strides* raw, const Dimensions& dims, const std::vector<Priority>& priority,
                       BatchLayout batch_layout) {
	Choices c{};
	for (std::size_t i = 0; i < table.size(); ++i) {
		const auto& s = table[i];
		if (s.copies < table[c.best].copies) c.best = i;
		auto [b, free, k] = split3(s.order, batch_set, k_set);
		Strides contiguous;
		if (!raw) contiguous = strides(s.order, dims);
		const auto& offsets = raw ? *raw : contiguous;
		if (!can_view(b, free, k, offsets, dims, batch_layout)) continue;
		auto g = std::find_if(c.views.begin(), c.views.end(), [&](const auto& v){ return v.free == free; });
		if (g == c.views.end()) { c.views.push_back({free, {}, s.copies}); g = std::prev(c.views.end()); }
		g->cheapest = std::min(g->cheapest, s.copies);
		auto p = std::find_if(g->matched.begin(), g->matched.end(),
		                      [&](const auto& v){ return std::get<0>(v) == b && std::get<1>(v) == k; });
		if (p == g->matched.end()) g->matched.emplace_back(std::move(b), std::move(k), i);
		else if (s.copies < table[std::get<2>(*p)].copies) std::get<2>(*p) = i;
	}
	auto free = std::get<1>(split3(table[c.best].order, batch_set, k_set));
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
                                          const Axes& b, const Axes& k, const Count& size) {
	if (views) for (const auto& [b_ord, k_ord, i] : views->matched)
		if (b_ord == b && k_ord == k && t[i].copies <= t[best].copies + size) return {i, 0};
	return {best, size};
}

inline Table combine(const Table& a, const Table& b, const Choices& ca, const Choices& cb,
                     const Count& size_a, const Count& size_b, const Axes& batch_ref,
                     const Axes& shared_ref, const std::vector<Priority>& priority, const Axes* root) {
	Axes batch_prio = batch_ref;
	std::sort(batch_prio.begin(), batch_prio.end(), [&](int u, int v){ return priority[u] < priority[v]; });
	Table out;
	for (const Axes& i : ca.suggestions) for (const Axes& j : cb.suggestions) {
		const auto* va = ca.group(i);
		const auto* vb = cb.group(j);
		std::vector<std::pair<Axes, Axes>> pairs;
		auto add_pair = [&](const Axes& b_ord, const Axes& k_ord) {
			for (const auto& p : pairs) if (p.first == b_ord && p.second == k_ord) return;
			pairs.emplace_back(b_ord, k_ord);
		};
		add_pair(batch_ref, shared_ref);
		if (batch_prio != batch_ref) add_pair(batch_prio, shared_ref);
		for (auto* g : {va, vb}) if (g) for (const auto& [b_ord, k_ord, _] : g->matched)
			add_pair(b_ord, k_ord);
		for (const auto& [b_ord, k_ord] : pairs) {
			auto [x, wx] = pick(a, ca.best, va, b_ord, k_ord, size_a);
			auto [y, wy] = pick(b, cb.best, vb, b_ord, k_ord, size_b);
			Count local = wx + wy, total = a[x].copies + b[y].copies + local;
			for (bool flip : {false, true}) {
				Axes order = join(b_ord, flip ? join(j, i) : join(i, j));
				if (root && order != *root) continue;
				auto prev = std::find_if(out.begin(), out.end(), [&](const auto& s){ return s.order == order; });
				State candidate{std::move(order), total, b_ord, k_ord, x, y, flip, local};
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
                              const std::vector<Axes>& leaves, const std::vector<Axes>& raw,
                              const std::vector<int>& incidence, const std::vector<bool>& is_open_output,
                              BatchLayout batch_layout = BatchLayout::outermost,
                              bool allow_root_reorder = false) {
	const auto n = leaves.size(), nodes = children.size(), root = nodes - 1;
	std::vector<Axes> full = leaves, ref(nodes), batch(nodes), shared(nodes);
	std::vector<AxisSet> batch_all_set(nodes), k_all_set(nodes);
	std::vector<std::unordered_map<int, int>> counts(nodes);
	std::vector<Priority> priority(dims.size());
	std::vector<Strides> leaf_strides;
	auto nonunit = [&](int e){ return dims[e] != 1; };
	for (std::size_t v = 0; v < nodes; ++v) {
		if (v < n) {
			leaf_strides.push_back(strides(raw[v], dims));
			for (int e : leaves[v]) counts[v][e] = 1;
		} else {
			auto [a, b] = children[v];
			AxisSet sa(full[a].begin(), full[a].end()), sb(full[b].begin(), full[b].end());
			Axes b_all, k_all, fa_all, fb_all;
			for (int e : full[a]) {
				if (sb.contains(e)) {
					const int cnt = counts[a].at(e) + counts[b].at(e);
					if (!is_open_output[e] && cnt == incidence[e]) {
						k_all.push_back(e);
						k_all_set[v].insert(e);
					} else {
						b_all.push_back(e);
						batch_all_set[v].insert(e);
						counts[v][e] = cnt;
					}
				} else {
					fa_all.push_back(e);
					counts[v][e] = counts[a].at(e);
				}
			}
			for (int e : full[b]) {
				if (!sa.contains(e)) {
					fb_all.push_back(e);
					counts[v][e] = counts[b].at(e);
				}
			}
			full.push_back(join(std::move(b_all), join(std::move(fa_all), fb_all)));
			batch[v] = select(full[v], [&](int e){ return nonunit(e) && batch_all_set[v].contains(e); });
			shared[v] = select(k_all, nonunit);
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
		if (v < n) { table[v].push_back({ref[v], 0, {}, {}, 0, 0, false, 0}); continue; }
		auto [a, b] = children[v];
		AxisSet b_set(batch[v].begin(), batch[v].end());
		AxisSet k_set(shared[v].begin(), shared[v].end());
		auto options = [&](int c) {
			return choices(table[c], b_set, k_set, std::size_t(c) < n ? &leaf_strides[c] : nullptr,
			               dims, priority, batch_layout);
		};
		const Axes* root_filter = (v == root && !allow_root_reorder) ? &ref[v] : nullptr;
		table[v] = combine(table[a], table[b], options(a), options(b), layout.sizes[a], layout.sizes[b],
		                   batch[v], shared[v], priority, root_filter);
	}
	// Trace only the chosen states. Unit dimensions are restored to public shapes and permutations.
	std::vector<std::size_t> chosen(nodes, 0);
	if (allow_root_reorder && root >= n) {
		std::size_t best_root = 0;
		for (std::size_t i = 1; i < table[root].size(); ++i) {
			const auto key = [&](std::size_t idx) {
				const auto& s = table[root][idx];
				return std::tuple(s.copies, s.local, s.order != ref[root]);
			};
			if (key(i) < key(best_root)) best_root = i;
		}
		chosen[root] = best_root;
	}
	auto actual = [&](std::size_t v) {
		if (v < n || (v == root && !allow_root_reorder)) return full[v];
		return join(table[v][chosen[v]].order, select(full[v], [&](int e){ return !nonunit(e); }));
	};
	layout.output = actual(root);
	for (std::size_t v = nodes; v-- > n;) {
		const auto& s = table[v].at(chosen[v]);
		auto [a, b] = children[v];
		chosen[a] = s.left;
		chosen[b] = s.right;
		if (s.flipped) std::swap(a, b);
		const Axes ax = actual(a), bx = actual(b);
		AxisSet sa(ax.begin(), ax.end()), sb(bx.begin(), bx.end());
		const std::size_t b_len = s.batch.size();
		const std::size_t fa_len = table[a][chosen[a]].order.size() - b_len - s.common.size();
		const Axes fa_nonunit(s.order.begin() + b_len, s.order.begin() + b_len + fa_len);
		const Axes fb_nonunit(s.order.begin() + b_len + fa_len, s.order.end());
		const Axes b_axes = join(s.batch, select(ax, [&](int e){ return !nonunit(e) && batch_all_set[v].contains(e); }));
		const Axes k_axes = join(s.common, select(ax, [&](int e){ return !nonunit(e) && k_all_set[v].contains(e); }));
		const Axes fa = join(fa_nonunit, select(ax, [&](int e){ return !nonunit(e) && !sb.contains(e); }));
		const Axes fb = join(fb_nonunit, select(bx, [&](int e){ return !nonunit(e) && !sa.contains(e); }));
		auto needs_copy = [&](int c, const Axes& axes, const Axes& free_nonunit) {
			const auto offsets = std::size_t(c) < n ? leaf_strides[c] : strides(axes, dims);
			return !can_view(s.batch, free_nonunit, s.common, offsets, dims, batch_layout);
		};
		layout.packed[a] = needs_copy(a, ax, fa_nonunit);
		layout.packed[b] = needs_copy(b, bx, fb_nonunit);
		layout.operand_orders[a] = permutation(ax, join(b_axes, join(fa, k_axes)));
		layout.operand_orders[b] = permutation(bx, join(b_axes, join(k_axes, fb)));
		layout.products.push_back({static_cast<int>(v), a, b, volume(b_axes, dims), volume(fa, dims),
		                           volume(k_axes, dims), volume(fb, dims), shape(actual(v), dims)});
	}
	std::reverse(layout.products.begin(), layout.products.end());
	return layout;
}
} // namespace detail
} // namespace nestopt::planning
#endif
