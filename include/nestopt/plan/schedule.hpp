#ifndef NESTOPT_PLAN_SCHEDULE_HPP
#define NESTOPT_PLAN_SCHEDULE_HPP

#include "nestopt/plan/layout.hpp"

namespace nestopt::planning {
enum class InputMode { on_demand, resident };

namespace detail {
enum class Action { load, copy, contract };
struct Task { Action action; int tensor; };
struct Schedule { Count peak; std::vector<Task> order; };

struct Allocation {
	Task task;
	Children deps;
	Count size;
};
struct Segment { Count priority; std::size_t begin, end; };

inline std::vector<Segment> segments(const std::vector<Allocation>& tasks, const std::vector<int>& order) {
	const auto n = order.size();
	std::vector<Count> peaks(n), after(n);
	std::vector<std::size_t> tops(n), lows(n);
	Count live;
	for (std::size_t i = 0; i < n; ++i) {
		const auto& t = tasks[order[i]];
		live += t.size;
		peaks[i] = live;
		for (int c : t.deps) if (c >= 0) live -= tasks[c].size;
		after[i] = live;
	}
	std::size_t top = n - 1, low = n - 1;
	for (std::size_t i = n; i-- > 0;) {
		if (peaks[i] > peaks[top]) top = i;
		if (after[i] < after[low]) low = i;
		tops[i] = top;
		lows[i] = low;
	}
	std::vector<Segment> out;
	for (std::size_t i = 0; i < n;) {
		top = tops[i];
		low = lows[top];
		out.push_back({peaks[top] - after[low], i, low + 1});
		i = low + 1;
	}
	return out;
}

inline Schedule schedule(const std::vector<Children>& children, const Layout& layout,
                         std::size_t leaves, InputMode mode, const Count& backing) {
	const bool resident = mode == InputMode::resident;
	std::vector<Allocation> tasks;
	std::vector<int> last(children.size());
	for (std::size_t v = 0; v < children.size(); ++v) {
		const int id = static_cast<int>(v);
		auto deps = children[v];
		for (int& c : deps) if (c >= 0) c = last[c];
		tasks.push_back({{v < leaves ? Action::load : Action::contract, id}, deps,
		                 resident && v < leaves ? Count{} : layout.sizes[v]});
		if (layout.packed[v]) {
			const auto producer = static_cast<int>(tasks.size()) - 1;
			tasks.push_back({{Action::copy, id}, {producer, -1}, layout.sizes[v]});
		}
		last[v] = static_cast<int>(tasks.size()) - 1;
	}
	std::vector<std::vector<int>> orders(tasks.size());
	for (std::size_t v = 0; v < tasks.size(); ++v) {
		auto& out = orders[v];
		auto [a, b] = tasks[v].deps;
		if (a >= 0 && b < 0) out = std::move(orders[a]);
		if (b >= 0) {
			// Liu's hill/valley merge. On ties, preserve the original child order.
			auto left = std::move(orders[a]), right = std::move(orders[b]);
			auto ls = segments(tasks, left), rs = segments(tasks, right);
			out.reserve(left.size() + right.size() + 1);
			std::size_t i = 0, j = 0;
			while (i < ls.size() || j < rs.size()) {
				const bool take_left = j == rs.size() || (i < ls.size() && ls[i].priority >= rs[j].priority);
				const auto& part = take_left ? ls[i++] : rs[j++];
				const auto& from = take_left ? left : right;
				out.insert(out.end(), from.begin() + part.begin, from.begin() + part.end);
			}
		}
		out.push_back(static_cast<int>(v));
	}
	Schedule result;
	Count live = resident ? backing : Count{};
	for (int v : orders.back()) {
		const auto& t = tasks[v];
		live += t.size;
		result.peak = std::max(result.peak, live);
		for (int c : t.deps) if (c >= 0) live -= tasks[c].size;
		result.order.push_back(t.task);
	}
	return result;
}
} // namespace detail
} // namespace nestopt::planning
#endif
