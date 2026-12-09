#ifndef NESTOPT_PLAN_PLAN_HPP
#define NESTOPT_PLAN_PLAN_HPP

#include "nestopt/plan/schedule.hpp"
#include "nestopt/tree/tree.hpp"
#include <variant>

namespace nestopt::planning {
struct Load { int tensor; };
struct Permute { int tensor; Axes order; bool copy; };
using Step = std::variant<Load, Permute, Contract>;

struct ExecutionPlan {
	std::vector<Axes> raw_legs, leaf_axes;
	std::vector<Dimensions> raw_shapes;
	Dimensions dimensions;
	Axes slice_bonds, sum_slice_bonds, output_slice_bonds, output_axes;
	Count sectors = 1, multiplications, copied_elements_per_slice, peak_elements;
	InputMode input_mode = InputMode::on_demand;
	BatchLayout batch_layout = BatchLayout::outermost;
	bool has_hyperedges = false;
	std::vector<Step> steps;
};

inline ExecutionPlan make_plan(const TensorNetwork& net, const CompactTree& tree,
                               InputMode input_mode = InputMode::on_demand,
                               BatchLayout batch_layout = BatchLayout::outermost) {
	net.validate();
	const auto n = net.node_count();
	if (tree.contractions.size() != n - 1)
		throw std::invalid_argument("tree must contain one fewer contraction than there are input tensors");
	if (n > (std::numeric_limits<int>::max() - 1) / 4)
		throw std::invalid_argument("too many tensors for execution task IDs");
	ExecutionPlan p;
	p.input_mode = input_mode;
	p.batch_layout = batch_layout;
	p.raw_legs = net.node_indices;
	std::vector<double> logs;
	for (std::size_t e = 0; e < net.bond_count(); ++e) {
		if (net.type == TensorNetwork::Scale::linear) {
			p.dimensions.emplace_back(net.bond_dimensions[e]);
			logs.push_back(std::log10(net.bond_dimensions[e]));
		} else {
			const double x = std::pow(10., net.log_bond_dimensions[e]), d = std::nearbyint(x);
			if (!std::isfinite(x) || d < 1. || std::abs(x - d) > 1.e-6 * std::max(x, d))
				throw std::invalid_argument("a physical execution plan requires integer bond dimensions");
			p.dimensions.push_back(Count::from_rounded_double(d));
			logs.push_back(std::log10(d));
		}
	}
	std::vector<Children> children(n, {-1, -1});
	Axes active(n);
	std::iota(active.begin(), active.end(), 0);
	for (auto [a,b] : tree.contractions) {
		if (a < 0 || b < 0 || std::size_t(a) >= n || std::size_t(b) >= n ||
		    a == b || active[a] < 0 || active[b] < 0)
			throw std::invalid_argument("inactive or repeated tree operand");
		children.push_back({active[a], active[b]});
		active[a] = static_cast<int>(children.size()) - 1;
		active[b] = -1;
	}
	std::vector<int> incidence(net.bond_count(), 0);
	for (const auto& axes : p.raw_legs) for (int e : axes) ++incidence[e];
	std::vector<bool> in_output(net.bond_count(), false);
	for (int e : net.output_indices) in_output[e] = true;
	std::vector<bool> is_open_output(net.bond_count(), false);
	for (std::size_t e = 0; e < net.bond_count(); ++e) {
		is_open_output[e] = (incidence[e] == 1) || in_output[e];
		if (incidence[e] > 2 || (incidence[e] >= 2 && in_output[e]))
			p.has_hyperedges = true;
	}
	detail::AxisSet cuts;
	for (auto [e, logd] : tree.slices) {
		if (e < 0 || std::size_t(e) >= logs.size() || !cuts.insert(e).second || !std::isfinite(logd) ||
		    std::abs(logd - logs[e]) > std::max(1.e-5, 1.e-9 * std::max(std::abs(logd), std::abs(logs[e]))))
			throw std::invalid_argument("invalid sliced bond ID or dimension");
		p.slice_bonds.push_back(e);
		(is_open_output[e] ? p.output_slice_bonds : p.sum_slice_bonds).push_back(e);
		p.sectors = p.sectors * p.dimensions[e];
	}
	Count backing;
	for (const auto& axes : p.raw_legs) {
		p.leaf_axes.push_back(detail::select(axes, [&](int e){ return !cuts.contains(e); }));
		p.raw_shapes.push_back(detail::shape(axes, p.dimensions));
		if (input_mode == InputMode::resident) backing += detail::volume(axes, p.dimensions);
	}
	auto layout = detail::optimize_layout(children, p.dimensions, p.leaf_axes, p.raw_legs,
	                                      incidence, is_open_output, batch_layout, p.has_hyperedges);
	auto schedule = detail::schedule(children, layout, n, input_mode, backing);
	p.peak_elements = std::move(schedule.peak);
	p.output_axes = std::move(layout.output);
	p.steps.reserve(schedule.order.size());
	auto permute = [&](int t, bool copy) {
		auto& order = layout.operand_orders[t];
		if (copy || !std::is_sorted(order.begin(), order.end()))
			p.steps.emplace_back(Permute{t, std::move(order), copy});
	};
	for (auto [action, t] : schedule.order) {
		switch (action) {
		case detail::Action::load:
			p.steps.emplace_back(Load{t});
			break;
		case detail::Action::copy:
			permute(t, true);
			p.copied_elements_per_slice += layout.sizes[t];
			break;
		case detail::Action::contract: {
			auto& op = layout.products[t - n];
			// Copies already ran at their scheduled positions. Views need no storage.
			for (int c : {op.left, op.right}) if (!layout.packed[c]) permute(c, false);
			p.multiplications += op.b * op.m * op.k * op.n;
			p.steps.emplace_back(std::move(op));
			break;
		}
		}
	}
	p.multiplications = p.multiplications * p.sectors;
	return p;
}
} // namespace nestopt::planning
#endif
