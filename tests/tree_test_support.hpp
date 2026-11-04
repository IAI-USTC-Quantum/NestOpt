#ifndef TREE_TEST_SUPPORT_HPP
#define TREE_TEST_SUPPORT_HPP

#include "nestopt/agent.hpp"
#include "nestopt/preprocess/preprocess.hpp"
#include <optional>
#include <type_traits>

// Tests keep the one Agent next to its Tree; production code can allocate it separately.
template <typename Lat = net::Network<double, double>> struct TestTree : nestopt::Tree<Lat> {
	nestopt::Agent<Lat> agent;
	explicit TestTree(const Lat& lat) : nestopt::Tree<Lat>(lat) { agent.work_on(*this); }
};

// Legacy test scenarios load, repair and then bind; loading itself belongs to Tree.
template <typename Lat>
void load_tree(nestopt::Agent<Lat>& agent, const nestopt::CompactTree& compact) {
	agent.tree().load_tree(compact);
}

template <typename Lat, typename Source>
    requires (!std::is_same_v<std::remove_cvref_t<Source>, nestopt::CompactTree>)
std::unique_ptr<nestopt::Tree<Lat>> load_tree(nestopt::Agent<Lat>& agent, Source& source) {
	if (agent.has_tree() || agent.state() != nestopt::Agent<Lat>::State::idle)
		throw std::logic_error("test load-and-bind requires an unbound idle Agent");
	auto loaded = [&] {
		if constexpr (std::is_base_of_v<std::istream, std::remove_cvref_t<Source>>)
			return nestopt::Tree<Lat>::read(source);
		else
			return source.duplicate();
	}();
	loaded->fix_cost();
	agent.work_on(*loaded);
	return loaded;
}

template <typename Lat>
nestopt::Agent<Lat>& agent_of(const nestopt::TreeWindow<Lat>& window) {
	return static_cast<TestTree<Lat>&>(window.owner()).agent;
}

template <typename Lat> double window_cost(const nestopt::TreeWindow<Lat>& window) {
	double cost = nestopt::cost_domain::additive_zero();
	for (auto* node : *window.internal_nodes)
		cost = nestopt::cost_domain::combine_cost(cost, node->val.this_cost);
	return cost;
}

template <typename Function> struct TestOptimizer : nestopt::CountedOptimizer {
	Function function;
	explicit TestOptimizer(Function function) : function(std::move(function)) {}
	template <typename Agent> bool run(Agent& agent, double, std::default_random_engine&) {
		function(agent);
		return true;
	}
};

// Run one standalone operation through a real optimizer scope. Lifecycle tests
// use Agent directly, so this adapter cannot hide view-switching failures there.
template <typename Lat> struct WindowOperations {
	using Window = nestopt::TreeWindow<Lat>;
	using Agent = nestopt::Agent<Lat>;
	Window& window;

	template <typename Function>
	std::invoke_result_t<Function, Agent&> call(Function&& function) {
		using Result = std::invoke_result_t<Function, Agent&>;
		auto& agent = agent_of(window);
		if (agent.view() == &window)
			return function(agent);
		std::default_random_engine rand(0);
		if constexpr (std::is_void_v<Result>) {
			TestOptimizer action{std::forward<Function>(function)};
			agent.optimize(window, action, window_cost(window), rand);
		} else if constexpr (std::is_reference_v<Result>) {
			std::remove_reference_t<Result>* result = nullptr;
			TestOptimizer action{[&](Agent& current) { result = &function(current); }};
			agent.optimize(window, action, window_cost(window), rand);
			return *result;
		} else {
			std::optional<Result> result;
			TestOptimizer action{[&](Agent& current) { result.emplace(function(current)); }};
			agent.optimize(window, action, window_cost(window), rand);
			return std::move(*result);
		}
	}

	template <typename Optimizer, typename Random>
	bool optimize(Window& sub, Optimizer&& optimizer, double cost, Random& rand) {
		return call([&](Agent& agent) { return agent.optimize(sub, std::forward<Optimizer>(optimizer), cost, rand); });
	}
	template <typename Chooser, typename Expander, typename Random>
	std::pair<Window, double> choose_sub_window(Chooser&& chooser, Expander&& expander, std::size_t size, Random& rand) {
		return call([&](Agent& agent) { return agent.choose_sub_window(
		    std::forward<Chooser>(chooser), std::forward<Expander>(expander), size, rand); });
	}
	template <typename Builder> void rebuild_window(Builder&& builder, std::default_random_engine& rand) {
		call([&](Agent& agent) { agent.rebuild_window(std::forward<Builder>(builder), rand); });
	}
	const std::vector<nestopt::TreeNode*>& available_nodes(std::size_t size) {
		return call([&](Agent& agent) -> const auto& { return agent.available_nodes(size); });
	}
	void clear_available_nodes() { call([](Agent& agent) { agent.clear_available_nodes(); }); }
	void update_available_nodes(Window& sub) { call([&](Agent& agent) { agent.update_available_nodes(sub); }); }
	double fix_cost(bool ancestors = false) { return call([&](Agent& agent) { return agent.fix_cost(ancestors); }); }
	void set_leaves(std::vector<nestopt::TreeNode*> leaves) {
		call([&](Agent& agent) { agent.set_leaves(std::move(leaves)); });
	}
	void refresh_nodes() { agent_of(window).refresh_nodes(window); }
	void restore(const typename Window::Backup& saved) { agent_of(window).restore(window, saved); }
	void restore(Window& sub, const typename Window::Backup& saved) {
		auto& agent = agent_of(window);
		agent.restore(sub, saved);
		if (!agent.view())
			call([&](Agent& current) { current.update_available_nodes(sub); });
	}
};

template <typename Lat> WindowOperations<Lat> operations(nestopt::TreeWindow<Lat>& window) {
	return {window};
}

template <typename Lat> void initialize_counts(nestopt::TreeWindow<Lat>& window) {
	operations(window).call([](auto&) {});
}

#endif
