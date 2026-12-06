#include "nestopt/reference_optimizer/annealing.hpp"
#include "nestopt/reference_optimizer/annealing_local.hpp"
#include "nestopt/builders/path.hpp"
#include "tree_test_support.hpp"

#include <iostream>
#include <numeric>
#include <tuple>

namespace ct = nestopt;

namespace {

ct::AnnealingResult run_schedule(ct::Agent<>& agent, ct::TreeWindow<>& window,
    const ct::AnnealingSchedule& schedule, std::default_random_engine& rand, std::size_t steps,
    const std::function<void(const ct::AnnealingProgress&)>& observer = {}, std::optional<double> seconds = {}) {
	ct::AnnealingOptimizer optimizer;
	optimizer.schedule = schedule;
	optimizer.schedule.cooling_factor = steps > 1 && schedule.initial_temperature > 0. ?
	    std::pow(schedule.final_temperature / schedule.initial_temperature, 1. / (steps - 1)) : 1.;
	optimizer.best_policy = ct::AnnealingBestPolicy::restore;
	optimizer.stop = {steps, seconds};
	if (observer)
		optimizer.callbacks.output = [&](const auto& p, const auto&, const auto&) {
			observer(p);
		};
	agent.optimize(window, optimizer, window.window_cost(), rand);
	return optimizer.result;
}

void require(bool condition, const char* message) {
	if (!condition)
		throw std::runtime_error(message);
}

void near_log(double actual, long double physical, const char* message) {
	require(std::abs(ct::cost_domain::to_log(actual) - std::log10(physical)) < 3e-7, message);
}

ct::TensorNetwork make_network(int size) {
	ct::TensorNetwork network;
	network.node_indices.resize(size);
	for (int a = 0; a < size; ++a)
		for (int b = a + 1; b < size; ++b) {
			if (b != a + 1 && (a + b) % 3 != 0)
				continue;
			const int id = network.bond_dimensions.size();
			network.bond_dimensions.push_back(2 + (3 * a + b) % 4);
			network.node_indices[a].push_back(id);
			network.node_indices[b].push_back(id);
		}
	// Parallel and dangling indices must survive every rotation.
	const int parallel = network.bond_dimensions.size();
	network.bond_dimensions.push_back(3);
	network.node_indices[0].push_back(parallel);
	network.node_indices[1].push_back(parallel);
	const int dangling = network.bond_dimensions.size();
	network.bond_dimensions.push_back(7);
	network.node_indices[0].push_back(dangling);
	return network;
}

void build_path(TestTree<ct::TensorNetwork>& tree, int size) {
	std::vector<int> order(size);
	std::iota(order.begin(), order.end(), 0);
	std::default_random_engine rand(1);
	tree.agent.build_tree(ct::NonPreprocess{}, ct::PathBuilder<int>(order), rand);
}

long double dimension_product(const std::vector<int>& indices, const ct::FlatEdges& edges) {
	long double product = 1.;
	for (int index : indices) {
		const long double weight = edges.edge_weight[index];
		product *= ct::cost_domain::is_linear ? weight * weight : std::pow(10.L, weight);
	}
	return product;
}

struct Reference {
	std::vector<int> indices;
	long double cost;
	long double peak;
};

// Independent arithmetic on physical dimensions checks both storage domains.
Reference check_tree(const ct::TreeNode* node, const ct::FlatEdges& edges) {
	if (node->is_leaf())
		return {node->val.flat_inds, 0., dimension_product(node->val.flat_inds, edges)};
	const auto left = check_tree(node->left_child, edges);
	const auto right = check_tree(node->right_child, edges);
	std::vector<int> all, boundary;
	std::set_union(left.indices.begin(), left.indices.end(), right.indices.begin(), right.indices.end(),
	               std::back_inserter(all));
	std::set_symmetric_difference(left.indices.begin(), left.indices.end(), right.indices.begin(), right.indices.end(),
	                              std::back_inserter(boundary));
	const auto local = dimension_product(all, edges);
	const auto weight = dimension_product(boundary, edges);
	const auto cost = left.cost + right.cost + local;
	const auto peak = std::max({left.peak, right.peak, weight});
	require(boundary == node->val.flat_inds, "rotation changed a boundary incorrectly");
	near_log(node->val.this_cost, local, "local contraction cost mismatch");
	near_log(node->val.contraction_cost, cost, "aggregate contraction cost mismatch");
	require(std::abs(ct::cost_domain::weight_score_to_log(node->val.hist_max_weight) - std::log10(peak)) < 3e-7,
	        "aggregate memory mismatch");
	return {boundary, cost, peak};
}

bool same_value(const ct::NodeValue& a, const ct::NodeValue& b) {
	return a.tensor_id == b.tensor_id && a.exact_free == b.exact_free && a.flat_inds == b.flat_inds &&
	       a.this_cost == b.this_cost && a.this_weight == b.this_weight &&
	       a.contraction_cost == b.contraction_cost && a.hist_max_weight == b.hist_max_weight &&
	       a.children_num == b.children_num && a.leaf_num == b.leaf_num;
}

void test_rotation() {
	TestTree<ct::TensorNetwork> tree(make_network(9));
	build_path(tree, 9);
	auto window = tree.global_window();
	// Exercise both orientations of the selected internal edge.
	for (std::size_t i = 0; i < window.internal_nodes->size(); i += 2) {
		auto* node = window.internal_nodes->at(i);
		node->set_children(node->right_child, node->left_child);
	}
	operations(window).fix_cost();
	const auto nodes = *window.internal_nodes;
	const auto leaves = *window.leaves;
	const auto original_path = tree.agent.compact_tree().contractions;
	ct::ThreeSubtreeRotation proposal;
	int valid = 0, invalid = 0;
	for (bool connected : {true, false}) {
		for (auto* lower : nodes) {
			if (lower == window.root)
				continue;
			for (bool side : {true, false}) {
				std::vector<ct::TreeNode> before;
				for (auto* node : nodes)
					before.push_back(*node);
				const bool success = ct::propose_three_subtree_rotation(lower, side, window.flat_edges, connected, proposal);
				for (std::size_t i = 0; i < nodes.size(); ++i)
					require(same_value(nodes[i]->val, before[i].val) && nodes[i]->left_child == before[i].left_child &&
					            nodes[i]->right_child == before[i].right_child && nodes[i]->parent == before[i].parent,
					        "evaluating a proposal must not modify the tree");
				if (!success) {
					++invalid;
					continue;
				}
				++valid;
				const double expected = ct::rotation_cost(proposal, window.root);
				ct::apply_three_subtree_rotation(proposal, window.root);
				tree.validate();
				const auto reference = check_tree(window.root, window.flat_edges);
				near_log(expected, reference.cost, "ancestor-path prediction mismatch");
				require(tree.agent.compact_tree().contractions != original_path, "rotation must change topology");
				require(ct::propose_three_subtree_rotation(lower, side, window.flat_edges, connected, proposal),
				        "NNI reverse proposal is missing");
				ct::apply_three_subtree_rotation(proposal, window.root);
				require(tree.agent.compact_tree().contractions == original_path, "NNI is not reversible");
				require(nodes == *window.internal_nodes && leaves == *window.leaves && window.root == tree.tree,
				        "NNI replaced window nodes");
				check_tree(window.root, window.flat_edges);
			}
		}
	}
	require(valid > 0 && invalid > 0, "rotation test must include valid and disconnected proposals");
}

void test_local_rotation_kernel() {
	int valid = 0, invalid = 0, uphill = 0, rejected = 0;
	for (auto energy : {ct::RotationEnergy::local, ct::RotationEnergy::global})
	for (auto costs : {ct::RotationCostUpdate::deferred, ct::RotationCostUpdate::eager})
	for (std::size_t index = 0; index < 7; ++index)
		for (bool side : {false, true})
			for (double allowance : {0., 0.01, 0.3, 10.}) {
				TestTree<ct::TensorNetwork> tree(make_network(9));
				build_path(tree, 9);
				auto window = tree.global_window();
				auto* lower = window.internal_nodes->at(index);
				if (lower == window.root) continue;
				ct::ThreeSubtreeRotation expected_proposal;
				const bool possible = ct::propose_three_subtree_rotation(
				    lower, side, window.flat_edges, true, expected_proposal);
				const auto initial_path = tree.agent.compact_tree().contractions;
				bool expected_uphill = false, expected_accept = false;
				if (possible) {
					const double before = energy == ct::RotationEnergy::global ? window.root->val.contraction_cost :
					    ct::cost_domain::combine_cost(lower->val.this_cost, expected_proposal.upper->val.this_cost);
					const double after = energy == ct::RotationEnergy::global ? ct::rotation_cost(expected_proposal, window.root) :
					    ct::cost_domain::combine_cost(expected_proposal.lower_value.this_cost, expected_proposal.upper_value.this_cost);
					expected_uphill = after > before;
					expected_accept = !expected_uphill ||
					    ct::cost_domain::to_log(after) - ct::cost_domain::to_log(before) < allowance;
				}
				const auto result = energy == ct::RotationEnergy::local
				    ? ct::attempt_rotation3_local(lower, side, window.flat_edges, true, allowance, costs, window.root)
				    : ct::attempt_rotation3(lower, side, window.flat_edges, true, allowance, costs, window.root);
				if (costs == ct::RotationCostUpdate::eager) check_tree(window.root, window.flat_edges);
				require(result.proposed == possible && result.accepted == expected_accept &&
				            result.uphill == (possible && expected_uphill),
				        "bond-weight shortcut changed the local rotation decision");
				valid += possible;
				invalid += !possible;
				uphill += possible && expected_uphill;
				rejected += possible && !expected_accept;
				if (result.accepted) {
					require(lower->val.leaf_num == expected_proposal.lower_value.leaf_num &&
					            expected_proposal.upper->val.leaf_num == expected_proposal.upper_value.leaf_num,
					        "accepted shortcut changed frontier counts");
					operations(window).fix_cost();
					const auto same_result = [](const ct::NodeValue& actual, const ct::NodeValue& expected) {
						return actual.tensor_id == expected.tensor_id && actual.exact_free == expected.exact_free &&
						       actual.flat_inds == expected.flat_inds && actual.children_num == expected.children_num &&
						       std::abs(ct::cost_domain::weight_score_to_log(actual.this_weight) -
						                ct::cost_domain::weight_score_to_log(expected.this_weight)) < 1e-10 &&
						       std::abs(ct::cost_domain::to_log(actual.this_cost) -
						                ct::cost_domain::to_log(expected.this_cost)) < 1e-10 &&
						       std::abs(ct::cost_domain::to_log(actual.contraction_cost) -
						                ct::cost_domain::to_log(expected.contraction_cost)) < 1e-10 &&
						       std::abs(ct::cost_domain::weight_score_to_log(actual.hist_max_weight) -
						                ct::cost_domain::weight_score_to_log(expected.hist_max_weight)) < 1e-10;
					};
					require(same_result(lower->val, expected_proposal.lower_value) &&
					            same_result(expected_proposal.upper->val, expected_proposal.upper_value),
					        "accepted shortcut did not construct the expected node values");
					check_tree(window.root, window.flat_edges);
					require(tree.agent.compact_tree().contractions != initial_path,
					        "accepted shortcut left the tree unchanged");
				} else {
					require(tree.agent.compact_tree().contractions == initial_path,
					        "rejected shortcut changed the tree");
				}
			}
	require(valid > 0 && invalid > 0 && uphill > 0 && rejected > 0,
	        "local shortcut test missed a proposal class");
}

void test_fast_local_cooling() {
	TestTree<ct::TensorNetwork> fast(make_network(9)), reference(make_network(9));
	build_path(fast, 9);
	build_path(reference, 9);
	auto fast_window = fast.global_window(), reference_window = reference.global_window();
	ct::AnnealingOptimizer sa;
	sa.schedule = {0.5, 0.05, true, ct::RotationEnergy::local, 0.98};
	sa.stop.max_steps = 500;
	std::default_random_engine fast_rng(45), reference_rng(45);
	fast.agent.optimize(fast_window, sa, fast_window.window_cost(), fast_rng);

	std::vector<ct::TreeNode*> candidates;
	for (auto* node : *reference_window.internal_nodes)
		if (node != reference_window.root) candidates.push_back(node);
	std::uniform_int_distribution<std::size_t> choose(0, candidates.size() - 1);
	std::uniform_real_distribution<double> uniform(0., 1.);
	std::bernoulli_distribution side(0.5);
	ct::Rotation3Stats expected;
	double temperature = sa.schedule.initial_temperature;
	for (std::size_t step = 0; step < *sa.stop.max_steps; ++step) {
		++expected.attempted;
		const double u = uniform(reference_rng);
		const double allowance = u == 0. ? std::numeric_limits<double>::max() : -temperature * std::log(u);
		auto* lower = candidates[choose(reference_rng)];
		const auto update = ct::attempt_rotation3_local(
		    lower, side(reference_rng), reference_window.flat_edges, true, allowance,
		    ct::RotationCostUpdate::deferred, reference_window.root);
		expected.proposed += update.proposed;
		expected.accepted += update.accepted;
		expected.uphill_accepted += update.accepted && update.uphill;
		temperature = std::max(sa.schedule.final_temperature, temperature * sa.schedule.cooling_factor);
		if (temperature <= sa.schedule.final_temperature * (1. + 1e-12))
			temperature = sa.schedule.final_temperature;
	}
	operations(reference_window).fix_cost();
	require(expected.accepted > 0 && expected.uphill_accepted > 0 && temperature == sa.schedule.final_temperature,
	        "cooling test did not exercise the annealing schedule");
	require(fast_rng == reference_rng && fast.agent.compact_tree().contractions == reference.agent.compact_tree().contractions &&
	            sa.result.stats.attempted == expected.attempted && sa.result.stats.proposed == expected.proposed &&
	            sa.result.stats.accepted == expected.accepted && sa.result.stats.uphill_accepted == expected.uphill_accepted &&
	            sa.result.final_cost == reference.agent.tree_cost(),
	        "fast local cooling differs from the same per-attempt schedule");
	check_tree(fast_window.root, fast_window.flat_edges);
}

void test_metropolis() {
	const double current = ct::cost_domain::cost_from_log(10.);
	const double proposed = ct::cost_domain::cost_from_log(11.);
	require(ct::metropolis_probability(proposed, current, 0.) == 1., "downhill move must be accepted");
	require(ct::metropolis_probability(current, current, 0.1) == 1., "equal-cost move must be accepted");
	require(ct::metropolis_probability(current, proposed, 0.) == 0., "zero-temperature uphill move");
	require(std::abs(ct::metropolis_probability(current, proposed, 0.5) - std::exp(-2.)) < 1e-12,
	        "Metropolis must use the log10 total-cost difference");
	for (const double temperature : {0., 0.2, 1.})
		for (const double draw : {0.01, 0.3, 0.9})
			for (const double delta : {0.02, 0.1, 0.8}) {
				const double candidate = ct::cost_domain::cost_from_log(10. + delta);
				const double allowance = temperature == 0. ? 0. : -temperature * std::log(draw);
				const bool threshold_accepts = ct::cost_domain::log_delta(current, candidate) < allowance;
				const bool metropolis_accepts = draw < ct::metropolis_probability(current, candidate, temperature);
				require(threshold_accepts == metropolis_accepts, "precomputed SA threshold changed acceptance");
			}
}

void test_fixed_temperature() {
	using Row = std::tuple<bool, bool, double>;
	std::vector<Row> first_trace;
	std::vector<std::pair<int, int>> first_path;
	for (int repeat = 0; repeat < 2; ++repeat) {
		TestTree<ct::TensorNetwork> tree(make_network(7));
		build_path(tree, 7);
		auto window = tree.global_window();
		ct::AnnealingOptimizer sa;
		sa.schedule.initial_temperature = sa.schedule.final_temperature = 1000.;
		sa.stop.max_steps = 500;
		std::vector<Row> trace;
		double best = tree.agent.tree_cost();
		sa.callbacks.output = [&](const ct::AnnealingProgress& update, const auto&, const auto&) {
			if (update.event == ct::OptimizerEvent::finish) return;
			require(update.temperature == 1000., "single-temperature SA cooled internally");
			require(update.step == trace.size(), "incorrect fixed-temperature update count");
			require(update.current_cost == tree.agent.tree_cost(), "observer sees stale aggregate cost");
			best = std::min(best, update.current_cost);
			trace.emplace_back(update.proposed, update.accepted, update.current_cost);
			check_tree(window.root, window.flat_edges);
		};
		std::default_random_engine rand(45);
		tree.agent.optimize(window, sa, window.window_cost(), rand);
		require(sa.result.stats.attempted == 500 && trace.size() == 501, "SA did not run the requested attempts");
		require(sa.result.stats.uphill_accepted > 0, "high-temperature test must accept uphill moves");
		require(sa.result.final_cost == tree.agent.tree_cost() && best < sa.result.final_cost,
		        "fixed-temperature SA must continue from its last state, not restore its best");
		tree.validate();
		if (repeat == 0) {
			first_trace = trace;
			first_path = tree.agent.compact_tree().contractions;
		} else {
			require(trace == first_trace && first_path == tree.agent.compact_tree().contractions,
			        "fixed seeds do not reproduce SA");
		}
	}
}

// Independently reconstruct proposals while consuming the local sampler's RNG sequence.
ct::Rotation3Update reference_attempt(ct::TreeWindow<>& window, std::default_random_engine& rand,
                                     double temperature, ct::ThreeSubtreeRotation& proposal, ct::Rotation3Stats& stats,
                                     ct::RotationEnergy energy = ct::RotationEnergy::local) {
	std::vector<ct::TreeNode*> candidates;
	for (auto* node : *window.internal_nodes) if (node != window.root) candidates.push_back(node);
	const double u = std::uniform_real_distribution<double>(0., 1.)(rand);
	const double allowance = temperature == 0. ? 0. :
	    u == 0. ? std::numeric_limits<double>::max() : -temperature * std::log(u);
	auto* lower = candidates[std::uniform_int_distribution<std::size_t>(0, candidates.size() - 1)(rand)];
	const bool side = std::bernoulli_distribution(0.5)(rand);
	const double current = window.root->val.contraction_cost;
	ct::Rotation3Update update{++stats.attempted, temperature, false, false, current};
	if (!ct::propose_three_subtree_rotation(lower, side, window.flat_edges, true, proposal)) return update;
	update.proposed = true;
	++stats.proposed;
	const double before = energy == ct::RotationEnergy::global ? current :
	    ct::cost_domain::combine_cost(lower->val.this_cost, lower->parent->val.this_cost);
	const double after = energy == ct::RotationEnergy::global ? ct::rotation_cost(proposal, window.root) :
	    ct::cost_domain::combine_cost(proposal.lower_value.this_cost, proposal.upper_value.this_cost);
	const bool uphill = after > before;
	if (uphill && ct::cost_domain::to_log(after) - ct::cost_domain::to_log(before) >= allowance) return update;
	ct::apply_three_subtree_rotation(proposal, window.root);
	update.accepted = true;
	++stats.accepted;
	stats.uphill_accepted += uphill;
	update.current_cost = window.root->val.contraction_cost;
	return update;
}

void test_deferred_local_costs() {
	constexpr std::size_t steps = 1000;
	TestTree<ct::TensorNetwork> eager(make_network(9));
	build_path(eager, 9);
	auto ew = eager.global_window();
	std::default_random_engine eager_rng(45);
	ct::Rotation3Stats stats;
	ct::ThreeSubtreeRotation proposal;
	std::vector<ct::Rotation3Update> trace;
	TestOptimizer reference{[&](auto& agent) {
		agent.fix_cost(true);
		for (std::size_t i = 0; i < steps; ++i) {
			auto update = reference_attempt(*agent.view(), eager_rng, 1., proposal, stats);
			trace.push_back(update);
		}
	}};
	eager.agent.optimize(ew, reference, ew.window_cost(), eager_rng);
	require(stats.accepted > 0 && stats.accepted < stats.proposed, "deferred test needs accepted and rejected moves");
	std::vector<std::pair<int, int>> fast_path;
	std::default_random_engine fast_rng;
	ct::Rotation3Stats fast_stats;
	for (int mode = 0; mode < 4; ++mode) {
		TestTree<ct::TensorNetwork> tree(make_network(9));
		build_path(tree, 9);
		auto window = tree.global_window();
		ct::AnnealingOptimizer sa;
		sa.schedule.initial_temperature = sa.schedule.final_temperature = 1.;
		sa.schedule.energy = ct::RotationEnergy::local;
		sa.stop.max_steps = steps;
		std::size_t outputs = 0, saves = 0;
		auto check = [&](const ct::AnnealingProgress& p) {
			check_tree(window.root, window.flat_edges);
			require(p.current_cost == tree.agent.tree_cost(), "deferred callback sees stale current cost");
			require(sa.result.final_cost == p.current_cost, "deferred callback sees stale final cost");
			if (p.event == ct::OptimizerEvent::update) {
				const auto& expected = trace.at(p.step - 1);
				require(p.proposed == expected.proposed && p.accepted == expected.accepted &&
				            std::abs(ct::cost_domain::to_log(p.current_cost) - ct::cost_domain::to_log(expected.current_cost)) < 1e-12,
				        "deferred callback changed the current cost");
			}
		};
		if (mode == 1 || mode == 3)
			sa.callbacks.output = [&](const auto& p, const auto&, const auto&) { ++outputs; check(p); };
		if (mode == 2 || mode == 3)
			sa.callbacks.save = [&](const auto& p, const auto&, const auto&) { ++saves; check(p); };
		if (mode == 3)
			sa.callbacks.output_interval_s = sa.callbacks.save_interval_s = 3600.;
		std::default_random_engine rand(45);
		tree.agent.optimize(window, sa, window.window_cost(), rand);
		tree.validate();
		check_tree(window.root, window.flat_edges);
		require(sa.result.final_cost == tree.agent.tree_cost() && sa.result.stats.attempted == steps &&
		            sa.result.stats.accepted <= sa.result.stats.proposed &&
		            sa.result.stats.proposed <= sa.result.stats.attempted &&
		            sa.result.stats.uphill_accepted <= sa.result.stats.accepted,
		        "SA left stale final costs or invalid attempt statistics");
		if (mode == 0) {
			fast_path = tree.agent.compact_tree().contractions;
			fast_rng = rand;
			fast_stats = sa.result.stats;
		} else {
			require(tree.agent.compact_tree().contractions == eager.agent.compact_tree().contractions,
			        "deferred callback path changed the terminal tree");
			require(rand == eager_rng, "deferred callback path changed RNG consumption");
			require(sa.result.stats.proposed == stats.proposed && sa.result.stats.accepted == stats.accepted,
			        "deferred callback path changed proposal or acceptance counts");
			require(sa.result.stats.uphill_accepted == fast_stats.uphill_accepted,
			        "callbacks changed the local kernel's uphill classification");
		}
		require(outputs == (mode == 1 ? steps + 2 : mode == 3 ? 2 : 0) &&
		            saves == (mode == 2 ? steps + 2 : mode == 3 ? 2 : 0), "callback timing changed");
	}
	TestTree<ct::TensorNetwork> replay(make_network(9));
	build_path(replay, 9);
	auto replay_window = replay.global_window();
	ct::AnnealingOptimizer replay_sa;
	replay_sa.schedule.initial_temperature = replay_sa.schedule.final_temperature = 1.;
	replay_sa.schedule.energy = ct::RotationEnergy::local;
	replay_sa.stop.max_steps = steps;
	std::default_random_engine replay_rng(45);
	replay.agent.optimize(replay_window, replay_sa, replay_window.window_cost(), replay_rng);
	require(replay.agent.compact_tree().contractions == fast_path && replay_rng == fast_rng &&
	            replay_sa.result.stats.proposed == fast_stats.proposed &&
	            replay_sa.result.stats.accepted == fast_stats.accepted &&
	            replay_sa.result.stats.uphill_accepted == fast_stats.uphill_accepted,
	        "fast SA path is not reproducible");
}

void test_schedule() {
	TestTree<ct::TensorNetwork> tree(make_network(7));
	build_path(tree, 7);
	auto window = tree.global_window();
	ct::AnnealingSchedule schedule{1., 0.001};
	constexpr std::size_t steps = 257;
	std::default_random_engine rand(17);
	double best = tree.agent.tree_cost();
	auto best_path = tree.agent.compact_tree().contractions;
	std::size_t starts = 0, attempts = 0, finishes = 0, best_step = 0;
	const auto result = run_schedule(tree.agent, window, schedule, rand, steps, [&](const auto& p) {
		if (p.event == ct::OptimizerEvent::start) {
			++starts;
			require(p.step == 0 && p.temperature == 1., "wrong initial state");
		} else if (p.event == ct::OptimizerEvent::finish) {
			++finishes;
			require(p.step == steps && p.temperature == 0.001 && p.current_cost == best &&
			        tree.agent.compact_tree().contractions == best_path, "finish did not report the restored best");
		} else {
			require(p.step == ++attempts, "rotation attempts skipped a step");
			const double expected = std::pow(0.001, double(p.step - 1) / (steps - 1));
			require(std::abs(p.temperature - expected) < 1e-12, "temperature did not follow the attempt count");
			if (p.step == 1 || p.step == steps)
				require(p.temperature == (p.step == 1 ? 1. : 0.001), "temperature endpoint was not exact");
			if (p.current_cost < best) {
				best = p.current_cost;
				best_path = tree.agent.compact_tree().contractions;
				best_step = p.step;
			}
		}
		require(p.best_cost == best && tree.agent.tree_cost() == p.current_cost, "callback saw an incorrect cost");
	});
	require(starts == 1 && finishes == 1 && attempts == steps && result.stats.attempted == steps &&
	        result.stats.proposed < steps && result.stats.accepted < result.stats.proposed,
	        "invalid and rejected attempts must both advance the schedule");
	require(result.best_step == best_step && result.best_cost == best && tree.agent.tree_cost() == best,
	        "schedule failed to restore its historical best");
	check_tree(window.root, window.flat_edges);

	run_schedule(tree.agent, window, schedule, rand, 1, [&](const auto& p) {
		require(p.temperature == schedule.initial_temperature, "a one-attempt schedule must use the initial temperature");
	});
	schedule.final_temperature = schedule.initial_temperature;
	run_schedule(tree.agent, window, schedule, rand, 7, [&](const auto& p) {
		require(p.temperature == schedule.initial_temperature, "equal endpoints must give a constant temperature");
	});
	const auto saved_path = tree.agent.compact_tree().contractions;
	const auto saved_rand = rand;
	const auto unchanged = run_schedule(tree.agent, window, schedule, rand, steps, {}, 0.);
	require(unchanged.stats.attempted == 0 && rand == saved_rand &&
	        tree.agent.compact_tree().contractions == saved_path, "expired time guard changed the tree or RNG");

	ct::AnnealingOptimizer sparse;
	sparse.schedule = {1., 0.001, true, ct::RotationEnergy::local, std::pow(0.001, 1. / (steps - 1))};
	sparse.stop.max_steps = steps;
	sparse.output_interval_steps = 100000;
	std::size_t endpoints = 0;
	sparse.callbacks.output = [&](const auto& p, const auto&, const auto&) {
		++endpoints;
		require((p.event == ct::OptimizerEvent::start && p.temperature == 1.) ||
		        (p.event == ct::OptimizerEvent::finish && p.step == steps && p.temperature == 0.001),
		        "sparse output must report the actual final-attempt temperature");
	};
	tree.agent.optimize(window, sparse, window.window_cost(), rand);
	require(endpoints == 2, "sparse output should only report the endpoints of a short run");
}

void test_local_time_budget() {
	for (bool timed_only : {false, true}) {
		TestTree<ct::TensorNetwork> tree(make_network(9));
		build_path(tree, 9);
		auto window = tree.global_window();
		ct::AnnealingOptimizer sa;
		sa.schedule = {0.5, 0.05, true, ct::RotationEnergy::local, 0.999};
		sa.stop = timed_only ? ct::StopCondition{{}, 0.01} : ct::StopCondition{1057, 60.};
		sa.best_policy = ct::AnnealingBestPolicy::track;
		std::size_t updates = 0, saves = 0;
		double observed_best = tree.agent.tree_cost();
		sa.callbacks.output = [&](const auto& p, const auto&, const auto&) {
			check_tree(window.root, window.flat_edges);
			observed_best = std::min(observed_best, p.current_cost);
			require(p.best_cost == observed_best, "timed local SA did not track the per-attempt best");
			if (p.event == ct::OptimizerEvent::update) ++updates;
		};
		sa.callbacks.save_interval_s = 1e-12;
		sa.callbacks.save = [&](const auto& p, const auto&, const auto&) {
			check_tree(window.root, window.flat_edges);
			if (p.event == ct::OptimizerEvent::update) {
				++saves;
				require(p.step % 1000 == 0, "timed saving checked the clock between polling points");
			}
		};
		std::default_random_engine random(43);
		tree.agent.optimize(window, sa, window.window_cost(), random);
		require(updates == sa.result.stats.attempted && saves > 0, "timed local SA lost observations");
		if (timed_only)
			require(updates > 0 && updates % 1000 == 0, "time-only SA did not stop at a polling boundary");
		else
			require(updates == 1057, "step cap was rounded to a clock polling boundary");
		tree.agent.restore(window, sa.best_tree());
		check_tree(window.root, window.flat_edges);
		require(tree.agent.tree_cost() == observed_best, "timed SA best snapshot has stale costs");
	}
}

void test_callback_polling_with_step_gate() {
	TestTree<ct::TensorNetwork> tree(make_network(9));
	build_path(tree, 9);
	auto window = tree.global_window();
	ct::AnnealingOptimizer sa;
	sa.schedule = {1., 1., true, ct::RotationEnergy::local, 1.};
	sa.stop.max_steps = 3507;
	sa.output_interval_steps = 1503;
	sa.callbacks.output_interval_s = sa.callbacks.save_interval_s = 1e-12;
	std::vector<std::size_t> outputs, saves;
	sa.callbacks.output = [&](const auto& p, const auto&, const auto&) {
		check_tree(window.root, window.flat_edges);
		if (p.event == ct::OptimizerEvent::update) outputs.push_back(p.step);
	};
	sa.callbacks.save = [&](const auto& p, const auto&, const auto&) {
		check_tree(window.root, window.flat_edges);
		if (p.event == ct::OptimizerEvent::update) saves.push_back(p.step);
	};
	std::default_random_engine rand(45);
	tree.agent.optimize(window, sa, window.window_cost(), rand);
	require(outputs == std::vector<std::size_t>{1503, 3006}, "step gate lost timed polling between outputs");
	require(saves == std::vector<std::size_t>{1000, 2000, 3000}, "timed saves ran outside polling points");
}

void test_small_exact_result() {
	ct::TensorNetwork network;
	network.bond_dimensions = {2, 16};
	network.node_indices = {{0}, {0, 1}, {1}};
	TestTree<ct::TensorNetwork> tree(network);
	build_path(tree, 3);
	auto window = tree.global_window();
	ct::AnnealingOptimizer sa;
	sa.schedule.initial_temperature = sa.schedule.final_temperature = 0.;
	sa.stop.max_steps = 200;
	std::default_random_engine rand(8);
	tree.agent.optimize(window, sa, window.window_cost(), rand);
	// The three trees cost 48, 34 and 64 (the last one uses an outer product).
	near_log(sa.result.final_cost, 34.L, "three-tensor SA did not reach the known optimum");
	require(sa.result.stats.uphill_accepted == 0 && sa.result.stats.proposed < sa.result.stats.attempted,
	        "zero-temperature or connectivity restriction failed");
}

void test_warmup_and_energy() {
	constexpr std::size_t hot = 64, cooling = 256, hold = 32;
	std::vector<std::vector<double>> traces;
	for (auto energy : {ct::RotationEnergy::global, ct::RotationEnergy::local}) {
		TestTree<ct::TensorNetwork> fixed(make_network(9)), annealed(make_network(9));
		build_path(fixed, 9);
		build_path(annealed, 9);
		auto fw = fixed.global_window(), aw = annealed.global_window();
		std::default_random_engine fixed_rng(52), annealing_rng(52);
		const double factor = std::pow(0.05, 1. / cooling);
		std::vector<double> temperatures(hot, 0.2);
		for (std::size_t j = 1; j <= cooling; ++j)
			temperatures.push_back(0.2 * std::pow(0.05, double(j) / cooling));
		temperatures.insert(temperatures.end(), hold, 0.01);
		ct::Rotation3Stats expected_stats;
		ct::ThreeSubtreeRotation proposal;
		TestOptimizer reference{[&](auto& agent) {
			for (double temperature : temperatures)
				reference_attempt(*agent.view(), fixed_rng, temperature, proposal, expected_stats, energy);
		}};
		fixed.agent.optimize(fw, reference, fw.window_cost(), fixed_rng);
		auto& trace = traces.emplace_back();
		std::size_t completed = 0;
		ct::Rotation3Stats stats;
		for (int phase = 0; phase < 3; ++phase) {
			ct::AnnealingOptimizer sa;
			sa.schedule = phase == 0 ? ct::AnnealingSchedule{0.2, 0.2, true, energy, 1.} :
			    phase == 1 ? ct::AnnealingSchedule{0.2 * factor, 0.01, true, energy, factor} :
			                 ct::AnnealingSchedule{0.01, 0.01, true, energy, 1.};
			sa.stop.max_steps = phase == 0 ? hot : phase == 1 ? cooling : hold;
			sa.best_policy = ct::AnnealingBestPolicy::track;
			double best = annealed.agent.tree_cost();
			sa.callbacks.output = [&](const auto& p, const auto&, const auto&) {
				if (p.event != ct::OptimizerEvent::update) return;
				require(std::abs(p.temperature - temperatures.at(completed + p.step - 1)) < 1e-12,
				        "incorrect warmup, cooling or final-temperature hold");
				trace.push_back(p.current_cost);
				best = std::min(best, p.current_cost);
				require(p.best_cost == best, "reported best is not the whole-window cost");
			};
			annealed.agent.optimize(aw, sa, aw.window_cost(), annealing_rng);
			completed += sa.result.stats.attempted;
			stats += sa.result.stats;
		}
		require(completed == temperatures.size() && trace.size() == completed &&
		            stats.accepted == expected_stats.accepted && stats.proposed == expected_stats.proposed &&
		            fixed_rng == annealing_rng &&
		            annealed.agent.compact_tree().contractions == fixed.agent.compact_tree().contractions,
		        "three phases did not continue the same Markov chain");
	}
	require(traces[0] != traces[1], "changing the acceptance energy did not affect the chain");
}

void test_best_policies_and_callbacks() {
	std::vector<std::pair<int, int>> terminal, best_path;
	std::default_random_engine final_rng;
	double best_cost = 0.;
	for (auto policy : {ct::AnnealingBestPolicy::none, ct::AnnealingBestPolicy::track, ct::AnnealingBestPolicy::restore}) {
		TestTree<ct::TensorNetwork> tree(make_network(9));
		build_path(tree, 9);
		auto window = tree.global_window();
		ct::AnnealingOptimizer sa;
		sa.schedule = {1., 0.25, true, ct::RotationEnergy::local, 0.5};
		sa.stop.max_steps = 103;
		sa.best_policy = policy;
		sa.output_interval_steps = 10;
		sa.save_interval_steps = 25;
		std::size_t outputs = 0, saves = 0;
		sa.callbacks.output = [&](const auto& p, const auto&, const auto&) {
			++outputs;
			require(p.temperature == (p.step ? 0.25 : 1.), "cooling did not clamp at the final temperature");
			require(p.event != ct::OptimizerEvent::update || p.step % 10 == 0, "output step gate ignored");
			check_tree(window.root, window.flat_edges);
		};
		sa.callbacks.save = [&](const auto& p, const auto&, const auto&) {
			++saves;
			require(p.event != ct::OptimizerEvent::update || p.step % 25 == 0, "save step gate ignored");
			check_tree(window.root, window.flat_edges);
		};
		std::default_random_engine rand(45);
		tree.agent.optimize(window, sa, window.window_cost(), rand);
		require(outputs == 12 && saves == 6, "step gates must also report start and finish");
		if (policy == ct::AnnealingBestPolicy::none) {
			terminal = tree.agent.compact_tree().contractions;
			final_rng = rand;
			bool threw = false;
			try { (void)sa.best_tree(); } catch (const std::logic_error&) { threw = true; }
			require(threw, "untracked SA exposed a best tree");
		} else {
			require(rand == final_rng, "best tracking changed RNG consumption");
			if (policy == ct::AnnealingBestPolicy::track) {
				require(tree.agent.compact_tree().contractions == terminal, "tracking restored best between stages");
				best_cost = sa.result.best_cost;
				tree.agent.restore(window, sa.best_tree());
				best_path = tree.agent.compact_tree().contractions;
			} else {
				require(tree.agent.compact_tree().contractions == best_path && sa.result.final_cost == best_cost,
				        "restore did not select the tracked best");
			}
		}
	}
}

void test_annealing_local(bool with_cooling = false) {
	ct::AnnealingLocalOptimizer optimizer;
	require(optimizer.sa.schedule.initial_temperature == 1. && optimizer.sa.schedule.final_temperature == 1. &&
	            optimizer.sa.schedule.energy == ct::RotationEnergy::local && optimizer.sa.stop.max_steps == 1000000 &&
	            !optimizer.sa.stop.time_limit_s && optimizer.sa.best_policy == ct::AnnealingBestPolicy::none &&
	            !optimizer.sa.callbacks.output && !optimizer.sa.callbacks.save && !optimizer.cooling && optimizer.lo.size == 12 &&
	            optimizer.lo.stop.max_steps == 1000 && !optimizer.lo.stop.time_limit_s &&
	            optimizer.lo.exact.randomness == 0.01, "SA + LO defaults changed");
	if (with_cooling) {
		optimizer.sa.stop.max_steps = 100;
		auto& cooling = optimizer.cooling.emplace();
		cooling.stop = optimizer.sa.stop;
		cooling.schedule = {1., 0.05, true, ct::RotationEnergy::local, std::exp(std::log(0.05) / 99.)};
	}
	TestTree<ct::TensorNetwork> manual(make_network(9)), combined(make_network(9));
	build_path(manual, 9);
	build_path(combined, 9);
	auto mw = manual.global_window(), cw = combined.global_window();
	std::default_random_engine manual_rng(45), combined_rng(45);
	auto sa = optimizer.sa;
	auto lo = optimizer.lo;
	const bool sa_changed = manual.agent.optimize(mw, sa, mw.window_cost(), manual_rng);
	bool cooled = false;
	if (auto cooling = optimizer.cooling)
		cooled = manual.agent.optimize(mw, *cooling, mw.window_cost(), manual_rng);
	const auto terminal = manual.agent.compact_tree().contractions;
	const bool lo_changed = manual.agent.optimize(mw, lo, mw.window_cost(), manual_rng);
	optimizer.identifier = {{2, 3}};
	std::size_t starts = 0;
	optimizer.lo.callbacks.output_interval_s = 3600.;
	optimizer.lo.callbacks.output = [&](const auto& p, const auto& current, const auto& id) {
		require(id == optimizer.identifier, "SA + LO lost its invocation identifier");
		if (p.event == ct::OptimizerEvent::start) {
			++starts;
			require(current.compact_tree().contractions == terminal, "LO did not start from the SA terminal tree");
		}
		check_tree(cw.root, cw.flat_edges);
	};
	const bool changed = combined.agent.optimize(cw, optimizer, cw.window_cost(), combined_rng);
	if (with_cooling)
		require(optimizer.cooling->result.stats.attempted == 100 && optimizer.cooling->identifier == optimizer.identifier &&
		            optimizer.cooling->result.initial_cost == optimizer.sa.result.final_cost, "cooling did not continue warmup");
	require(starts == 1 && optimizer.sa.result.stats.attempted == *optimizer.sa.stop.max_steps && optimizer.lo.steps_run == 1000 &&
	            changed == (sa_changed || cooled || lo_changed) && combined_rng == manual_rng &&
	            combined.agent.compact_tree().contractions == manual.agent.compact_tree().contractions,
	        "SA + LO differs from running its stages explicitly");
	bool threw = false;
	try { (void)optimizer.sa.best_tree(); } catch (const std::logic_error&) { threw = true; }
	require(threw, "SA + LO retained an SA best backup");
	combined.validate();
	check_tree(cw.root, cw.flat_edges);
}

void test_mixed_connected_sa() {
	for (auto energy : {ct::RotationEnergy::local, ct::RotationEnergy::global})
		for (bool observe : {false, true}) {
			TestTree<ct::TensorNetwork> mixed(make_network(9)), reference(make_network(9));
			build_path(mixed, 9);
			build_path(reference, 9);
			reference.agent.set_require_connected_output(false);
			auto mw = mixed.global_window(), rw = reference.global_window();
			std::default_random_engine random(45), reference_random(45);
			bool saw_outer_product = false;
			for (int phase = 0; phase < 3; ++phase) {
				ct::AnnealingOptimizer sa, raw;
				sa.schedule = raw.schedule = {1000., 1000., false, energy, 1.};
				sa.stop.max_steps = raw.stop.max_steps = 200;
				std::vector<double> costs;
				if (observe) {
					raw.callbacks.output = [&](const auto& p, const auto&, const auto&) {
						if (p.event == ct::OptimizerEvent::update) costs.push_back(p.current_cost);
					};
					sa.callbacks.output = [&](const auto& p, const auto& agent, const auto&) {
						if (p.event == ct::OptimizerEvent::update) {
							require(p.current_cost == costs.at(p.step - 1), "mixed SA still filters rotations inside its window");
							for (auto* node : *mw.internal_nodes) {
								saw_outer_product |= !ct::share_index(node->left_child->val, node->right_child->val, mw.flat_edges);
								require(agent.is_connected(node) == ct::connected_tensor_subnetwork(node, mw.flat_edges),
								        "SA callback saw stale connectivity");
							}
						} else if (p.event == ct::OptimizerEvent::finish) {
							require(mixed.is_component_separated() && p.current_cost == mixed.agent.tree_cost(),
							        "finish callback precedes connected reordering");
						}
					};
				}
				reference.agent.optimize(rw, raw, rw.window_cost(), reference_random);
				mixed.agent.optimize(mw, sa, mw.window_cost(), random);
				require(random == reference_random && sa.result.stats.proposed == raw.result.stats.proposed &&
				            sa.result.stats.accepted == raw.result.stats.accepted, "mixed SA changed the unconstrained search");
				TestOptimizer repair{[](auto& agent) { agent.reorder_connected(); agent.fix_cost(true); }};
				reference.agent.optimize(rw, repair, rw.window_cost(), reference_random);
				require(mixed.is_component_separated() && mixed.agent.compact_tree().contractions == reference.agent.compact_tree().contractions &&
				            sa.result.final_cost == reference.agent.tree_cost(), "SA did not return the reordered terminal tree");
				check_tree(mw.root, mw.flat_edges);
			}
			if (observe) require(saw_outer_product, "mixed SA test never created an internal outer product");
		}
	for (auto policy : {ct::AnnealingBestPolicy::track, ct::AnnealingBestPolicy::restore}) {
		TestTree<ct::TensorNetwork> tree(make_network(9));
		build_path(tree, 9);
		auto window = tree.global_window();
		ct::AnnealingOptimizer sa;
		sa.schedule = {1000., 1000., false, ct::RotationEnergy::local, 1.};
		sa.best_policy = policy;
		sa.stop.max_steps = 200;
		std::default_random_engine random(45);
		for (int phase = 0; phase < 3; ++phase) {
			tree.agent.optimize(window, sa, window.window_cost(), random);
			require(tree.is_component_separated() && sa.result.final_cost == tree.agent.tree_cost(),
			        "best policy returned an unnormalized terminal state");
			const auto terminal = tree.agent.back_up(window);
			tree.agent.restore(window, sa.best_tree());
			require(tree.is_component_separated() && sa.result.best_cost == tree.agent.tree_cost(),
			        "exported best tree is not connected or has a stale cost");
			tree.agent.restore(window, terminal);
		}
	}
}

void test_mixed_local_optimizers() {
	TestTree<ct::TensorNetwork> mixed(make_network(9)), reference(make_network(9));
	build_path(mixed, 9);
	build_path(reference, 9);
	reference.agent.set_require_connected_output(false);
	auto mw = mixed.global_window(), rw = reference.global_window();
	ct::LocalOptimizer lo, raw;
	lo.exact.connected = raw.exact.connected = false;
	lo.size = raw.size = 4;
	lo.stop.max_steps = raw.stop.max_steps = 30;
	lo.callbacks.output = [&](const auto& p, const auto& agent, const auto&) {
		if (p.event == ct::OptimizerEvent::finish)
			require(agent.require_connected_output() && mixed.is_component_separated(),
			        "Local finish precedes restoring the search mode and connected tree");
	};
	std::default_random_engine random(42), reference_random(42);
	mixed.agent.optimize(mw, lo, mw.window_cost(), random);
	reference.agent.optimize(rw, raw, rw.window_cost(), reference_random);
	TestOptimizer repair{[](auto& agent) { agent.reorder_connected(); agent.fix_cost(true); }};
	reference.agent.optimize(rw, repair, rw.window_cost(), reference_random);
	require(random == reference_random && mixed.agent.compact_tree().contractions == reference.agent.compact_tree().contractions,
	        "mixed Local differs from unrestricted search followed by reordering");
	check_tree(mw.root, mw.flat_edges);

	ct::AnnealingLocalOptimizer combined;
	combined.sa.schedule.connected = false;
	combined.sa.stop.max_steps = 200;
	combined.lo.exact.connected = false;
	combined.lo.size = 4;
	combined.lo.stop.max_steps = 30;
	std::size_t starts = 0;
	combined.lo.callbacks.output = [&](const auto& p, const auto& agent, const auto&) {
		if (p.event == ct::OptimizerEvent::start) {
			++starts;
			require(agent.require_connected_output() && !mw.connected &&
			            combined.sa.result.final_cost == agent.tree_cost(), "unrestricted LO did not inherit SA's terminal tag and cost");
		}
	};
	for (int stage = 0; stage < 3; ++stage) {
		mixed.agent.optimize(mw, combined, mw.window_cost(), random);
		require(mixed.agent.require_connected_output() && mixed.is_component_separated(),
		        "SA-LO did not restore its output invariant");
		check_tree(mw.root, mw.flat_edges);
	}
	require(starts == 3, "SA-LO failed to run three consecutive stages");
}

void test_nested_frontier(bool with_local = false, bool outer_products = false) {
	TestTree<ct::TensorNetwork> tree(make_network(12));
	build_path(tree, 12);
	auto global = tree.global_window();
	std::default_random_engine rand(11);
	TestOptimizer outer{[&](auto& agent) {
		auto* root = global.root->left_child;
		std::vector<ct::TreeNode*> leaves{root};
		while (leaves.size() < 4) {
			auto* node = leaves.front();
			leaves.front() = node->left_child;
			leaves.push_back(node->right_child);
		}
		ct::TreeWindow sub(tree, root, leaves);
		std::vector<std::pair<ct::TreeNode*, ct::TreeNode>> frozen;
		for (auto* leaf : leaves)
			tree::traverse(leaf, [&](auto* node) { frozen.emplace_back(node, *node); });
		agent.available_nodes(4);
		ct::AnnealingOptimizer sa;
		sa.schedule.energy = ct::RotationEnergy::local;
		sa.schedule.connected = !outer_products;
		if (outer_products) sa.schedule.initial_temperature = sa.schedule.final_temperature = 1000.;
		sa.stop.max_steps = 100;
		if (with_local) {
			ct::AnnealingLocalOptimizer optimizer;
			optimizer.sa.schedule.connected = optimizer.lo.exact.connected = !outer_products;
			optimizer.sa.stop.max_steps = 100;
			optimizer.lo.stop.max_steps = 8;
			agent.optimize(sub, optimizer, sub.window_cost(), rand);
		} else {
			agent.optimize(sub, sa, sub.window_cost(), rand);
		}
		require(agent.view() == &global && root->val.leaf_num == 11, "SA failed to restore parent counts/view");
		for (const auto& [node, saved] : frozen)
			require(same_value(node->val, saved.val) && node->left_child == saved.left_child &&
			            node->right_child == saved.right_child, "SA entered an opaque frontier subtree");
		std::unordered_set<ct::TreeNode*> expected, actual;
		for (auto* node : *global.internal_nodes)
			if (node->val.leaf_num >= 3)
				expected.insert(node);
		for (auto* node : agent.available_nodes(4))
			actual.insert(node);
		require(actual == expected, "SA failed to update the enclosing candidate list");
		agent.fix_ancestors(sub);
		check_tree(global.root, global.flat_edges);
	}};
	tree.agent.optimize(global, outer, global.window_cost(), rand);
	tree.validate();
}

template <typename Function> void invalid(Function&& function) {
	bool thrown = false;
	try { function(); } catch (const std::invalid_argument&) { thrown = true; }
	require(thrown, "invalid annealing parameter was accepted");
}

void test_invalid_and_small_windows() {
	ct::AnnealingSchedule schedule;
	schedule.final_temperature = 1.;
	invalid([&] { schedule.validate(); });
	schedule.final_temperature = 0.;
	invalid([&] { schedule.validate(); });
	schedule.final_temperature = 0.01;
	schedule.initial_temperature = -1.;
	invalid([&] { schedule.validate(); });
	schedule.initial_temperature = 0.1;
	for (double factor : {0., -0.1, 1.1}) {
		schedule.cooling_factor = factor;
		invalid([&] { schedule.validate(); });
	}
	schedule.cooling_factor = 1.;
	for (int size : {1, 2}) {
		ct::TensorNetwork network;
		network.node_indices.resize(size);
		if (size == 2) {
			network.bond_dimensions = {2};
			network.node_indices = {{0}, {0}};
		}
		TestTree<ct::TensorNetwork> tree(network);
		build_path(tree, size);
		auto window = tree.global_window();
		const auto before = tree.agent.compact_tree().contractions;
		ct::AnnealingOptimizer sa;
		sa.stop.max_steps = 10;
		std::default_random_engine rand(0);
		invalid([&] { run_schedule(tree.agent, window, schedule, rand, 0); });
		ct::AnnealingOptimizer missing_limit;
		missing_limit.stop = {};
		invalid([&] { tree.agent.optimize(window, missing_limit, window.window_cost(), rand); });
		require(!tree.agent.optimize(window, sa, window.window_cost(), rand), "tiny window cannot rotate");
		require(sa.result.stats.attempted == 10 && sa.result.stats.proposed == 0 &&
		            before == tree.agent.compact_tree().contractions, "tiny-window handling failed");
		sa.schedule.initial_temperature = sa.schedule.final_temperature = -1.;
		invalid([&] { tree.agent.optimize(window, sa, window.window_cost(), rand); });
		sa.schedule = {0.2, 0.2};
		sa.stop = {{}, 0.001};
		tree.agent.optimize(window, sa, window.window_cost(), rand);
		require(sa.result.stats.attempted > 0, "time-only SA performed no attempts");
	}
	TestTree<ct::TensorNetwork> disconnected(make_network(4));
	std::default_random_engine rand(0);
	load_tree(disconnected.agent, ct::CompactTree{{{0, 2}, {0, 1}, {0, 3}}, {}});
	auto window = disconnected.global_window();
	ct::AnnealingOptimizer sa;
	sa.stop.max_steps = 10;
	invalid([&] { disconnected.agent.optimize(window, sa, window.window_cost(), rand); });
	disconnected.agent.set_require_connected_output(false);
	invalid([&] { disconnected.agent.optimize(window, sa, window.window_cost(), rand); });
	sa.schedule.connected = false;
	disconnected.agent.optimize(window, sa, window.window_cost(), rand);
	check_tree(window.root, window.flat_edges);
	TestTree<ct::TensorNetwork> unrestricted(make_network(4));
	load_tree(unrestricted.agent, ct::CompactTree{{{0, 2}, {0, 1}, {0, 3}}, {}});
	unrestricted.agent.set_require_connected_output(false);
	auto unrestricted_window = unrestricted.global_window();
	require(!ct::share_index(unrestricted_window.internal_nodes->front()->left_child->val,
	                         unrestricted_window.internal_nodes->front()->right_child->val,
	                         unrestricted_window.flat_edges), "unrestricted test needs an outer product");
	ct::AnnealingOptimizer local;
	local.schedule.connected = false;
	local.schedule.energy = ct::RotationEnergy::local;
	local.stop.max_steps = 200;
	std::default_random_engine local_rand(6);
	unrestricted.agent.optimize(unrestricted_window, local, unrestricted_window.window_cost(), local_rand);
	require(local.result.stats.attempted == 200 && local.result.stats.proposed > 0,
	        "unrestricted local SA did not use the outer-product path");
	check_tree(unrestricted_window.root, unrestricted_window.flat_edges);
}

} // namespace

int main() {
	try {
		test_rotation();
		test_local_rotation_kernel();
		test_fast_local_cooling();
		test_metropolis();
		test_fixed_temperature();
		test_deferred_local_costs();
		test_schedule();
		test_local_time_budget();
		test_callback_polling_with_step_gate();
		test_warmup_and_energy();
		test_best_policies_and_callbacks();
		test_annealing_local();
		test_annealing_local(true);
		test_mixed_connected_sa();
		test_mixed_local_optimizers();
		test_small_exact_result();
		test_nested_frontier();
		test_nested_frontier(true);
		test_nested_frontier(false, true);
		test_nested_frontier(true, true);
		test_invalid_and_small_windows();
		std::cout << "rotation and simulated annealing tests passed\n";
	} catch (const std::exception& error) {
		std::cerr << error.what() << '\n';
		return 1;
	}
}
