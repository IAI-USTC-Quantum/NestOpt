#include "nestopt/agent.hpp"
#include "nestopt/builders/exact.hpp"
#include "nestopt/builders/greedy.hpp"
#include "nestopt/builders/random.hpp"
#include "nestopt/builders/random_cluster.hpp"
#include "nestopt/builders/random_partition.hpp"
#include "nestopt/optimizers/exact.hpp"
#include "nestopt/optimizers/ordered.hpp"
#include "nestopt/plan/plan.hpp"
#include "nestopt/preprocess/preprocess.hpp"
#include "nestopt/reference_optimizer/annealing.hpp"
#include "nestopt/reference_optimizer/annealing_local.hpp"
#include "nestopt/reference_optimizer/local.hpp"
#include "nestopt/reference_optimizer/nested.hpp"
#include "nestopt/reference_optimizer/slice_annealing.hpp"
#include "nestopt/slice/search.hpp"
#include "nestopt/solver.hpp"

#include <algorithm>
#include <cmath>
#include <iostream>
#include <limits>
#include <random>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace ct = nestopt;

namespace {

void require(bool condition, const char* message) {
	if (!condition)
		throw std::runtime_error(message);
}

void near_log(double a, double b, double tol = 1e-6) {
	if (!(std::abs(a - b) <= tol * std::max(1., std::abs(b)))) {
		std::ostringstream msg;
		msg << "log values disagree: " << a << " vs " << b;
		throw std::runtime_error(msg.str());
	}
}

void near_cost(double a, double b, double tol = 1e-6) {
	near_log(ct::cost_domain::to_log(a), ct::cost_domain::to_log(b), tol);
}

void near_weight(double a, double b, double tol = 1e-6) {
	near_log(ct::cost_domain::weight_score_to_log(a), ct::cost_domain::weight_score_to_log(b), tol);
}

// Independent ground-truth evaluator directly from TensorNetwork + tree topology.
struct RefNode {
	std::vector<int> inds;
	std::vector<int> counts;
	double log_size = 0.;
	double log_step_flops = -1e300;
	long double total_flops = 0.;
	double log_max_size = 0.;
};

struct NetworkRef {
	std::vector<double> log_dims;
	std::vector<int> degree;
	std::vector<bool> sliced;

	NetworkRef(const ct::TensorNetwork& net, const std::vector<ct::Slice>& slices = {}) {
		const std::size_t m = net.bond_count();
		log_dims.resize(m);
		for (std::size_t e = 0; e < m; ++e)
			log_dims[e] = net.type == ct::TensorNetwork::Scale::linear
			                  ? std::log10(static_cast<double>(net.bond_dimensions[e]))
			                  : net.log_bond_dimensions[e];
		std::vector<int> occ(m, 0);
		for (const auto& legs : net.node_indices)
			for (int e : legs)
				++occ[e];
		std::vector<bool> is_out(m, false);
		for (int e : net.output_indices)
			is_out[e] = true;
		degree.resize(m);
		for (std::size_t e = 0; e < m; ++e)
			degree[e] = occ[e] + ((occ[e] == 1 || is_out[e]) ? 1 : 0);
		sliced.assign(m, false);
		for (const auto& s : slices)
			sliced[s.edge] = true;
	}

	RefNode eval_tree(const ct::TreeNode* node, const ct::TensorNetwork& net, bool check_node_fields = true,
	                  const ct::FlatEdges* edges = nullptr) const {
		RefNode out;
		if (node->is_leaf()) {
			auto inds = net.node_indices.at(node->val.tensor_id);
			std::sort(inds.begin(), inds.end());
			for (int e : inds) {
				if (sliced[e])
					continue;
				out.inds.push_back(e);
				out.counts.push_back(1);
				out.log_size += log_dims[e];
			}
			out.log_max_size = out.log_size;
		} else {
			const RefNode L = eval_tree(node->left_child, net, check_node_fields, edges);
			const RefNode R = eval_tree(node->right_child, net, check_node_fields, edges);
			std::size_t i = 0, j = 0;
			double union_log = 0.;
			while (i < L.inds.size() || j < R.inds.size()) {
				int e = 0, c = 0;
				if (j == R.inds.size() || (i < L.inds.size() && L.inds[i] < R.inds[j])) {
					e = L.inds[i];
					c = L.counts[i++];
				} else if (i == L.inds.size() || R.inds[j] < L.inds[i]) {
					e = R.inds[j];
					c = R.counts[j++];
				} else {
					e = L.inds[i];
					c = L.counts[i++] + R.counts[j++];
				}
				union_log += log_dims[e];
				if (c < degree[e]) {
					out.inds.push_back(e);
					out.counts.push_back(c);
					out.log_size += log_dims[e];
				}
			}
			out.log_step_flops = union_log;
			out.total_flops = L.total_flops + R.total_flops + std::pow(10.L, static_cast<long double>(union_log));
			out.log_max_size = std::max({L.log_max_size, R.log_max_size, out.log_size});
		}
		if (check_node_fields) {
			require(node->val.flat_inds == out.inds, "node flat_inds disagree with ground truth");
			if (edges && edges->has_hyperedges)
				require(node->val.flat_counts == out.counts, "node flat_counts disagree with ground truth");
			near_log(ct::cost_domain::weight_score_to_log(node->val.this_weight), out.log_size);
			near_log(ct::cost_domain::weight_score_to_log(node->val.hist_max_weight), out.log_max_size);
			if (!node->is_leaf()) {
				near_log(ct::cost_domain::to_log(node->val.this_cost), out.log_step_flops);
				near_log(ct::cost_domain::to_log(node->val.contraction_cost),
				         static_cast<double>(std::log10(out.total_flops)));
			}
		}
		return out;
	}
};

void verify_tree(const ct::TensorNetwork& net, ct::Tree<>& tree) {
	tree.validate();
	tree.fix_cost();
	std::ostringstream diag;
	require(tree.working_lat.consistency(diag), "working_lat consistency failed");
	NetworkRef ref(net, tree.slices);
	ref.eval_tree(tree.tree, net, true, &tree.flat_edges);
}

// Exhaustive brute-force minimum over all binary contraction trees on n <= 7 leaves.
struct BruteForceResult {
	bool feasible = false;
	long double best_flops = 0.L;
	long double best_transfer = 0.L;
	int best_squeeze = std::numeric_limits<int>::max();
};

BruteForceResult brute_force_optimal(const ct::TensorNetwork& net, bool connected_only,
                                     double transfer_alpha = 0., double squeeze_target_bits = -1.,
                                     double squeeze_ceiling_bits = -1.) {
	const int n = static_cast<int>(net.node_count());
	const int full = (1 << n) - 1;
	NetworkRef ref(net);
	const int m = static_cast<int>(net.bond_count());
	std::vector<int> edge_mask(m, 0);
	std::vector<bool> edge_ext(m, false);
	std::vector<long double> edge_dim(m, 1.L);
	for (int i = 0; i < n; ++i)
		for (int e : net.node_indices[i])
			edge_mask[e] |= (1 << i);
	for (int e = 0; e < m; ++e) {
		edge_dim[e] = std::pow(10.L, static_cast<long double>(ref.log_dims[e]));
		const int pop = std::popcount(static_cast<unsigned>(edge_mask[e]));
		edge_ext[e] = pop < ref.degree[e];
	}

	auto subset_size = [&](int s) -> long double {
		long double sz = 1.L;
		for (int e = 0; e < m; ++e)
			if ((s & edge_mask[e]) != 0 && (edge_ext[e] || (s & edge_mask[e]) != edge_mask[e]))
				sz *= edge_dim[e];
		return sz;
	};
	auto share_real = [&](int a, int b) -> bool {
		for (int e = 0; e < m; ++e)
			if (ref.log_dims[e] > 1e-4 && (a & edge_mask[e]) != 0 && (b & edge_mask[e]) != 0)
				return true;
		return false;
	};
	auto merge_flops = [&](int a, int b) -> long double {
		const int s = a | b;
		long double f = 1.L;
		for (int e = 0; e < m; ++e) {
			const bool open_a = (a & edge_mask[e]) != 0 && (edge_ext[e] || (a & edge_mask[e]) != edge_mask[e]);
			const bool open_b = (b & edge_mask[e]) != 0 && (edge_ext[e] || (b & edge_mask[e]) != edge_mask[e]);
			if (open_a || open_b)
				f *= edge_dim[e];
		}
		(void)s;
		return f;
	};

	std::vector<long double> sz(1 << n, 1.L);
	for (int s = 1; s <= full; ++s)
		sz[s] = subset_size(s);

	const long double sq_target = squeeze_target_bits >= 0. ? std::pow(2.L, squeeze_target_bits + 1e-8L) : 0.L;
	const long double sq_ceiling = squeeze_ceiling_bits >= 0. ? std::pow(2.L, squeeze_ceiling_bits + 1e-8L) : 0.L;

	std::vector<bool> ok(1 << n, false);
	std::vector<long double> dp_flops(1 << n, 0.L);
	std::vector<long double> dp_transfer(1 << n, 0.L);
	std::vector<int> dp_squeeze(1 << n, std::numeric_limits<int>::max());
	for (int i = 0; i < n; ++i) {
		ok[1 << i] = true;
		dp_flops[1 << i] = 0.L;
		dp_transfer[1 << i] = 0.L;
		dp_squeeze[1 << i] = 0;
	}
	for (int s = 1; s <= full; ++s) {
		if (std::popcount(static_cast<unsigned>(s)) <= 1)
			continue;
		const int own_sq = squeeze_target_bits >= 0.
		                       ? (sz[s] > sq_target ? 1 : 0) + n * (sz[s] > sq_ceiling ? 1 : 0)
		                       : 0;
		for (int a = (s - 1) & s; a > 0; a = (a - 1) & s) {
			const int b = s ^ a;
			if (a > b || !ok[a] || !ok[b])
				continue;
			if (connected_only && !share_real(a, b))
				continue;
			const bool first_valid = !ok[s];
			ok[s] = true;
			const long double f = merge_flops(a, b);
			const long double cand_f = dp_flops[a] + dp_flops[b] + f;
			if (first_valid || cand_f < dp_flops[s])
				dp_flops[s] = cand_f;
			if (transfer_alpha > 0.) {
				const long double tr = 3.L * (sz[a] + sz[b]) + sz[s];
				const long double cand_tr = dp_transfer[a] + dp_transfer[b] + f + transfer_alpha * tr;
				if (first_valid || cand_tr < dp_transfer[s])
					dp_transfer[s] = cand_tr;
			}
			if (squeeze_target_bits >= 0.) {
				const int cand_sq = dp_squeeze[a] + dp_squeeze[b] + own_sq;
				if (first_valid || cand_sq < dp_squeeze[s])
					dp_squeeze[s] = cand_sq;
			}
		}
	}
	return {ok[full], dp_flops[full], dp_transfer[full], dp_squeeze[full]};
}

void test_intermediate_limit() {
	ct::breadth_first_workspace dp;
	std::default_random_engine rng(127);
	const auto cost = [](double f) { return ct::cost_domain::cost_from_log(std::log10(f)); };
	// All inputs share an output index of dimension 8. Each merge costs 8.
	for (bool connected : {false, true}) {
		ct::WindowWeights weights;
		weights.size = 3;
		weights.binary.assign(9, ct::cost_domain::weight_identity());
		weights.hyperedges.push_back({7, ct::cost_domain::weight_from_log(std::log10(8.)), true});
		ct::run_breadth_first(weights, connected, cost(15.), 0., rng, dp);
		require(!dp.calculated[3] && !dp.calculated[7], "over-limit pair was not pruned");
		ct::run_breadth_first(weights, connected, cost(16.), 0., rng, dp);
		require(dp.calculated[3] && dp.calculated[7], "lost a pair at the exact cap");
		ct::run_breadth_first(weights, connected, cost(15.), 0.01, rng, dp);
		require(dp.calculated[7], "ignored the randomized cap slack");
		ct::run_breadth_first(weights, connected, -1., 0., rng, dp);
		require(dp.calculated[7], "reused a cap in an uncapped solve");

		// The final output itself is only produced, never used as an input.
		weights.size = 2;
		weights.binary.resize(4);
		weights.hyperedges.front().mask = 3;
		ct::run_breadth_first(weights, connected, cost(8.), 0., rng, dp);
		require(dp.calculated[3], "applied the intermediate bound to the final output");
	}
}

void test_greedy_cap() {
	ct::breadth_first_workspace dp;
	std::default_random_engine rng(341);
	const auto weight = [](double d) { return ct::cost_domain::weight_from_log(std::log10(d)); };
	const auto cost = [](double f) { return ct::cost_domain::cost_from_log(std::log10(f)); };
	const auto uncapped = std::numeric_limits<double>::max();

	// Seven vectors attached to a center with a large output. Greedy must
	// start at the center, but a rotation can join two vectors instead.
	ct::WindowWeights star;
	star.size = 8;
	star.binary.assign(64, ct::cost_domain::weight_identity());
	for (int i = 0; i < 7; ++i)
		star.binary[i * 8 + i] = star.binary[i * 8 + 7] = weight(2.);
	star.binary[63] = weight(128. * 128.);
	ct::run_breadth_first(star.binary, 8, true, -1., 0., rng, dp);
	require(dp.calculated.back(), "connected greedy cap lost the center-first tree");
	near_cost(dp.cost_total_rec.back(), cost(128. * 254.));
	const double connected_limit = dp.intermediate_weight_limit;
	ct::run_breadth_first(star, false, -1., 0., rng, dp);
	require(dp.calculated.back() && dp.intermediate_weight_limit < connected_limit,
	        "free rotations did not improve the connected cap");
	ct::run_breadth_first(star, false, cost(1.), 0., rng, dp);
	require(!dp.calculated.back(), "overrode an explicit cap with the greedy tree");

	for (int n : {7, 8}) {
		ct::WindowWeights w;
		w.size = n;
		w.binary.assign(n * n, ct::cost_domain::weight_identity());
		w.hyperedges.push_back({(1 << n) - 1, weight(8.), true});
		for (bool connected : {false, true}) {
			ct::run_breadth_first(w, connected, -1., 0., rng, dp);
			require(dp.calculated.back(), "automatic hypergraph cap rejected all trees");
			near_cost(dp.cost_total_rec.back(), cost((n - 1) * 8.));
			require((dp.intermediate_weight_limit != uncapped) == (n >= 8),
			        "unexpected greedy cap size threshold");
		}
	}

	// Eight independent vectors need outer products. A balanced tree costs
	// four merges of size 4, two of size 16 and one of size 256.
	std::vector<double> separate(64, ct::cost_domain::weight_identity());
	for (int i = 0; i < 8; ++i) separate[i * 8 + i] = weight(2.);
	ct::run_breadth_first(separate, 8, false, -1., 0., rng, dp);
	require(dp.calculated.back() && dp.intermediate_weight_limit != uncapped,
	        "no greedy cap for a disconnected input");
	near_cost(dp.cost_total_rec.back(), cost(304.));
	ct::run_breadth_first(separate, 8, true, -1., 0., rng, dp);
	require(!dp.calculated.back(), "connected solver used a disconnected greedy tree");
}

void test_outer_product_pruning() {
	ct::breadth_first_workspace dp;
	std::default_random_engine rng(171);
	const auto solve = [&](const ct::TensorNetwork& net) {
		ct::Tree<> tree(net);
		ct::Agent<> agent;
		agent.work_on(tree);
		agent.set_require_connected_output(false);
		agent.build_tree(ct::NonPreprocess{}, ct::RandomBuilder{}, rng);
		auto w = tree.global_window();
		auto leaves = *w.leaves;
		std::sort(leaves.begin(), leaves.end(), [](auto* a, auto* b) {
			return a->val.tensor_id < b->val.tensor_id;
		});
		ct::WindowWeights weights;
		ct::reduce_window_weights(leaves, weights, w.flat_edges);
		for (bool connected : {true, false}) {
			const auto expected = brute_force_optimal(net, connected);
			if (!expected.feasible) continue;
			const double best = std::log10(expected.best_flops);
			for (double cap : {-1., ct::cost_domain::cost_from_log(best)}) {
				ct::run_breadth_first(weights, connected, cap, 0., rng, dp);
				require(dp.calculated.back(), "pruning discarded all optimal trees");
				near_log(ct::cost_domain::to_log(dp.cost_total_rec.back()), best);
			}
		}
	};

	// A_i B_j C_ijk -> D_ijk: neither shared label is summed. The outer
	// product costs 4 + 32 instead of 32 + 32 for either connected order.
	const ct::TensorNetwork open{ct::TensorNetwork::Scale::linear, {2, 2, 8}, {},
	                             {{0}, {1}, {0, 1, 2}}, {0, 1}};
	solve(open);
	require(dp.calculated[3], "necessary outer product on output hyperedges was lost");
	near_log(ct::cost_domain::to_log(dp.cost_total_rec[7]), std::log10(36.));
	// A_ik B_j C_ijl -> D_ikl: k is private to A. AB costs 32 and fits
	// under the cap of 80, but its next use cannot compete with BC first.
	solve({ct::TensorNetwork::Scale::linear, {2, 2, 8, 4}, {}, {{0, 2}, {1}, {0, 1, 3}}, {0}});
	require(dp.allow_subset(3), "test must reach the outer-product check");
	require(!dp.calculated[3], "dominated hyperedge outer product survived");

	// The simultaneous outer product of the three vectors must survive.
	solve({ct::TensorNetwork::Scale::linear, {2, 2, 2, 128}, {},
	       {{0}, {1}, {2}, {0, 1, 2, 3}}, {}});
	require(dp.calculated[7], "discarded a chain of outer products");
	near_log(ct::cost_domain::to_log(dp.cost_total_rec[15]), std::log10(1036.));

	// A path: deleting {0,2} disconnects the complement. For {0,4} the
	// middle tensor alone bounds the size of the remote factor.
	ct::TensorNetwork path{ct::TensorNetwork::Scale::linear, {2, 2, 2, 2}, {},
	                       {{0}, {0, 1}, {1, 2}, {2, 3}, {3}}, {}};
	solve(path);
	require(!dp.allow_subset(5) && !dp.allow_subset(17), "path pruning missed a subset");
	path.bond_dimensions[1] = path.bond_dimensions[2] = 8;
	solve(path);
	require(dp.allow_subset(17), "remote factor bound too strong");
	path.bond_dimensions.push_back(128);
	path.node_indices[1].push_back(4);
	solve(path);
	require(!dp.allow_subset(17), "ignored output legs on neighboring tensors");
	path.node_indices[1].pop_back();
	path.node_indices[0].push_back(4);
	solve(path);
	require(!dp.allow_subset(17), "outer product retained a private output leg");

	// A genuinely disconnected input can require a final outer product.
	solve({ct::TensorNetwork::Scale::linear, {2, 3, 4}, {}, {{0, 1}, {1}, {2}}, {}});
	require(dp.allow_subset(5), "applied connected-input pruning to a disconnected graph");

	for (int trial = 0; trial < 120; ++trial) {
		const int n = 3 + trial % 6;
		ct::TensorNetwork net;
		net.type = ct::TensorNetwork::Scale::linear;
		net.node_indices.resize(n);
		for (int i = 1; i < n; ++i) {
			const int j = rng() % i;
			const int edge = static_cast<int>(net.bond_dimensions.size());
			net.bond_dimensions.push_back(2 + rng() % 6);
			net.node_indices[i].push_back(edge);
			net.node_indices[j].push_back(edge);
			if (trial % 4 >= 2 && i + 1 < n && (i == 1 || rng() % 2))
				net.node_indices[i + 1].push_back(edge);
			if (trial % 4 == 3 && rng() % 2) net.output_indices.push_back(edge);
		}
		net.node_indices[rng() % n].push_back(n - 1);
		net.bond_dimensions.push_back(2 + rng() % 32);
		solve(net);
	}
}

// 1. Basic closed & open hyperedge arithmetic, IO roundtrip, and plan rejection.
void test_io_and_basic_semantics() {
	// 3 tensors sharing degree-3 hyperedge e=0 (dim 4) + free legs 1,2,3 (dim 2).
	ct::TensorNetwork closed_hyper{
	    ct::TensorNetwork::Scale::linear,
	    {4, 2, 2, 2},
	    {},
	    {{0, 1}, {0, 2}, {0, 3}},
	    {},
	};
	closed_hyper.validate();
	{
		std::stringstream io;
		io << closed_hyper;
		ct::TensorNetwork restored;
		io >> restored;
		require(static_cast<bool>(io) && restored.node_indices == closed_hyper.node_indices &&
		            restored.output_indices.empty(),
		        "closed hyperedge IO roundtrip failed");
	}
	{
		ct::Tree<> tree(closed_hyper);
		require(tree.flat_edges.has_hyperedges, "degree-3 hyperedge must set has_hyperedges");
		tree.load_tree({{{0, 1}, {0, 2}}, {}});
		verify_tree(closed_hyper, tree);
		// Step 1: A(0,1)*B(0,2) -> T(0,1,2): |T|=16, FLOP=16 (NOT 32!).
		// Step 2: T(0,1,2)*C(0,3) -> R(1,2,3): |R|=8, FLOP=32. Total = 48.
		near_log(ct::cost_domain::to_log(tree.contraction_cost()), std::log10(48.));
		require(tree.tree->val.flat_inds == std::vector<int>({1, 2, 3}),
		        "closed hyperedge must disappear at root");
	}

	// Open output hyperedge: same 3 tensors, PLUS bond 0 is kept open as output!
	ct::TensorNetwork open_hyper = closed_hyper;
	open_hyper.output_indices = {0};
	open_hyper.validate();
	{
		std::stringstream io;
		io << open_hyper;
		ct::TensorNetwork restored;
		io >> restored;
		require(static_cast<bool>(io) && restored.output_indices == std::vector<int>({0}),
		        "open hyperedge IO roundtrip failed");
	}
	{
		ct::Tree<> tree(open_hyper);
		require(tree.flat_edges.has_hyperedges, "open hyperedge must set has_hyperedges");
		tree.load_tree({{{0, 1}, {0, 2}}, {}});
		verify_tree(open_hyper, tree);
		// Step 1: 16; Step 2: 32; Root keeps bond 0 -> |R| = 4*2*2*2 = 32.
		near_log(ct::cost_domain::to_log(tree.contraction_cost()), std::log10(48.));
		require(tree.tree->val.flat_inds == std::vector<int>({0, 1, 2, 3}),
		        "open hyperedge must remain open at root");
	}

	// Open degree-2 output edge (einsum "ab,bc->abc"):
	ct::TensorNetwork open_deg2{
	    ct::TensorNetwork::Scale::linear,
	    {2, 5, 3},
	    {},
	    {{0, 1}, {1, 2}},
	    {1},
	};
	{
		ct::Tree<> tree(open_deg2);
		require(tree.flat_edges.has_hyperedges, "open degree-2 edge must set has_hyperedges");
		tree.load_tree({{{0, 1}}, {}});
		verify_tree(open_deg2, tree);
		// Output keeps {0, 1, 2}: size 30, FLOP 30.
		near_log(ct::cost_domain::to_log(tree.contraction_cost()), std::log10(30.));
		near_log(ct::cost_domain::weight_score_to_log(tree.tree->val.this_weight), std::log10(30.));
	}

	// Plan generation must support closed hyperedges and open output hyperedges in both batch layout modes.
	for (const auto& tn : {closed_hyper, open_hyper, open_deg2}) {
		ct::Tree<> t(tn);
		ct::Agent<> ag;
		ag.work_on(t);
		std::default_random_engine rng(1);
		ag.build_tree(ct::NonPreprocess{}, ct::RandomBuilder{}, rng);
		const double tree_cost = ct::cost_domain::to_log(t.contraction_cost());
		for (auto bl : {ct::planning::BatchLayout::outermost, ct::planning::BatchLayout::strided}) {
			const auto p = ct::planning::make_plan(tn, t.compact_tree(), ct::planning::InputMode::on_demand, bl);
			require(p.has_hyperedges, "plan must flag hyperedges");
			require(p.batch_layout == bl, "plan must preserve batch_layout");
			std::ostringstream oss;
			oss << p.multiplications;
			near_log(std::log10(std::stod(oss.str())), tree_cost);
			// Output axes must match the root's open legs.
			std::vector<int> got_out = p.output_axes;
			std::sort(got_out.begin(), got_out.end());
			std::vector<int> exp_out = t.tree->val.flat_inds;
			std::sort(exp_out.begin(), exp_out.end());
			require(got_out == exp_out, "plan output_axes must match tree root open legs");
		}
	}

	// Explicitly verify outermost vs strided batch layout copy behavior:
	// T0 has legs [F=1, B=0, K=2] (B in the middle): copy in outermost, zero-copy view in strided.
	// T1 has legs [B=0, K=2, F=3] (B outermost): zero-copy in both.
	// T2 has legs [B=0, F=1, F=3] -> wait: let T2 close B=0 so B=0 is a batch index at (T0, T1).
	{
		ct::TensorNetwork strided_case{
		    ct::TensorNetwork::Scale::linear,
		    {3, 4, 5, 2}, // dims: B=0(3), Fa=1(4), K=2(5), Fb=3(2)
		    {},
		    {
		        {1, 0, 2}, // T0: (F, B, K) -> needs copy in outermost, zero-copy in strided
		        {0, 2, 3}, // T1: (B, K, F) -> zero-copy in both
		        {0},       // T2: keeps B=0 alive during (T0, T1), closes it at root
		    },
		    {},
		};
		ct::CompactTree tree{{{0, 1}, {0, 2}}, {}};
		const auto p_out = ct::planning::make_plan(strided_case, tree, ct::planning::InputMode::on_demand,
		                                           ct::planning::BatchLayout::outermost);
		const auto p_str = ct::planning::make_plan(strided_case, tree, ct::planning::InputMode::on_demand,
		                                           ct::planning::BatchLayout::strided);
		require(p_out.multiplications == p_str.multiplications, "batch_layout must not change FLOPs");
		// (T0, T1) has b=3, m=4, k=5, n=2 -> 120 mults; root has b=1, m=8, k=3, n=1 -> 24 mults; total 144.
		require(p_out.multiplications == ct::planning::Count(144), "exact hyperedge plan multiplications");
		require(p_out.copied_elements_per_slice == ct::planning::Count(60),
		        "outermost must copy T0 when B is in the middle");
		require(p_str.copied_elements_per_slice == ct::planning::Count(0),
		        "strided must avoid copying T0 when B is in the middle");
	}
	// T0 has legs [F=1, K=2, B=0] (B innermost with both F and K non-empty): must copy in BOTH modes.
	{
		ct::TensorNetwork innermost_case{
		    ct::TensorNetwork::Scale::linear,
		    {3, 4, 5, 2},
		    {},
		    {
		        {1, 2, 0}, // T0: (F, K, B) -> B innermost, must copy in both outermost and strided
		        {0, 2, 3}, // T1: (B, K, F)
		        {0},
		    },
		    {},
		};
		ct::CompactTree tree{{{0, 1}, {0, 2}}, {}};
		const auto p_out = ct::planning::make_plan(innermost_case, tree, ct::planning::InputMode::on_demand,
		                                           ct::planning::BatchLayout::outermost);
		const auto p_str = ct::planning::make_plan(innermost_case, tree, ct::planning::InputMode::on_demand,
		                                           ct::planning::BatchLayout::strided);
		require(p_out.copied_elements_per_slice == ct::planning::Count(60),
		        "outermost must copy T0 when B is innermost");
		require(p_str.copied_elements_per_slice == ct::planning::Count(60),
		        "strided must also copy T0 when B is innermost with m>1, k>1");
	}
}

// 2. ExactOptimizer, OrderedOptimizer, Squeeze, and Transfer vs brute-force enumeration.
void test_exact_dp_and_ordered_vs_bruteforce() {
	// 6-tensor hypergraph mixing degree-2, degree-3, degree-4 closed hyperedges,
	// open degree-2 and degree-3 output hyperedges, and a dangling leg.
	ct::TensorNetwork net{
	    ct::TensorNetwork::Scale::linear,
	    {3, 4, 2, 5, 2, 3, 2, 4},
	    {},
	    {
	        {0, 1, 6},    // T0
	        {0, 2, 3},    // T1
	        {0, 1, 4},    // T2
	        {1, 3, 5, 7}, // T3
	        {2, 4, 5},    // T4
	        {4, 5, 7},    // T5
	    },
	    {2, 7}, // bond 2 (deg 2) and bond 7 (deg 2) are open outputs; bond 6 is dangling.
	};
	net.validate();

	for (bool connected : {true, false}) {
		const auto bf = brute_force_optimal(net, connected);
		require(bf.feasible, "brute-force must find feasible tree");

		ct::Tree<> tree(net);
		ct::Agent<> agent;
		agent.work_on(tree);
		agent.set_require_connected_output(connected);
		std::default_random_engine rng(42);
		agent.build_tree(ct::NonPreprocess{}, ct::RandomBuilder{}, rng);
		verify_tree(net, tree);

		auto w = tree.global_window();
		ct::ExactOptimizer exact;
		exact.connected = connected;
		exact.randomness = 0.;
		require(agent.optimize(w, exact, -1., rng), "ExactOptimizer failed on hypergraph");
		verify_tree(net, tree);
		near_log(ct::cost_domain::to_log(tree.contraction_cost()),
		         static_cast<double>(std::log10(bf.best_flops)), 1e-5);
	}

	// AllPermuteCost (transfer) exact DP vs brute force.
	{
		const double alpha = 10.0;
		const auto bf = brute_force_optimal(net, true, alpha);
		ct::Tree<> tree(net);
		ct::Agent<> agent;
		agent.work_on(tree);
		std::default_random_engine rng(7);
		agent.build_tree(ct::NonPreprocess{}, ct::RandomBuilder{}, rng);
		auto w = tree.global_window();
		ct::ExactOptimizer exact;
		exact.connected = true;
		exact.randomness = 0.;
		exact.transfer = ct::AllPermuteCost{alpha};
		require(agent.optimize(w, exact, -1., rng), "ExactOptimizer(transfer) failed on hypergraph");
		verify_tree(net, tree);
		const double got = exact.transfer.score(*w.internal_nodes);
		near_log(ct::cost_domain::to_log(got), static_cast<double>(std::log10(bf.best_transfer)), 1e-5);
	}

	// Squeeze exact DP vs brute force.
	{
		const double target_bits = 5.0, ceiling_bits = 7.0;
		const auto bf = brute_force_optimal(net, true, 0., target_bits, ceiling_bits);
		ct::Tree<> tree(net);
		ct::Agent<> agent;
		agent.work_on(tree);
		std::default_random_engine rng(9);
		agent.build_tree(ct::NonPreprocess{}, ct::RandomBuilder{}, rng);
		auto w = tree.global_window();
		ct::ExactOptimizer exact;
		exact.connected = true;
		exact.squeeze = ct::Squeeze{target_bits, ceiling_bits};
		require(agent.optimize(w, exact, -1., rng), "ExactOptimizer(squeeze) failed on hypergraph");
		verify_tree(net, tree);
		const auto got = exact.squeeze->score(*w.internal_nodes);
		require(got == bf.best_squeeze, "ExactOptimizer(squeeze) missed brute-force optimum on hypergraph");
	}

	// OrderedOptimizer must produce valid, exact-cost trees and never worsen fixed leaf order.
	{
		ct::Tree<> tree(net);
		ct::Agent<> agent;
		agent.work_on(tree);
		std::default_random_engine rng(13);
		agent.build_tree(ct::NonPreprocess{}, ct::RandomBuilder{}, rng);
		auto w = tree.global_window();
		ct::OrderedOptimizer ordered;
		for (int trial = 0; trial < 20; ++trial) {
			const double before = tree.contraction_cost();
			ordered.connected = (trial % 2 == 0);
			require(agent.optimize(w, ordered, -1., rng), "OrderedOptimizer failed on hypergraph");
			verify_tree(net, tree);
			require(ct::cost_domain::cost_less_equal(tree.contraction_cost(), before),
			        "OrderedOptimizer worsened cost on hypergraph");
		}
	}
}

// 3. Reduction theorems (bounded & unbounded) and hyperedge edge-case traps.
void test_reduction_theorems_and_traps() {
	// 3a: qLDPC-like 1-leg error prior on a degree-4 hyperedge must be absorbed into smallest neighbor.
	{
		// Bond 0 is a deg-4 hyperedge (dim 2) touching T0(1-leg), T1(big), T2(small), T3(mid).
		ct::TensorNetwork net{
		    ct::TensorNetwork::Scale::linear,
		    {2, 8, 2, 4, 2},
		    {},
		    {{0}, {0, 1, 4}, {0, 2}, {0, 3, 4}},
		    {},
		};
		ct::Tree<> tree(net);
		ct::Agent<> agent;
		agent.work_on(tree);
		std::default_random_engine rng(1);
		agent.build_tree(ct::Preprocess<int>{ct::PreprocessMode::bounded}, ct::RandomBuilder{}, rng);
		verify_tree(net, tree);
		require(tree.working_lat.size() < net.node_count(), "1-leg prior on hyperedge should be reduced");
		require(tree.is_component_separated(), "bounded reduction must preserve connected tree");
		const auto summary = tree.preprocessing_summary();
		// Absorbing T0 into T2 costs |T2|=4 (smaller than |T1|=32 or |T3|=16).
		// Note: after T0 merges into T2, check optimality bound F - K <= F* <= F.
		const auto bf = brute_force_optimal(net, true);
		auto w = tree.preprocessed_window();
		ct::ExactOptimizer exact;
		exact.connected = true;
		exact.randomness = 0.;
		agent.optimize(w, exact, -1., rng);
		verify_tree(net, tree);
		const long double F = std::pow(10.L, static_cast<long double>(ct::cost_domain::to_log(tree.contraction_cost())));
		const long double K = std::pow(10.L, static_cast<long double>(ct::cost_domain::to_log(summary.total_cost)));
		if (!(F - K <= bf.best_flops * (1.L + 1e-6L) && bf.best_flops <= F * (1.L + 1e-6L))) {
			std::ostringstream oss;
			oss << "bounded reduction violated F - K <= F* <= F on 1-leg hyperedge prior: F=" << F
			    << " K=" << K << " F*=" << bf.best_flops << " reduced_n=" << tree.working_lat.size();
			throw std::runtime_error(oss.str());
		}
	}

	// 3b: False-positive trap: batch hyperedge (dim 8) does NOT close, so |AB| = 4*|B| > |B|.
	// Neither unbounded nor bounded may absorb T0 into T1.
	{
		// T0: {0 (deg3, dim8), 1 (deg2 to T3, dim4)}
		// T1: {0, 2 (dangling, dim3)}
		// T2: {0, 3 (dangling, dim3)}
		// T3: {1, 4 (dangling, dim5), 5 (dangling, dim5)}
		// Note: T1, T2, T3 also have dangling legs so none of them can absorb either.
		ct::TensorNetwork trap{
		    ct::TensorNetwork::Scale::linear,
		    {8, 4, 3, 3, 5, 5},
		    {},
		    {{0, 1}, {0, 2}, {0, 3}, {1, 4, 5}},
		    {},
		};
		for (auto mode : {ct::PreprocessMode::bounded, ct::PreprocessMode::unbounded}) {
			ct::Tree<> tree(trap);
			ct::Agent<> agent;
			agent.work_on(tree);
			std::default_random_engine rng(1);
			agent.build_tree(ct::Preprocess<int>{mode}, ct::RandomBuilder{}, rng);
			verify_tree(trap, tree);
			require(tree.working_lat.size() == 4,
			        "batch hyperedge must NOT be counted as closing bond p_close");
		}
	}

	// 3c: Bounded bridge trap: T0 has binary bond p=4 to T1, batch hyperedge (dim2) to {T0,T1,T2},
	// and binary bond q=2 to T3. |T0*T1| <= |T1| holds (unbounded absorbs), but {T2, T3} is not a clique
	// so bounded must NOT absorb T0!
	{
		// Add big dangling legs on T1, T2, T3 so only T0 is a potential absorber.
		ct::TensorNetwork bridge{
		    ct::TensorNetwork::Scale::linear,
		    {4, 2, 2, 16, 16, 16},
		    {},
		    {{0, 1, 2}, {0, 1, 3}, {1, 4}, {2, 5}},
		    {},
		};
		{
			ct::Tree<> tree(bridge);
			ct::Agent<> agent;
			agent.work_on(tree);
			std::default_random_engine rng(1);
			agent.build_tree(ct::Preprocess<int>{ct::PreprocessMode::bounded}, ct::RandomBuilder{}, rng);
			verify_tree(bridge, tree);
			require(tree.working_lat.size() == 4, "bounded reduction must reject hyperedge bridge tensor");
		}
		{
			ct::Tree<> tree(bridge);
			ct::Agent<> agent;
			agent.work_on(tree);
			std::default_random_engine rng(1);
			agent.build_tree(ct::Preprocess<int>{ct::PreprocessMode::unbounded}, ct::RandomBuilder{}, rng);
			verify_tree(bridge, tree);
			require(tree.working_lat.size() == 3, "unbounded reduction should absorb T0 into T1");
		}
	}

	// 3d: Bounded hyperedge-clique absorption: T0 has binary p=4 to T1 and one deg-3 hyperedge q=2 to {T0,T2,T3}.
	// N(T0)\{T1} = {T2, T3} lies inside one hyperedge -> bounded CAN absorb T0 into T1!
	{
		ct::TensorNetwork clique{
		    ct::TensorNetwork::Scale::linear,
		    {4, 2, 16, 16, 16},
		    {},
		    {{0, 1}, {0, 2}, {1, 3}, {1, 4}},
		    {},
		};
		ct::Tree<> tree(clique);
		ct::Agent<> agent;
		agent.work_on(tree);
		std::default_random_engine rng(1);
		agent.build_tree(ct::Preprocess<int>{ct::PreprocessMode::bounded}, ct::RandomBuilder{}, rng);
		verify_tree(clique, tree);
		require(tree.working_lat.size() == 3, "bounded reduction should absorb hyperedge-clique tensor");
		require(tree.is_component_separated(), "bounded hyperedge-clique reduction must keep tree connected");
	}

	// 3e: Open output degree-2 edge does NOT close, so cannot satisfy q <= p.
	{
		ct::TensorNetwork open_trap{
		    ct::TensorNetwork::Scale::linear,
		    {4, 2, 8},
		    {},
		    {{0, 1}, {0, 2}},
		    {0},
		};
		for (auto mode : {ct::PreprocessMode::bounded, ct::PreprocessMode::unbounded}) {
			ct::Tree<> tree(open_trap);
			ct::Agent<> agent;
			agent.work_on(tree);
			std::default_random_engine rng(1);
			agent.build_tree(ct::Preprocess<int>{mode}, ct::RandomBuilder{}, rng);
			verify_tree(open_trap, tree);
			require(tree.working_lat.size() == 2,
			        "open degree-2 output edge must NOT close during reduction");
		}
	}

	// 3f: Randomized sweep verifying F - K <= F* <= F on 20 random hypergraphs (bounded & unbounded).
	std::default_random_engine gen(2026);
	for (int trial = 0; trial < 20; ++trial) {
		const int n = 5 + (trial % 2); // 5 or 6 tensors
		ct::TensorNetwork net;
		net.type = ct::TensorNetwork::Scale::linear;
		net.node_indices.resize(n);
		// Build a connected hypergraph with mixed binary + deg-3/4 hyperedges + some open outputs.
		const int num_edges = n + 3;
		std::uniform_int_distribution<int> dim_dist(2, 4);
		std::uniform_int_distribution<int> deg_dist(1, 4);
		// First ensure spanning connectivity so connected trees exist.
		for (int i = 0; i + 1 < n; ++i) {
			const int eid = static_cast<int>(net.bond_dimensions.size());
			net.bond_dimensions.push_back(dim_dist(gen));
			net.node_indices[i].push_back(eid);
			net.node_indices[i + 1].push_back(eid);
			if (i + 2 < n && (trial + i) % 3 == 0)
				net.node_indices[i + 2].push_back(eid);
		}
		for (int k = 0; k < num_edges; ++k) {
			const int eid = static_cast<int>(net.bond_dimensions.size());
			net.bond_dimensions.push_back(dim_dist(gen));
			int deg = std::min(n, deg_dist(gen));
			std::vector<int> perm(n);
			std::iota(perm.begin(), perm.end(), 0);
			std::shuffle(perm.begin(), perm.end(), gen);
			for (int j = 0; j < deg; ++j)
				net.node_indices[perm[j]].push_back(eid);
			if (deg >= 2 && (k == 0 && trial % 2 == 0))
				net.output_indices.push_back(eid);
		}
		net.validate();

		for (bool bounded : {true, false}) {
			const auto bf = brute_force_optimal(net, bounded);
			require(bf.feasible, "random hypergraph should have feasible tree");
			ct::Tree<> tree(net);
			ct::Agent<> agent;
			agent.work_on(tree);
			agent.set_require_connected_output(bounded);
			std::default_random_engine rng(100 + trial);
			agent.build_tree(ct::Preprocess<int>{bounded ? ct::PreprocessMode::bounded : ct::PreprocessMode::unbounded},
			                 ct::RandomBuilder{}, rng);
			verify_tree(net, tree);
			const auto summary = tree.preprocessing_summary();
			auto w = tree.preprocessed_window();
			if (w.leaves->size() >= 3) {
				ct::ExactOptimizer exact;
				exact.connected = bounded;
				exact.randomness = 0.;
				require(agent.optimize(w, exact, -1., rng), "exact on reduced random hypergraph failed");
			}
			verify_tree(net, tree);
			const long double F =
			    std::pow(10.L, static_cast<long double>(ct::cost_domain::to_log(tree.contraction_cost())));
			const long double K =
			    summary.contractions == 0
			        ? 0.L
			        : std::pow(10.L, static_cast<long double>(ct::cost_domain::to_log(summary.total_cost)));
			require(F - K <= bf.best_flops * (1.L + 1e-5L) && bf.best_flops <= F * (1.L + 1e-5L),
			        "reduction bound F - K <= F* <= F violated on random hypergraph");
		}
	}
}

// Construct a 20-tensor qLDPC-like bipartite parity-check hypergraph with open logical output hyperedges.
ct::TensorNetwork make_qldpc_like_hypergraph() {
	ct::TensorNetwork net;
	net.type = ct::TensorNetwork::Scale::linear;
	const int checks = 16;
	const int priors = 4; // 4 extra 1-leg error-prior tensors attached to hyperedges
	net.node_indices.resize(checks + priors);
	// 24 data-qubit hyperedges (each touching 3 or 4 check tensors), dim 2.
	for (int q = 0; q < 24; ++q) {
		const int e = static_cast<int>(net.bond_dimensions.size());
		net.bond_dimensions.push_back((q % 5 == 0) ? 3 : 2);
		const int c0 = q % checks;
		const int c1 = (q + 3) % checks;
		const int c2 = (q + 7) % checks;
		net.node_indices[c0].push_back(e);
		net.node_indices[c1].push_back(e);
		net.node_indices[c2].push_back(e);
		if (q % 2 == 0) {
			const int c3 = (q + 11) % checks;
			if (c3 != c0 && c3 != c1 && c3 != c2)
				net.node_indices[c3].push_back(e);
		}
		if (q < priors)
			net.node_indices[checks + q].push_back(e);
	}
	// Mark 2 hyperedges as open logical output hyperedges + add 1 dangling syndrome leg.
	net.output_indices = {0, 5};
	const int dangling = static_cast<int>(net.bond_dimensions.size());
	net.bond_dimensions.push_back(2);
	net.node_indices[0].push_back(dangling);
	net.validate();
	return net;
}

// 4. All builders, SA (local/global/squeeze), LO, NLO (FLOP/Squeeze/Transfer), Slice, SliceSA, IO, Solver.
void test_end_to_end_optimizers_and_slicing() {
	const auto net = make_qldpc_like_hypergraph();
	std::default_random_engine rng(12345);

	// Test every builder on hypergraph.
	auto test_builder = [&](auto builder, ct::PreprocessMode mode) {
		ct::Tree<> tree(net);
		ct::Agent<> agent;
		agent.work_on(tree);
		agent.build_tree(ct::Preprocess<int>{mode}, builder, rng);
		verify_tree(net, tree);
	};
	test_builder(ct::GreedyBuilder{1., 0.01}, ct::PreprocessMode::bounded);
	test_builder(ct::RandomBuilder{}, ct::PreprocessMode::bounded);
	test_builder(ct::RandomClusterCoarsenBuilder{}, ct::PreprocessMode::bounded);
	test_builder(ct::RandomPartitionBuilder{}, ct::PreprocessMode::bounded);
	test_builder(ct::GreedyBuilder{1., 0.0}, ct::PreprocessMode::none);

	// Test SA (local + global + squeeze), LO, Ordered, NLO (FLOP + Squeeze + Transfer).
	{
		ct::Tree<> tree(net);
		ct::Agent<> agent;
		agent.work_on(tree);
		agent.build_tree(ct::Preprocess<int>{ct::PreprocessMode::bounded}, ct::GreedyBuilder{1., 0.01}, rng);
		verify_tree(net, tree);
		auto w = tree.preprocessed_window();

		// Local-energy SA (deferred cost update)
		{
			ct::AnnealingOptimizer<> sa;
			sa.schedule = {1.0, 0.05, true, ct::RotationEnergy::local, 0.995};
			sa.stop = {2000, {}};
			sa.best_policy = ct::AnnealingBestPolicy::restore;
			agent.optimize(w, sa, w.window_cost(), rng);
			verify_tree(net, tree);
			require(tree.is_component_separated(), "local SA broke connectivity");
		}
		// Global-energy SA (eager cost update)
		{
			ct::AnnealingOptimizer<> sa;
			sa.schedule = {0.5, 0.05, true, ct::RotationEnergy::global, 0.995};
			sa.stop = {1000, {}};
			sa.best_policy = ct::AnnealingBestPolicy::restore;
			agent.optimize(w, sa, w.window_cost(), rng);
			verify_tree(net, tree);
		}
		// Squeeze SA
		{
			ct::AnnealingOptimizer<> sa;
			sa.schedule = {0.5, 0.05, true, ct::RotationEnergy::local, 0.99};
			sa.squeeze = ct::Squeeze{8., 16.};
			sa.stop = {500, {}};
			sa.best_policy = ct::AnnealingBestPolicy::restore;
			agent.optimize(w, sa, w.window_cost(), rng);
			verify_tree(net, tree);
		}
		// LO(6)
		{
			ct::LocalOptimizer<> lo;
			lo.size = 6;
			lo.stop = {30, {}};
			agent.optimize(w, lo, w.window_cost(), rng);
			verify_tree(net, tree);
		}
		// NLO(10, SA+5)
		{
			ct::NestedOptimizer<ct::AnnealingLocalOptimizer<>> nlo;
			nlo.size = 10;
			nlo.stop = {8, {}};
			nlo.inner.sa.stop = {300, {}};
			nlo.inner.lo.size = 5;
			nlo.inner.lo.stop = {10, {}};
			agent.optimize(w, nlo, w.window_cost(), rng);
			verify_tree(net, tree);
		}
		// NLO with Transfer objective
		{
			ct::NestedOptimizer<> nlo;
			nlo.size = 8;
			nlo.stop = {5, {}};
			nlo.transfer = ct::AllPermuteCost{50.};
			nlo.inner.size = 5;
			nlo.inner.exact.transfer = nlo.transfer;
			nlo.inner.stop = {10, {}};
			agent.optimize(w, nlo, w.window_cost(), rng);
			verify_tree(net, tree);
		}
		// NLO with Squeeze objective
		{
			ct::NestedOptimizer<> nlo;
			nlo.size = 8;
			nlo.stop = {5, {}};
			nlo.squeeze = ct::Squeeze{8., 16.};
			nlo.inner.size = 5;
			nlo.inner.exact.squeeze = nlo.squeeze;
			nlo.inner.stop = {10, {}};
			agent.optimize(w, nlo, w.window_cost(), rng);
			verify_tree(net, tree);
		}

		// Snapshot v3 write/read & duplicate roundtrip.
		{
			auto copy = tree.duplicate();
			verify_tree(net, *copy);
			near_cost(copy->contraction_cost(), tree.contraction_cost());

			std::stringstream snap;
			tree.write(snap);
			auto restored = ct::Tree<>::read(snap);
			verify_tree(net, *restored);
			near_cost(restored->contraction_cost(), tree.contraction_cost());
			require(restored->flat_edges.edge_degree == tree.flat_edges.edge_degree,
			        "snapshot v3 must preserve edge_degree");
		}

		// Slicing + CompactTree reload + slicing::add_cut/drop_cut/adjust.
		{
			const auto base = ct::slicing::measure(tree);
			ct::slicing::Settings cfg{10, 50, 20};
			const auto cut1 = ct::slicing::add_cut(net, base, cfg, rng);
			const auto cut2 = ct::slicing::add_cut(net, cut1, cfg, rng);
			require(cut2.tree.slices.size() == 2, "add_cut must add two slices");
			const auto adj = ct::slicing::adjust(net, cut2, cfg, rng);
			require(adj.total <= cut2.total + 1e-9, "adjust must not worsen total cost");
			const auto back1 = ct::slicing::drop_cut(net, adj, cfg, rng);
			require(back1.tree.slices.size() == 1, "drop_cut must remove one slice");
			for (const auto& sol : {cut1, cut2, adj, back1}) {
				ct::Tree<> check(net);
				check.load_tree(sol.tree);
				verify_tree(net, check);
				near_log(ct::cost_domain::to_log(check.contraction_cost()), sol.per_slice);
			}
		}

		// SliceAnnealingOptimizer on hypergraph.
		{
			ct::SliceAnnealingOptimizer slice_sa;
			slice_sa.num_slices = 2;
			slice_sa.rounds = 12;
			slice_sa.rotations_per_round = 100;
			const auto res = slice_sa.run(net, tree.compact_tree().contractions, rng);
			ct::Tree<> best_check(net), final_check(net);
			best_check.load_tree(res.best_tree);
			final_check.load_tree(res.final_tree);
			verify_tree(net, best_check);
			verify_tree(net, final_check);
			double mult_best = 0., mult_final = 0.;
			for (const auto& s : res.best_tree.slices) mult_best += s.log_dimension;
			for (const auto& s : res.final_tree.slices) mult_final += s.log_dimension;
			near_log(ct::cost_domain::to_log(best_check.contraction_cost()) + mult_best, res.best_log10);
			near_log(ct::cost_domain::to_log(final_check.contraction_cost()) + mult_final, res.final_log10);
		}
	}

	// End-to-end solver::solve on hypergraph (and on small n < 20 exact path).
	{
		const auto res = ct::solver::solve(net, 1.0, rng);
		ct::Tree<> check(net);
		check.load_tree(res.tree);
		verify_tree(net, check);
		near_log(ct::cost_domain::to_log(check.contraction_cost()), res.cost_log10);
	}
}

// 5. Disconnected hypergraph components with open hyperedges.
void test_disconnected_hypergraph() {
	ct::TensorNetwork net{
	    ct::TensorNetwork::Scale::linear,
	    {2, 3, 2, 4, 2},
	    {},
	    {
	        {0, 1}, {0, 2}, {0, 1, 2}, // component 1 (deg-3 hyperedge 0, deg-2 open output 1)
	        {3, 4}, {3, 4}, {3},       // component 2 (deg-3 hyperedge 3, deg-2 closed 4)
	    },
	    {1},
	};
	net.validate();
	std::default_random_engine rng(99);
	const auto res = ct::solver::solve(net, 1.0, rng, ct::PreprocessMode::none);
	ct::Tree<> check(net);
	check.load_tree(res.tree);
	verify_tree(net, check);
	near_log(ct::cost_domain::to_log(check.contraction_cost()), res.cost_log10);
}

} // namespace

int main() {
	try {
		test_io_and_basic_semantics();
		test_intermediate_limit();
		test_greedy_cap();
		test_outer_product_pruning();
		test_exact_dp_and_ordered_vs_bruteforce();
		test_reduction_theorems_and_traps();
		test_end_to_end_optimizers_and_slicing();
		test_disconnected_hypergraph();
	} catch (const std::exception& e) {
		std::cerr << "hyperedge test failed: " << e.what() << '\n';
		return 1;
	}
	return 0;
}
