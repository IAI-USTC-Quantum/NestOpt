#ifndef NESTOPT_PREPROCESS_PREPROCESS_HPP
#define NESTOPT_PREPROCESS_PREPROCESS_HPP
#include <iterator>
#include <map>
#include <set>
#include <stdexcept>
#include <string_view>
#include <utility>

#include "nestopt/numeric/cost_domain.hpp"

namespace nestopt {

enum class PreprocessMode { none, bounded, unbounded };

inline constexpr std::string_view preprocess_mode_name(PreprocessMode mode) {
	switch (mode) {
	case PreprocessMode::none:
		return "none";
	case PreprocessMode::bounded:
		return "bounded";
	case PreprocessMode::unbounded:
		return "unbounded";
	}
	throw std::invalid_argument("invalid preprocessing mode");
}

inline PreprocessMode parse_preprocess_mode(std::string_view value) {
	if (value == "none")
		return PreprocessMode::none;
	if (value == "bounded")
		return PreprocessMode::bounded;
	if (value == "unbounded" || value == "aggressive")
		return PreprocessMode::unbounded;
	throw std::invalid_argument("preprocess must be none, bounded or unbounded");
}

// No-op preprocessor.
class NonPreprocess {
  public:
	// Intentionally leave the network unchanged.
	template <typename NetType, typename contract_type, typename absorb_type>
	void run(NetType& lat, absorb_type&& absorb_fun, contract_type&& contract_fun) {}
};

// Preprocessor wrapper that can exclude selected nodes from the reductions.
template <typename NodeKey> class Preprocess {
  public:
	std::set<NodeKey> avoids;
	PreprocessMode mode = PreprocessMode::unbounded;

	Preprocess() = default;
	explicit Preprocess(PreprocessMode selected_mode) : mode(selected_mode) {}
	// Keep avoid nodes out of the reducible set.
	explicit Preprocess(const std::set<NodeKey>& p,
	                    PreprocessMode selected_mode = PreprocessMode::unbounded)
	    : avoids(p), mode(selected_mode) {}

	// Run preprocessing on the allowed subnetwork.
	template <typename NetType, typename contract_type, typename absorb_type>
	void run(NetType& lat, absorb_type&& absorb_fun, contract_type&& contract_fun) {
		if (mode == PreprocessMode::none)
			return;
		typename NetType::NodeKeySetType includes;
		for (const auto [k, v] : lat)
			if (!avoids.contains(k))
				includes.insert(k);
		preprocess(lat, includes, absorb_fun, contract_fun, mode);
	}

  private:
	static bool weight_no_greater(double value, double bound) {
		constexpr double relative_tolerance = 1e-7;
		if constexpr (cost_domain::is_linear)
			return value <= bound * (1. + relative_tolerance);
		else
			return value <= bound + relative_tolerance;
	}

	static double combine_weight(double first, double second) {
		if constexpr (cost_domain::is_linear)
			return first * second;
		else
			return first + second;
	}

	template <typename EdgeType, typename Key>
	static bool edge_contains_node(const EdgeType& edge, const Key& key) {
		for (const auto& ep : edge)
			if (ep->second.node_itr->first == key)
				return true;
		return false;
	}

	// For hyperedges as well as binary edges, |AB| <= |B| iff q_new <= p_close,
	// where p_close is the product of degree-2 closed bonds between A and B and
	// q_new is the product of legs of A that do not touch B.
	template <typename NetType>
	static std::pair<bool, typename NetType::IterNode> search_unbounded(
	    NetType& lat, typename NetType::IterNode& it, const typename NetType::NodeKeySetType& part) {
		using Key = typename NetType::NodeKeyType;
		using Less = typename NetType::TraitType::nodekey_less;
		std::map<Key, typename NetType::IterNode, Less> candidates;
		for (auto& [k, e] : it->second.inds) {
			if (e.edge_size() < 2)
				continue;
			for (const auto& ep : e.edge()) {
				const auto nb_it = ep->second.node_itr;
				if (nb_it != it && part.contains(nb_it->first))
					candidates.emplace(nb_it->first, nb_it);
			}
		}
		for (const auto& [nb_key, nb_it] : candidates) {
			double p_close = cost_domain::weight_identity();
			double q_new = cost_domain::weight_identity();
			for (const auto& [k, e] : it->second.inds) {
				if (e.edge_size() == 2 && !e.is_open_edge() && e.nb_key() == nb_key) {
					cost_domain::accumulate_weight(p_close, e.val);
				} else if (!edge_contains_node(e.edge(), nb_key)) {
					cost_domain::accumulate_weight(q_new, e.val);
				}
			}
			if (weight_no_greater(q_new, p_close))
				return {true, nb_it};
		}
		return {false, it};
	}

	// Connected reduction for binary edges and hyperedges:
	// Absorbing A into neighbor B preserves optimality up to the forced cost K
	// among connected trees when:
	//   1. All endpoints of A's incident edges lie in part (and no self-loops),
	//   2. A and B share at least one connected (non-unit) edge,
	//   3. |AB| <= |B|, i.e., q_new(A, B) <= p_close(A, B), and
	//   4. Every pair of distinct connected neighbors u, v in N(A) \ {B} shares
	//      a connected edge incident to A (so removing A cannot disconnect any
	//      connected subset S containing A and not B).
	// On binary networks this reduces identically to A having 1 or 2 neighbors.
	template <typename NetType>
	static std::pair<bool, typename NetType::IterNode> search_bounded(
	    NetType& lat, typename NetType::IterNode& it,
	    const typename NetType::NodeKeySetType& part) {
		using Key = typename NetType::NodeKeyType;
		using Less = typename NetType::TraitType::nodekey_less;
		std::map<Key, typename NetType::IterNode, Less> connected_neighbors;
		std::vector<const typename NetType::EdgeType*> connected_edges;
		for (auto& [key, edge] : it->second.inds) {
			if (edge.edge_size() == 1)
				continue;
			const bool is_connected = cost_domain::has_connection(edge.val);
			if (is_connected)
				connected_edges.push_back(&(*edge.edge_itr));
			int self_count = 0;
			for (const auto& ep : edge.edge()) {
				const auto nb_it = ep->second.node_itr;
				if (nb_it == it) {
					if (++self_count > 1)
						return {false, it};
					continue;
				}
				if (!part.contains(nb_it->first))
					return {false, it};
				if (is_connected)
					connected_neighbors.emplace(nb_it->first, nb_it);
			}
		}
		if (connected_neighbors.empty())
			return {false, it};

		auto rest_is_clique = [&](const Key& target) -> bool {
			if (connected_neighbors.size() <= 2)
				return true;
			// Fast path: a single non-unit hyperedge on A contains all of N(A) \ {target}.
			for (const auto* e : connected_edges) {
				bool covers_all = true;
				for (const auto& [u, u_it] : connected_neighbors) {
					if (u == target)
						continue;
					if (!edge_contains_node(*e, u)) {
						covers_all = false;
						break;
					}
				}
				if (covers_all)
					return true;
			}
			// General check: every pair u, v in N(A) \ {target} shares some connected edge on A.
			for (auto u_it = connected_neighbors.begin(); u_it != connected_neighbors.end(); ++u_it) {
				if (u_it->first == target)
					continue;
				for (auto v_it = std::next(u_it); v_it != connected_neighbors.end(); ++v_it) {
					if (v_it->first == target)
						continue;
					bool linked = false;
					for (const auto* e : connected_edges) {
						if (edge_contains_node(*e, u_it->first) && edge_contains_node(*e, v_it->first)) {
							linked = true;
							break;
						}
					}
					if (!linked)
						return false;
				}
			}
			return true;
		};

		bool found = false;
		typename NetType::IterNode best_target = it;
		double best_cost = 0.;
		for (const auto& [nb_key, nb_it] : connected_neighbors) {
			double p_close = cost_domain::weight_identity();
			double q_new = cost_domain::weight_identity();
			for (const auto& [key, edge] : it->second.inds) {
				if (edge.edge_size() == 2 && !edge.is_open_edge() && edge.nb_key() == nb_key) {
					cost_domain::accumulate_weight(p_close, edge.val);
				} else if (!edge_contains_node(edge.edge(), nb_key)) {
					cost_domain::accumulate_weight(q_new, edge.val);
				}
			}
			if (!weight_no_greater(q_new, p_close))
				continue;
			if (!rest_is_clique(nb_key))
				continue;
			// Monotone proxy for one-step FLOP cost |B| * q_new; keep deterministic map order on ties.
			const double step_cost = combine_weight(nb_it->second.val->val.this_weight, q_new);
			if (!found || step_cost < best_cost) {
				found = true;
				best_target = nb_it;
				best_cost = step_cost;
			}
		}
		return {found, best_target};
	}

	// Repeatedly apply the selected contractions to a fixed allowed node set.
	template <typename contract_type, typename absorb_type, typename NetType>
	static void preprocess(NetType& lat, const typename NetType::NodeKeySetType& part,
	                       absorb_type&& absorb_fun, contract_type&& contract_fun,
	                       PreprocessMode mode) {

		bool perform = true;
		while (perform) {
			perform = false;
			for (auto& p : part) {
				auto site_it = lat.find(p);
				if (site_it != lat.end()) {
					auto [succ, nb_it] = mode == PreprocessMode::bounded ?
					                             search_bounded<NetType>(lat, site_it, part) :
					                             search_unbounded<NetType>(lat, site_it, part);
					if (succ) {
						perform = true;
						if (mode == PreprocessMode::bounded)
							lat.absorb(nb_it, site_it, absorb_fun, contract_fun);
						else
							lat.absorb(site_it, nb_it, absorb_fun, contract_fun);
					}
				}
			}
		}
	}
};

} // namespace nestopt
#endif
