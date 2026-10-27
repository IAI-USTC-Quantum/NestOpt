#ifndef NESTOPT_BUILDERS_RANDOM_PARTITION_HPP
#define NESTOPT_BUILDERS_RANDOM_PARTITION_HPP

#include "nestopt/builders/exact.hpp"
#include "nestopt/builders/common.hpp"
#include <algorithm>
#include <cmath>
#include <random>
#include <utility>
#include <vector>

namespace nestopt {

// Random recursive partition builder: split a connected part into a few
// random blocks, refine by stronger cross-block edges, then recurse.
class RandomPartitionBuilder {
  public:
	int split_parts = 4;
	double beta = 10.;

	// Public fields can override these defaults.
	RandomPartitionBuilder() = default;

	// Build a contraction tree component-wise, then contract the components.
	template <typename NetType, typename contract_type, typename absorb_type>
	typename NetType::NodeValType run(NetType& lat, absorb_type&& absorb_fun,
	                                  contract_type&& contract_fun,
	                                  std::default_random_engine& rand) {
		typename NetType::NodeKeySetType final;
		for (const auto& p : disconnect(lat))
			final.insert(contract_part_connected(lat, p, rand, absorb_fun, contract_fun));
		return lat.contract(final, absorb_fun, contract_fun);
	}

  private:
	static constexpr int small_part_size = 12;
	static constexpr int refinement_rounds = 4;
	static constexpr double refinement_tie_tolerance = 1e-5;

	// Create one randomized multiway split by seeding blocks and growing them
	// with edge-weight softmax choices; unconnected leftovers become a block.
	template <typename NetType>
	std::vector<typename NetType::NodeKeySetType>
	random_split_once(NetType& lat, const typename NetType::NodeKeySetType& part,
	                  std::default_random_engine& rand) {
		using NodeKeyType = typename NetType::NodeKeyType;
		using NodeKeySetType = typename NetType::NodeKeySetType;

		const int seed_count = split_parts;

		std::vector<NodeKeyType> nodes(part.begin(), part.end());
		std::shuffle(nodes.begin(), nodes.end(), rand);

		std::vector<NodeKeySetType> blocks(seed_count);
		NodeKeySetType unassigned;
		for (int i = 0; i < seed_count; ++i)
			blocks[i].insert(nodes[i]);
		for (std::size_t i = seed_count; i < nodes.size(); ++i)
			unassigned.insert(nodes[i]);

		while (!unassigned.empty()) {
			struct Candidate {
				NodeKeyType node;
				double weight;
			};

			bool changed = false;
			std::vector<std::size_t> order(blocks.size());
			for (std::size_t i = 0; i < order.size(); ++i)
				order[i] = i;
			std::shuffle(order.begin(), order.end(), rand);

			for (const auto& block : order) {
				std::vector<Candidate> candidates;
				candidates.reserve(unassigned.size());
				for (const auto& p : unassigned) {
					const double weight = edge_weight_to_part(lat, p, blocks[block]);
					if (cost_domain::has_connection(weight))
						candidates.push_back({p, weight});
				}

				if (candidates.empty())
					continue;

				auto& chosen =
				    sample_by_exp_score(candidates, rand, beta,
				                        [&](const auto& candidate) { return candidate.weight; });
				blocks[block].insert(chosen.node);
				unassigned.erase(chosen.node);
				changed = true;
				if (unassigned.empty())
					break;
			}

			if (!changed)
				break;
		}

		if (!unassigned.empty()) {
			NodeKeySetType rest;
			for (const auto& p : unassigned)
				rest.insert(p);
			blocks.push_back(std::move(rest));
		}

		std::vector<NodeKeySetType> non_empty;
		non_empty.reserve(blocks.size());
		for (auto& block : blocks)
			if (!block.empty())
				non_empty.push_back(std::move(block));

		return non_empty;
	}

	// Move nodes to a different block only when that block has strictly stronger
	// incident edge weight; near ties are randomized within tolerance.
	template <typename NetType>
	void refine_split(NetType& lat, std::vector<typename NetType::NodeKeySetType>& parts,
	                  std::default_random_engine& rand) {
		using NodeKeyType = typename NetType::NodeKeyType;
		struct Entry {
			NodeKeyType node;
			std::size_t part;
		};

		auto distribution = std::uniform_real_distribution<double>(0., 1.);
		for (int round = 0; round < refinement_rounds; ++round) {
			std::vector<Entry> entries;
			for (std::size_t i = 0; i < parts.size(); ++i)
				for (const auto& p : parts[i])
					entries.push_back({p, i});
			std::shuffle(entries.begin(), entries.end(), rand);

			bool changed = false;
			for (const auto& entry : entries) {
				std::size_t from = parts.size();
				for (std::size_t i = 0; i < parts.size(); ++i)
					if (parts[i].contains(entry.node)) {
						from = i;
						break;
					}
				if (from == parts.size() || parts[from].size() <= 2)
					continue;

				const double own_weight = edge_weight_to_part(lat, entry.node, parts[from]);
				const double own_weight_log =
				    cost_domain::weight_score_to_log(own_weight);
				std::size_t best = parts.size();
				double best_weight = -1.;
				double best_weight_log = -1.;
				std::vector<std::size_t> tied_best;
				for (std::size_t to = 0; to < parts.size(); ++to) {
					if (to == from)
						continue;
					const double weight = edge_weight_to_part(lat, entry.node, parts[to]);
					const double weight_log =
					    cost_domain::weight_score_to_log(weight);
					if (weight_log > best_weight_log + refinement_tie_tolerance) {
						best = to;
						best_weight = weight;
						best_weight_log = weight_log;
						tied_best.clear();
						tied_best.push_back(to);
					} else if (weight_log + refinement_tie_tolerance >= best_weight_log) {
						tied_best.push_back(to);
					}
				}

				if (tied_best.size() > 1) {
					auto best_distribution =
					    std::uniform_int_distribution<std::size_t>(0, tied_best.size() - 1);
					best = tied_best[best_distribution(rand)];
				} else if (!tied_best.empty()) {
					best = tied_best.front();
				}

				if (best == parts.size() ||
				    !cost_domain::has_connection(best_weight))
					continue;
				if (best_weight_log <= own_weight_log + refinement_tie_tolerance)
					continue;

				parts[from].erase(entry.node);
				parts[best].insert(entry.node);
				changed = true;
			}

			if (!changed)
				break;
		}
	}

	// Produce a connected split: random grow, local refine, then connectivity
	// cleanup because refinement can disconnect a block.
	template <typename NetType>
	std::vector<typename NetType::NodeKeySetType>
	random_split(NetType& lat, const typename NetType::NodeKeySetType& part,
	             std::default_random_engine& rand) {
		auto connected_parts = disconnect(lat, random_split_once(lat, part, rand));
		refine_split(lat, connected_parts, rand);
		return disconnect(lat, connected_parts);
	}

	// Recursively split and exact-contract subparts until each part is small.
	template <typename contract_type, typename absorb_type, typename NetType>
	typename NetType::NodeKeyType
	contract_part_connected(NetType& lat, const typename NetType::NodeKeySetType& part,
	                        std::default_random_engine& rand, absorb_type&& absorb_fun,
	                        contract_type&& contract_fun) {
		if (part.size() <= static_cast<std::size_t>(small_part_size))
			return contract_breadth_first(lat, part, rand, absorb_fun, contract_fun);

		auto subparts = random_split(lat, part, rand);

		typename NetType::NodeKeySetType new_part;
		for (auto& p : subparts)
			new_part.insert(contract_part_connected(lat, p, rand, absorb_fun, contract_fun));
		return contract_part_connected(lat, new_part, rand, absorb_fun, contract_fun);
	}
};

} // namespace nestopt

#endif
