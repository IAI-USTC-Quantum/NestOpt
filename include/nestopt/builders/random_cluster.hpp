#ifndef NESTOPT_BUILDERS_RANDOM_CLUSTER_HPP
#define NESTOPT_BUILDERS_RANDOM_CLUSTER_HPP

#include "nestopt/builders/exact.hpp"
#include "nestopt/builders/common.hpp"
#include <algorithm>
#include <cmath>
#include <random>
#include <utility>
#include <vector>

namespace nestopt {

// Random cluster-coarsening builder: repeatedly forms compact small clusters,
// contracts each cluster exactly, and recurses on the coarsened graph.
class RandomClusterCoarsenBuilder {
  public:
	int max_cluster_size = 4;
	double cluster_beta = 6.;
	double seed_beta = 0.5;
	double singleton_merge_beta = 100.;

	// Use option-provided defaults unless the caller overrides public fields.
	RandomClusterCoarsenBuilder() = default;

	// Build a contraction tree component-wise, then contract the components.
	template <typename NetType, typename contract_type, typename absorb_type>
	typename NetType::NodeValType run(NetType& lat, absorb_type&& absorb_fun,
	                                  contract_type&& contract_fun,
	                                  std::default_random_engine& rand) {
		typename NetType::NodeKeySetType final;
		for (const auto& p : disconnect(lat))
			final.insert(contract_component(lat, p, rand, absorb_fun, contract_fun));
		return lat.contract(final, absorb_fun, contract_fun);
	}

	template <typename NetType, typename contract_type, typename absorb_type>
	void run_first_coarsen(NetType& lat, absorb_type&& absorb_fun, contract_type&& contract_fun,
	                       std::default_random_engine& rand,
	                       std::vector<typename NetType::NodeValType>& first_coarsen_leaves) {
		first_coarsen_leaves.clear();
		for (const auto& part : disconnect(lat)) {
			if (part.size() <= static_cast<std::size_t>(final_part_size)) {
				auto coarse_node = contract_breadth_first(lat, part, rand, absorb_fun, contract_fun);
				first_coarsen_leaves.push_back(lat[coarse_node].val);
				continue;
			}

			auto clusters = make_clusters(lat, part, rand);
			if (clusters.size() >= part.size()) {
				auto coarse_node = contract_breadth_first(lat, part, rand, absorb_fun, contract_fun);
				first_coarsen_leaves.push_back(lat[coarse_node].val);
				continue;
			}

			for (auto& cluster : clusters) {
				auto coarse_node = contract_breadth_first(lat, cluster, rand, absorb_fun, contract_fun);
				first_coarsen_leaves.push_back(lat[coarse_node].val);
			}
		}
	}

  private:
	static constexpr int final_part_size = 12;

	// Grow one connected-ish cluster from a seed by adding adjacent high-weight
	// nodes sampled with cluster_beta until max_cluster_size is reached.
	template <typename NetType>
	typename NetType::NodeKeySetType grow_cluster(NetType& lat,
	                                              typename NetType::NodeKeySetType& unassigned,
	                                              std::default_random_engine& rand) {
		using NodeKeyType = typename NetType::NodeKeyType;
		using NodeKeySetType = typename NetType::NodeKeySetType;

		NodeKeySetType cluster;
		auto seed = choose_seed(lat, unassigned, rand);
		cluster.insert(seed);
		unassigned.erase(seed);

		while (!unassigned.empty() && cluster.size() < static_cast<std::size_t>(max_cluster_size)) {
			struct Candidate {
				NodeKeyType node;
				double weight;
			};
			std::vector<Candidate> candidates;
			for (const auto& p : unassigned) {
				const double weight = edge_weight_to_part(lat, p, cluster);
				if (cost_domain::has_connection(weight))
					candidates.push_back({p, weight});
			}
			if (candidates.empty())
				break;
			auto& chosen =
			    sample_by_exp_score(candidates, rand, cluster_beta,
			                        [&](const auto& candidate) { return candidate.weight; });
			cluster.insert(chosen.node);
			unassigned.erase(chosen.node);
		}

		return cluster;
	}

	// Choose the first node of a cluster. seed_beta biases toward nodes with
	// larger internal weight to the still-unassigned part; zero samples uniformly.
	template <typename NetType>
	typename NetType::NodeKeyType choose_seed(NetType& lat,
	                                          const typename NetType::NodeKeySetType& unassigned,
	                                          std::default_random_engine& rand) {
		using NodeKeyType = typename NetType::NodeKeyType;
		struct Candidate {
			NodeKeyType node;
			double weight;
		};

		std::vector<Candidate> candidates;
		candidates.reserve(unassigned.size());
		for (const auto& p : unassigned)
			candidates.push_back({p, edge_weight_to_part(lat, p, unassigned)});

		auto& chosen = sample_by_exp_score(candidates, rand, seed_beta,
		                                   [&](const auto& candidate) { return candidate.weight; });
		return chosen.node;
	}

	// Merge singleton clusters into neighboring clusters using a softmax over
	// inter-cluster edge weight; very large singleton_merge_beta approximates max.
	template <typename NetType>
	void merge_singletons(NetType& lat, std::vector<typename NetType::NodeKeySetType>& clusters,
	                      std::default_random_engine& rand) {
		using NodeKeySetType = typename NetType::NodeKeySetType;

		for (std::size_t i = 0; i < clusters.size(); ++i) {
			if (clusters[i].size() != 1)
				continue;

			struct Candidate {
				std::size_t cluster;
				double weight;
			};
			std::vector<Candidate> candidates;
			for (std::size_t j = 0; j < clusters.size(); ++j) {
				if (i == j || clusters[j].empty())
					continue;
				const double weight = edge_weight_between(lat, clusters[i], clusters[j]);
				if (cost_domain::has_connection(weight))
					candidates.push_back({j, weight});
			}
			if (!candidates.empty()) {
				const auto best =
				    sample_by_exp_score(candidates, rand, singleton_merge_beta,
				                        [&](const auto& candidate) { return candidate.weight; })
				        .cluster;
				clusters[best].insert(*clusters[i].begin());
				clusters[i].clear();
			}
		}

		std::vector<NodeKeySetType> merged;
		merged.reserve(clusters.size());
		for (auto& cluster : clusters)
			if (!cluster.empty())
				merged.push_back(std::move(cluster));
		clusters = std::move(merged);
	}

	// Partition part into one round of clusters, then eliminate singletons.
	template <typename NetType>
	std::vector<typename NetType::NodeKeySetType>
	make_clusters(NetType& lat, const typename NetType::NodeKeySetType& part,
	              std::default_random_engine& rand) {
		using NodeKeySetType = typename NetType::NodeKeySetType;

		NodeKeySetType unassigned = part;
		std::vector<NodeKeySetType> clusters;
		while (!unassigned.empty())
			clusters.push_back(grow_cluster(lat, unassigned, rand));

		merge_singletons(lat, clusters, rand);
		return clusters;
	}

	// Recursively coarsen and exact-contract clusters until the remaining part
	// is small enough for the breadth-first exact kernel.
	template <typename contract_type, typename absorb_type, typename NetType>
	typename NetType::NodeKeyType
	contract_component(NetType& lat, typename NetType::NodeKeySetType part,
	                   std::default_random_engine& rand, absorb_type&& absorb_fun,
	                   contract_type&& contract_fun) {
		if (part.size() <= static_cast<std::size_t>(final_part_size))
			return contract_breadth_first(lat, part, rand, absorb_fun, contract_fun);

		while (part.size() > static_cast<std::size_t>(final_part_size)) {
			auto clusters = make_clusters(lat, part, rand);
			if (clusters.size() >= part.size())
				break;

			typename NetType::NodeKeySetType next_part;
			for (auto& cluster : clusters) {
				auto coarse_node = contract_breadth_first(lat, cluster, rand, absorb_fun, contract_fun);
				next_part.insert(coarse_node);
			}
			part = std::move(next_part);
		}

		return contract_breadth_first(lat, part, rand, absorb_fun, contract_fun);
	}
};

} // namespace nestopt

#endif
