#ifndef NESTOPT_BUILDERS_COMMON_HPP
#define NESTOPT_BUILDERS_COMMON_HPP

#include "nestopt/numeric/cost_domain.hpp"

#include <algorithm>
#include <cmath>
#include <random>
#include <vector>

namespace nestopt {

// DFS helper restricted to a specified node set.
template <typename NetType>
void get_component(typename NetType::NodeType& n, const typename NetType::NodeKeySetType& part,
                   typename NetType::NodeKeySetType& treated,
                   typename NetType::NodeKeySetType& component) {
	treated.insert(n.key);
	component.insert(n.key);
	for (auto& eg : n.inds)
		if (eg.second.edge_size() == 2 && cost_domain::has_connection(eg.second.val) && part.contains(eg.second.nb_key()) &&
		    !treated.contains(eg.second.nb_key()))
			get_component<NetType>(eg.second.nb_node()->second, part, treated, component);
}

// Split old_parts into connected components under the current network edges.
template <typename NetType>
std::vector<typename NetType::NodeKeySetType>
disconnect(NetType& lat, const std::vector<typename NetType::NodeKeySetType>& old_parts) {

	typename NetType::NodeKeySetType treated;
	std::vector<typename NetType::NodeKeySetType> newparts;
	for (auto& part : old_parts)
		for (auto& p : part)
			if (!treated.contains(p)) {
				newparts.push_back({});
				get_component<NetType>(lat[p], part, treated, newparts.back());
			}
	return newparts;
}
// Split the whole network into connected components.
template <typename NetType> std::vector<typename NetType::NodeKeySetType> disconnect(NetType& lat) {

	std::vector<typename NetType::NodeKeySetType> old_parts(1);
	for (auto& [k, v] : lat)
		old_parts[0].insert(k);
	return disconnect(lat, old_parts);
}

// Sum edge weights from one node to nodes inside part.
template <typename NetType>
double edge_weight_to_part(NetType& lat, const typename NetType::NodeKeyType& node,
                           const typename NetType::NodeKeySetType& part) {
	double result = cost_domain::weight_identity();
	for (const auto& ind : lat[node].inds)
		if (ind.second.edge_size() == 2 && part.contains(ind.second.nb_key()))
			cost_domain::accumulate_weight(result, ind.second.val);
	return result;
}

// Sum all binary edge weights crossing from left to right.
template <typename NetType>
double edge_weight_between(NetType& lat, const typename NetType::NodeKeySetType& left,
                           const typename NetType::NodeKeySetType& right) {
	double result = cost_domain::weight_identity();
	for (const auto& p : left)
		for (const auto& ind : lat[p].inds)
			if (ind.second.edge_size() == 2 && right.contains(ind.second.nb_key()))
				cost_domain::accumulate_weight(result, ind.second.val);
	return result;
}

// Sample one element proportionally to get_value(element). Weights should be
// nonnegative; the final fallback handles roundoff at the upper edge.
template <typename ContainerType, typename GetValueType>
const typename ContainerType::value_type&
sample_by_weight(ContainerType& samples, std::default_random_engine& R, GetValueType&& get_value) {

	auto distribution = std::uniform_real_distribution<double>(0., 1.);
	double total_weight = 0.;
	for (auto& n : samples)
		total_weight += get_value(n);
	double cumu_possi = 0.;
	double possi = distribution(R) * total_weight;
	for (auto& n : samples)
		if ((cumu_possi += get_value(n)) >= possi)
			return n;

	return *samples.rbegin();
}

// Stable softmax sampler over scores. Scores are shifted by the max score to
// avoid overflow; beta controls greediness.
template <typename ContainerType, typename GetScoreType>
const typename ContainerType::value_type&
sample_by_exp_score(ContainerType& samples, std::default_random_engine& R, double beta,
                    GetScoreType&& get_score) {

	const auto max_it =
	    std::max_element(samples.begin(), samples.end(), [&](auto& left, auto& right) {
		    return get_score(left) < get_score(right);
	    });
	const double max_score = cost_domain::weight_score_to_log(get_score(*max_it));
	return sample_by_weight(samples, R, [&](auto& sample) {
		const double score = cost_domain::weight_score_to_log(get_score(sample));
		return std::exp(beta * (score - max_score)) + 1e-300;
	});
}

} // namespace nestopt

#endif
