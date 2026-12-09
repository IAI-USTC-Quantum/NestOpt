#ifndef NESTOPT_BUILDERS_GREEDY_HPP
#define NESTOPT_BUILDERS_GREEDY_HPP

#include "nestopt/numeric/cost_domain.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <functional>
#include <map>
#include <numbers>
#include <queue>
#include <random>
#include <stdexcept>
#include <tuple>
#include <utility>
#include <vector>

namespace nestopt {

// Size-based greedy construction, optionally perturbed by Gumbel noise.
// Cotengra GreedyOptimizer scoring and cotengrust 0.2.1 candidate rules.
class GreedyBuilder {
  public:
	double costmod = 1.;
	double temperature = 0.;

	void validate() const {
		const auto finite = [](double value) {
			return (std::bit_cast<std::uint64_t>(value) & 0x7ff0000000000000ULL) != 0x7ff0000000000000ULL;
		};
		if (!finite(costmod) || costmod <= 0.)
			throw std::invalid_argument("greedy costmod must be finite and positive");
		if (!finite(temperature) || temperature < 0.)
			throw std::invalid_argument("greedy temperature must be finite and nonnegative");
	}

	template <typename NetType, typename contract_type, typename absorb_type>
	typename NetType::NodeValType run(NetType& lat, absorb_type&& absorb_fun,
	                                  contract_type&& contract_fun,
	                                  std::default_random_engine& rand) const {
		validate();
		if (lat.empty())
			throw std::invalid_argument("greedy builder requires a nonempty network");
		using Key = typename NetType::NodeKeyType;
		struct Node {
			Key key;
			double log_size;
			std::size_t version = 0;
			bool active = true;
		};
		std::vector<Node> nodes;
		nodes.reserve(lat.size());
		std::map<Key, std::size_t, typename NetType::key_compare> slots(lat.key_comp());
		for (const auto& [key, node] : lat) {
			for (const auto& [ind_key, ind] : node.inds) {
				int self_count = 0;
				for (const auto& ep : ind.edge())
					if (ep->second.node_itr->first == key && ++self_count > 1)
						throw std::invalid_argument("greedy builder does not support self-loops");
			}
			slots.emplace(key, nodes.size());
			nodes.push_back({key, tensor_log_size(node)});
		}

		std::vector<Candidate> queue;
		std::size_t serial = 0;
		const double log_costmod = std::log(costmod);
		auto valid = [&](const Candidate& candidate) {
			return nodes[candidate.a].active && nodes[candidate.b].active &&
			       nodes[candidate.a].version == candidate.a_version &&
			       nodes[candidate.b].version == candidate.b_version;
		};
		auto enqueue_neighbors = [&](std::size_t a, bool initial) {
			std::map<std::size_t, std::pair<double, std::size_t>> shared;
			for (const auto& [key, ind] : lat.at(nodes[a].key).inds) {
				if (ind.edge_size() < 2 || !cost_domain::has_connection(ind.val))
					continue;
				// A closed binary bond removes 2*ln(d) from |A|*|B|; a surviving hyperedge removes 1*ln(d).
				const bool closes = ind.edge_size() == 2 && !ind.is_open_edge();
				const double reduction = (closes ? 2. : 1.) * edge_log_size(ind.val);
				for (const auto& ep : ind.edge()) {
					const auto& nb_key = ep->second.node_itr->first;
					if (nb_key == nodes[a].key)
						continue;
					const auto b = slots.at(nb_key);
					if (!initial || a < b) {
						shared[b].first += reduction;
						++shared[b].second;
					}
				}
			}
			for (const auto& [b, bond] : shared) {
				const auto [log_reduction, multiplicity] = bond;
				const double log_result = nodes[a].log_size + nodes[b].log_size - log_reduction;
				// Rust initially samples once per bond, then once per distinct new neighbor.
				for (std::size_t i = 0; i < (initial ? multiplicity : 1); ++i) {
					const auto [sign, score] = priority(nodes[a].log_size, nodes[b].log_size,
					                                    log_result, log_costmod, rand);
					queue.push_back({{sign, score, serial++}, a, b, nodes[a].version, nodes[b].version});
					std::push_heap(queue.begin(), queue.end(), Later{});
				}
			}
		};
		auto merge = [&](std::size_t a, std::size_t b) {
			if (b < a)
				std::swap(a, b);
			lat.absorb(nodes[a].key, nodes[b].key, absorb_fun, contract_fun);
			++nodes[a].version;
			nodes[b].active = false;
			// Recompute from the remaining legs rather than accumulating cancellation error.
			nodes[a].log_size = tensor_log_size(lat.at(nodes[a].key));
			return a;
		};

		for (std::size_t i = 0; i < nodes.size(); ++i)
			enqueue_neighbors(i, true);
		std::size_t cleanup_threshold = std::max<std::size_t>(4096, 2 * queue.size());
		while (!queue.empty()) {
			std::pop_heap(queue.begin(), queue.end(), Later{});
			const auto candidate = queue.back();
			queue.pop_back();
			if (!valid(candidate))
				continue;
			enqueue_neighbors(merge(candidate.a, candidate.b), false);
			if (queue.size() > cleanup_threshold) {
				std::erase_if(queue, [&](const Candidate& item) { return !valid(item); });
				std::make_heap(queue.begin(), queue.end(), Later{});
				cleanup_threshold = std::max<std::size_t>(4096, 2 * queue.size());
			}
		}

		// No connected pairs remain: join component outputs from smallest to largest.
		using Output = std::pair<double, std::size_t>;
		std::priority_queue<Output, std::vector<Output>, std::greater<Output>> outputs;
		for (std::size_t i = 0; i < nodes.size(); ++i)
			if (nodes[i].active)
				outputs.emplace(nodes[i].log_size, i);
		while (outputs.size() > 1) {
			const auto a = outputs.top().second;
			outputs.pop();
			const auto b = outputs.top().second;
			outputs.pop();
			const auto survivor = merge(a, b);
			outputs.emplace(nodes[survivor].log_size, survivor);
		}
		return lat.at(nodes[outputs.top().second].key).val;
	}

  private:
	struct Candidate {
		std::tuple<int, double, std::size_t> priority;
		std::size_t a, b, a_version, b_version;
	};
	struct Later {
		bool operator()(const Candidate& a, const Candidate& b) const { return a.priority > b.priority; }
	};

	static double edge_log_size(double weight) {
		return std::numbers::ln10 * cost_domain::weight_score_to_log(weight);
	}
	template <typename Node> static double tensor_log_size(const Node& node) {
		double result = 0.;
		for (const auto& [key, ind] : node.inds)
			result += edge_log_size(ind.val);
		return result;
	}

	std::pair<int, double> priority(double a, double b, double ab, double log_costmod,
	                                std::default_random_engine& rand) const {
		// s = S_ab / costmod - costmod * (S_a + S_b), stored as sign and ln|s|.
		const double added = ab - log_costmod;
		const double removed = log_costmod + std::max(a, b) + std::log1p(std::exp(-std::abs(a - b)));
		// Nearly equal terms must cancel to zero before taking ln|s|.
		// This log-ratio tolerance corresponds to a relative cancellation of 1e-12.
		const double delta = added - removed;
		const int sign = (delta > 1e-12) - (delta < -1e-12);
		const double log_magnitude = sign == 0 ? 0. :
		    std::max(added, removed) + std::log(-std::expm1(-std::abs(added - removed)));
		if (temperature == 0.)
			return {sign, sign * log_magnitude};
		// A candidate keeps its perturbation until either endpoint is merged.
		double u;
		do {
			u = std::uniform_real_distribution<double>(0., 1.)(rand);
		} while (u <= 0. || u >= 1.);
		return {0, sign * log_magnitude + temperature * std::log(-std::log(u))};
	}
};

} // namespace nestopt

#endif
