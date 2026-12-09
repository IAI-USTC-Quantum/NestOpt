#ifndef NESTOPT_NETWORK_TENSOR_NETWORK_HPP
#define NESTOPT_NETWORK_TENSOR_NETWORK_HPP

#include <cmath>
#include <cstddef>
#include <iomanip>
#include <istream>
#include <limits>
#include <ostream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace nestopt {

struct TensorNetwork {
	enum class Scale { linear, log };
	using NodeKeyType = int;
	using EdgeKeyType = int;

	Scale type = Scale::linear;
	std::vector<int> bond_dimensions;
	std::vector<double> log_bond_dimensions;
	std::vector<std::vector<int>> node_indices;
	// Optional: bonds kept open in the final output (in addition to degree-1 dangling legs).
	// Allows open output hyperedges that touch two or more tensors.
	std::vector<int> output_indices;

	std::size_t node_count() const noexcept { return node_indices.size(); }
	std::size_t bond_count() const noexcept {
		return type == Scale::linear ? bond_dimensions.size() : log_bond_dimensions.size();
	}

	void validate() const {
		if (node_indices.empty())
			throw std::invalid_argument("tensor network must contain at least one node");
		if (type != Scale::linear && type != Scale::log)
			throw std::invalid_argument("unknown tensor network scale");
		if (node_count() > std::numeric_limits<int>::max() || bond_count() > std::numeric_limits<int>::max())
			throw std::invalid_argument("tensor network ids must fit in int");
		if (type == Scale::linear) {
			if (!log_bond_dimensions.empty())
				throw std::invalid_argument("linear scale requires an empty log_bond_dimensions");
			for (const int dimension : bond_dimensions)
				if (dimension < 1)
					throw std::invalid_argument("bond dimensions must be positive integers");
		} else {
			if (!bond_dimensions.empty())
				throw std::invalid_argument("log scale requires an empty bond_dimensions");
			for (const double dimension : log_bond_dimensions)
				if (!std::isfinite(dimension) || dimension < 0.)
					throw std::invalid_argument("log10 bond dimensions must be finite and nonnegative");
		}
		std::vector<int> last_node(bond_count(), -1);
		std::vector<int> occurrences(bond_count(), 0);
		for (int node = 0; node < static_cast<int>(node_count()); ++node) {
			for (const int bond : node_indices[node]) {
				if (bond < 0 || static_cast<std::size_t>(bond) >= bond_count())
					throw std::invalid_argument("node index refers to an invalid bond id");
				if (last_node[bond] == node)
					throw std::invalid_argument("a bond cannot occur twice on the same node");
				++occurrences[bond];
				last_node[bond] = node;
			}
		}
		for (const auto count : occurrences)
			if (count == 0)
				throw std::invalid_argument("a bond must occur on at least one node");
		std::vector<unsigned char> seen_output(bond_count(), 0);
		for (const int bond : output_indices) {
			if (bond < 0 || static_cast<std::size_t>(bond) >= bond_count())
				throw std::invalid_argument("output index refers to an invalid bond id");
			if (seen_output[bond])
				throw std::invalid_argument("output indices must not contain duplicates");
			seen_output[bond] = 1;
		}
	}
};

// One dimension per line, then one node per line: index count followed by bond ids.
inline std::ostream& operator<<(std::ostream& os, const TensorNetwork& network) {
	network.validate();
	const auto flags = os.flags();
	const auto precision = os.precision();
	os << std::dec << std::defaultfloat << std::setprecision(std::numeric_limits<double>::max_digits10);
	os << (network.type == TensorNetwork::Scale::linear ? "linear scale\n" : "log scale\n");
	os << network.bond_count() << '\n';
	if (network.type == TensorNetwork::Scale::linear) {
		for (const auto dimension : network.bond_dimensions)
			os << dimension << '\n';
	} else {
		for (const auto dimension : network.log_bond_dimensions)
			os << dimension << '\n';
	}
	os << network.node_count() << '\n';
	for (const auto& indices : network.node_indices) {
		os << indices.size();
		for (const int bond : indices)
			os << ' ' << bond;
		os << '\n';
	}
	if (!network.output_indices.empty()) {
		os << "outputs " << network.output_indices.size();
		for (const int bond : network.output_indices)
			os << ' ' << bond;
		os << '\n';
	}
	os.flags(flags);
	os.precision(precision);
	return os;
}

inline std::istream& operator>>(std::istream& is, TensorNetwork& network) {
	TensorNetwork parsed;
	std::string type, scale;
	if (!(is >> type >> scale))
		return is;
	if (scale != "scale" || (type != "linear" && type != "log")) {
		is.setstate(std::ios::failbit);
		return is;
	}
	parsed.type = type == "linear" ? TensorNetwork::Scale::linear : TensorNetwork::Scale::log;
	int bonds = 0;
	if (!(is >> bonds) || bonds < 0) {
		is.setstate(std::ios::failbit);
		return is;
	}
	for (int bond = 0; bond < bonds; ++bond) {
		if (parsed.type == TensorNetwork::Scale::linear) {
			int dimension;
			if (!(is >> dimension))
				return is;
			parsed.bond_dimensions.push_back(dimension);
		} else {
			double dimension;
			if (!(is >> dimension))
				return is;
			parsed.log_bond_dimensions.push_back(dimension);
		}
	}
	int nodes = 0;
	if (!(is >> nodes) || nodes < 0) {
		is.setstate(std::ios::failbit);
		return is;
	}
	for (int node = 0; node < nodes; ++node) {
		int count = 0;
		if (!(is >> count) || count < 0 || count > bonds) {
			is.setstate(std::ios::failbit);
			return is;
		}
		auto& indices = parsed.node_indices.emplace_back();
		for (int index = 0; index < count; ++index) {
			int bond;
			if (!(is >> bond))
				return is;
			indices.push_back(bond);
		}
	}
	if (!is.eof())
		is >> std::ws;
	if (!is.eof()) {
		std::string tag;
		int out_count = 0;
		if (!(is >> tag) || tag != "outputs" || !(is >> out_count) || out_count < 0 || out_count > bonds) {
			is.setstate(std::ios::failbit);
			return is;
		}
		parsed.output_indices.reserve(out_count);
		for (int i = 0; i < out_count; ++i) {
			int bond;
			if (!(is >> bond))
				return is;
			parsed.output_indices.push_back(bond);
		}
	}
	try {
		parsed.validate();
	} catch (const std::invalid_argument&) {
		is.setstate(std::ios::failbit);
		return is;
	}
	network = std::move(parsed);
	return is;
}

} // namespace nestopt

#endif
