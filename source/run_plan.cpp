#include "nestopt/plan/plan.hpp"
#include <cstdio>
#include <fstream>
#include <iostream>
#include <optional>
#include <sstream>
#include <string_view>
#include <vector>

namespace pl = nestopt::planning;
namespace {
using Stream = std::ostream;
void json(Stream& out, int n) { out << n; }
void json(Stream& out, const pl::Count& n) { out << n; }
template<class T> void json(Stream& out, const std::vector<T>& values) {
	out << '[';
	for (std::size_t i = 0; i < values.size(); ++i) {
		if (i) out << ',';
		json(out, values[i]);
	}
	out << ']';
}
void json(Stream& out, const pl::Load& p) {
	out << "{\"op\":\"load\",\"tensor\":" << p.tensor << '}';
}
void json(Stream& out, const pl::Permute& p) {
	out << "{\"op\":\"permute\",\"tensor\":" << p.tensor << ",\"order\":";
	json(out, p.order);
	out << ",\"copy\":" << (p.copy ? "true" : "false") << '}';
}
void json(Stream& out, const pl::Contract& p, bool batched) {
	out << "{\"op\":\"contract\",\"left\":" << p.left << ",\"right\":" << p.right << ",\"out\":" << p.out;
	if (batched) out << ",\"b\":" << p.b;
	out << ",\"m\":" << p.m << ",\"k\":" << p.k << ",\"n\":" << p.n << ",\"out_shape\":";
	json(out, p.shape); out << '}';
}
void write_plan(Stream& out, const pl::ExecutionPlan& p) {
	const bool batched = p.has_hyperedges;
	out << "{\n  \"schema\": \"" << (batched ? "fixed-tree-gemm-v4" : "fixed-tree-gemm-v3")
	    << "\",\n  \"packing_policy\": \"free-copy-nodes\"";
	out << ",\n  \"input_mode\": \"" << (p.input_mode == pl::InputMode::resident ? "resident" : "on_demand") << '"';
	if (batched)
		out << ",\n  \"batch_layout\": \""
		    << (p.batch_layout == pl::BatchLayout::strided ? "strided" : "outermost") << '"';
	auto field = [&](const char* key, const auto& value) {
		out << ",\n  \"" << key << "\": ";
		json(out, value);
	};
	field("dimensions", p.dimensions); field("raw_legs", p.raw_legs);
	field("raw_shapes", p.raw_shapes); field("leaf_axes", p.leaf_axes);
	field("slice_bonds", p.slice_bonds); field("sum_slice_bonds", p.sum_slice_bonds);
	field("output_slice_bonds", p.output_slice_bonds); field("sectors", p.sectors);
	field("output_axes", p.output_axes);
	field("multiplications", p.multiplications); field("copied_elements_per_slice", p.copied_elements_per_slice);
	field("peak_elements", p.peak_elements);
	out << ",\n  \"steps\": [";
	for (std::size_t i = 0; i < p.steps.size(); ++i) {
		out << (i ? ",\n    " : "\n    ");
		std::visit([&](const auto& op) {
			if constexpr (std::is_same_v<std::decay_t<decltype(op)>, pl::Contract>)
				json(out, op, batched);
			else
				json(out, op);
		}, p.steps[i]);
	}
	out << "\n  ]\n}\n";
}
template<class T> T read(const char* path) {
	std::ifstream in(path);
	T value;
	if (!(in >> value)) throw std::invalid_argument(std::string("cannot read ") + path);
	std::string trailing;
	if (in >> trailing) throw std::invalid_argument(std::string("unexpected trailing data in ") + path);
	return value;
}
constexpr const char* usage =
    "Usage: nestopt-plan [--input-mode on_demand|resident] [--batch-layout outermost|strided] NETWORK INPUT.tree [OUTPUT.json]\n";
}

int main(int argc, char** argv) try {
	std::vector<const char*> paths;
	std::optional<pl::InputMode> mode;
	std::optional<pl::BatchLayout> batch_layout;
	bool options = true;
	for (int i = 1; i < argc; ++i) {
		const std::string_view arg(argv[i]);
		if (options && arg == "--") { options = false; continue; }
		if (options && (arg == "--help" || arg == "-h")) {
			std::cout << usage << "Schedule index permutations and (batched) matrix products for a fixed tree.\n"
			          << "on_demand (default): load input slices as needed; resident: keep all original inputs in memory.\n"
			          << "outermost (default): require batch axes outermost for zero-copy views; strided: also allow strided-batch views.\n"
			          << "Writes plan metadata followed by executable steps to a new JSON file or standard output.\n";
			return 0;
		}
		if (options && (arg == "--input-mode" || arg.starts_with("--input-mode="))) {
			if (mode) throw std::invalid_argument("--input-mode can only be specified once");
			if (arg == "--input-mode" && ++i == argc) throw std::invalid_argument("missing --input-mode value");
			const auto value = arg == "--input-mode" ? std::string_view(argv[i]) : arg.substr(arg.find('=') + 1);
			if (value == "on_demand") mode = pl::InputMode::on_demand;
			else if (value == "resident") mode = pl::InputMode::resident;
			else throw std::invalid_argument("--input-mode must be on_demand or resident");
		} else if (options && (arg == "--batch-layout" || arg.starts_with("--batch-layout="))) {
			if (batch_layout) throw std::invalid_argument("--batch-layout can only be specified once");
			if (arg == "--batch-layout" && ++i == argc) throw std::invalid_argument("missing --batch-layout value");
			const auto value = arg == "--batch-layout" ? std::string_view(argv[i]) : arg.substr(arg.find('=') + 1);
			if (value == "outermost") batch_layout = pl::BatchLayout::outermost;
			else if (value == "strided") batch_layout = pl::BatchLayout::strided;
			else throw std::invalid_argument("--batch-layout must be outermost or strided");
		} else if (options && arg.starts_with('-')) {
			throw std::invalid_argument("unknown option: " + std::string(arg));
		} else {
			paths.push_back(argv[i]);
		}
	}
	if (paths.size() != 2 && paths.size() != 3) { std::cerr << usage; return 2; }
	const auto p = pl::make_plan(read<nestopt::TensorNetwork>(paths[0]), read<nestopt::CompactTree>(paths[1]),
	                             mode.value_or(pl::InputMode::on_demand),
	                             batch_layout.value_or(pl::BatchLayout::outermost));
	if (paths.size() == 2) {
		std::cout.exceptions(std::ios::badbit | std::ios::failbit);
		write_plan(std::cout, p);
	} else {
		std::ostringstream buf;
		write_plan(buf, p);
		const auto data = std::move(buf).str();
		auto* file = std::fopen(paths[2], "wbx");
		if (!file) throw std::runtime_error(std::string("cannot create new output file: ") + paths[2]);
		const auto written = std::fwrite(data.data(), 1, data.size(), file);
		if (std::fclose(file) != 0 || written != data.size()) throw std::runtime_error("error writing plan");
	}
	return 0;
} catch (const std::exception& e) {
	std::cerr << "nestopt-plan: " << e.what() << '\n';
	return 1;
}
