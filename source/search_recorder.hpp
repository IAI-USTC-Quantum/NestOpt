#ifndef NESTOPT_EXAMPLE_SEARCH_RECORDER_HPP
#define NESTOPT_EXAMPLE_SEARCH_RECORDER_HPP

#include "run_common.hpp"
#include "search_history.hpp"

#include <cmath>
#include <optional>

namespace example {

// Runner-side recording only: the live search never jumps back to its best tree.
class SearchRecorder {
	using Clock = std::chrono::steady_clock;
	const OPTION::Option& option_;
	history::Writer& curve_;
	nestopt::TreeWindow<>& scope_;
	std::size_t run_, component_, save_interval_;
	Clock::time_point start_, last_flush_;
	nestopt::Agent<>::Backup best_;
	nestopt::CompactTree best_tree_;
	double best_cost_;
	std::optional<std::size_t> last_saved_;

  public:
	double cost_log10, weight_log10, best_cost_log10, best_weight_log10, elapsed_s = 0.;
	std::size_t best_step = 0;
	bool accepted = false;

	SearchRecorder(const OPTION::Option& option, history::Writer& curve, nestopt::TreeWindow<>& scope,
	               const nestopt::Agent<>& agent, std::size_t run, std::size_t component,
	               Clock::time_point start)
	    : option_(option), curve_(curve), scope_(scope), run_(run), component_(component),
	      save_interval_(option.get<int>("save_interval_steps")), start_(start),
	      last_flush_(start), best_(agent.back_up(scope)),
	      best_tree_(agent.compact_tree()), best_cost_(agent.tree_cost()),
	      cost_log10(nestopt::cost_domain::to_log(best_cost_)), weight_log10(std::log10(agent.tree_memory())),
	      best_cost_log10(cost_log10), best_weight_log10(weight_log10) {}

	void observe(std::size_t step, bool was_accepted, const nestopt::Agent<>& agent) {
		const double cost = agent.tree_cost();
		cost_log10 = nestopt::cost_domain::to_log(cost);
		weight_log10 = std::log10(agent.tree_memory());
		accepted = was_accepted;
		if (cost < best_cost_) {
			best_ = agent.back_up(scope_);
			best_tree_ = agent.compact_tree();
			best_cost_ = cost;
			best_cost_log10 = cost_log10;
			best_weight_log10 = weight_log10;
			best_step = step;
		}
		elapsed_s = std::chrono::duration<double>(Clock::now() - start_).count();
	}

	void record(std::size_t step, std::size_t window = 0, double other_cost = 0.) {
		history::Record row;
		row.step = history::u32(step);
		row.run = history::u32(run_);
		row.component = history::u32(component_);
		row.best_step = history::u32(best_step);
		row.window = history::u32(window);
		row.cost = history::single(cost_log10);
		row.weight = history::single(weight_log10);
		row.elapsed = history::single(elapsed_s);
		row.other_cost = history::single(other_cost);
		row.accepted = accepted;
		curve_.append(row);
	}

	void persist(std::size_t step, const nestopt::Agent<>& agent, bool force_flush = false) {
		if (step != 0 && step % save_interval_ == 0)
			save(step, agent);
		const auto now = Clock::now();
		if (force_flush || std::chrono::duration<double>(now - last_flush_).count() >= 1.) {
			curve_.flush();
			last_flush_ = now;
		}
	}

	void finish(std::size_t step, nestopt::Agent<>& agent) {
		curve_.flush();
		if (step != 0)
			save(step, agent);
		agent.restore(scope_, best_);
		agent.fix_ancestors(scope_);
	}

  private:
	void save(std::size_t step, const nestopt::Agent<>& agent) {
		if (last_saved_ == step)
			return;
		curve_.flush();
		const auto root = std::filesystem::path(option_.get<std::string>("output_prefix") + ".checkpoints");
		std::filesystem::create_directories(root);
		const auto name = "run" + std::to_string(run_) + "_component" + std::to_string(component_) +
		                  "_step" + std::to_string(step);
		std::filesystem::path path, pending;
		// Each step has its own directory; repeated invocations also keep older saves.
		for (std::size_t copy = 0;; ++copy) {
			path = root / (name + (copy ? "_" + std::to_string(copy) : ""));
			pending = path.string() + ".tmp";
			if (!std::filesystem::exists(path) && std::filesystem::create_directory(pending))
				break;
		}
		auto snapshot = output_file(pending / "current.snapshot");
		agent.save_tree(snapshot);
		snapshot.close();
		auto current_tree = output_file(pending / "current.tree");
		current_tree << agent.compact_tree();
		current_tree.close();
		auto best_tree = output_file(pending / "best.tree");
		best_tree << best_tree_;
		best_tree.close();
		auto settings = output_file(pending / "options.option");
		settings << std::setprecision(17) << option_;
		settings.close();
		auto state = output_file(pending / "state.tsv");
		state << std::setprecision(17)
		      << "run\tcomponent\tstep\telapsed_s\taccepted\tcost_log10\tweight_log10\t"
		         "best_cost_log10\tbest_weight_log10\tbest_step\n"
		      << run_ << '\t' << component_ << '\t' << step << '\t' << elapsed_s << '\t' << accepted << '\t'
		      << cost_log10 << '\t' << weight_log10 << '\t' << best_cost_log10 << '\t'
		      << best_weight_log10 << '\t' << best_step << '\n';
		state.close();
		// Only complete checkpoint groups get their final name.
		std::filesystem::rename(pending, path);
		last_saved_ = step;
		std::cerr << "checkpoint: " << path.string() << '\n';
	}
};

} // namespace example

#endif
