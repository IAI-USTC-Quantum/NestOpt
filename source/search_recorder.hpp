#ifndef NESTOPT_EXAMPLE_SEARCH_RECORDER_HPP
#define NESTOPT_EXAMPLE_SEARCH_RECORDER_HPP

#include "run_common.hpp"
#include "search_history.hpp"

#include <cmath>
#include <optional>

namespace example {

// One numeric best across the run; no additional tree serialization.
class BestRecorder {
	std::filesystem::path path_;
	std::optional<history::BestRecord> best_;
	double cost_ = 0.;
	bool dirty_ = false;
  public:
	explicit BestRecorder(const std::string& prefix) : path_(prefix + ".best.tsv") {}
	void observe(double cost, const history::BestRecord& best) {
		if (!best_ || cost < cost_) {
			cost_ = cost;
			best_ = best;
			dirty_ = true;
		}
	}
	void flush() {
		if (!dirty_)
			return;
		const auto pending = path_.string() + ".tmp";
		auto out = output_file(pending);
		history::write_best(out, *best_);
		out.close();
		std::filesystem::rename(pending, path_);
		dirty_ = false;
	}
};

// Runner-side recording only: the live search never jumps back to its best tree.
class SearchRecorder {
	using Clock = std::chrono::steady_clock;
	const OPTION::Option& option_;
	history::Writer& curve_;
	BestRecorder& latest_best_;
	nestopt::TreeWindow<>& scope_;
	std::size_t run_, component_, save_interval_;
	std::size_t log_interval_steps_;
	double log_interval_s_, last_output_s_ = 0.;
	Clock::time_point start_, last_flush_;
	nestopt::Agent<>::Backup best_;
	nestopt::CompactTree best_tree_;
	double best_cost_;
	std::optional<std::size_t> last_saved_;
	std::optional<history::Record> pending_record_;
	std::optional<std::uint32_t> last_written_;

  public:
	double cost_log10, weight_log10, best_cost_log10, best_weight_log10, elapsed_s = 0.;
	std::size_t best_step = 0;
	bool accepted = false;

	SearchRecorder(const OPTION::Option& option, history::Writer& curve, BestRecorder& latest_best,
	               nestopt::TreeWindow<>& scope,
	               const nestopt::Agent<>& agent, std::size_t run, std::size_t component,
	               Clock::time_point start)
	    : option_(option), curve_(curve), latest_best_(latest_best), scope_(scope), run_(run), component_(component),
	      save_interval_(option.get<int>("save_interval_steps")),
	      log_interval_steps_(option.get<int>("log_interval_steps")),
	      log_interval_s_(option.get<double>("log_interval_s")), start_(start),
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
		latest_best_.observe(cost, {history::u32(run_), history::u32(component_), history::u32(step),
		                            cost_log10, weight_log10, elapsed_s});
	}

	void record(std::size_t step, std::size_t window = 0, double other_cost = 0.) {
		history::Record row;
		row.attempt = history::u32(step);
		row.run = history::u32(run_);
		row.component = history::u32(component_);
		row.window = history::u32(window);
		row.cost = history::single(cost_log10);
		row.weight = history::single(weight_log10);
		row.elapsed = history::single(elapsed_s);
		row.other_cost = history::single(other_cost);
		row.accepted = accepted;
		pending_record_ = row;
		if (step == 0 || (step % log_interval_steps_ == 0 && elapsed_s - last_output_s_ >= log_interval_s_))
			write_pending();
	}

	void persist(std::size_t step, const nestopt::Agent<>& agent, bool force_flush = false) {
		if (step != 0 && step % save_interval_ == 0)
			save(step, agent);
		const auto now = Clock::now();
		if (force_flush || std::chrono::duration<double>(now - last_flush_).count() >= 1.) {
			curve_.flush();
			latest_best_.flush();
			last_flush_ = now;
		}
	}

	void finish(std::size_t step, nestopt::Agent<>& agent) {
		write_pending();
		curve_.flush();
		latest_best_.flush();
		if (step != 0)
			save(step, agent);
		agent.restore(scope_, best_);
		agent.fix_ancestors(scope_);
	}

  private:
	void write_pending() {
		if (pending_record_ && last_written_ != pending_record_->attempt) {
			curve_.append(*pending_record_);
			last_written_ = pending_record_->attempt;
			last_output_s_ = elapsed_s;
		}
	}

	void save(std::size_t step, const nestopt::Agent<>& agent) {
		if (last_saved_ == step)
			return;
		curve_.flush();
		latest_best_.flush();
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
