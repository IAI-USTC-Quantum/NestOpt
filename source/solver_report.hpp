#ifndef NESTOPT_EXAMPLE_SOLVER_REPORT_HPP
#define NESTOPT_EXAMPLE_SOLVER_REPORT_HPP

#include "nestopt/solver.hpp"
#include <ostream>

namespace example {
inline void report_solver_run(std::ostream& out, const nestopt::solver::Run& run) {
	out << "component_size=" << run.size;
	if (run.size < 20) {
		out << " exact=" << (run.exact_completed ? "complete" : "time_limit") << '\n';
		return;
	}
	out << " pilot_attempts=" << run.pilot << " pilot_loop_s=" << run.pilot_loop_s
	    << " sa_limit_s=" << run.plan.budget_s << " cooling=" << run.cooling << '/' << run.plan.cooling
	    << " hold=" << run.hold << '/' << run.plan.hold << " sa_s_including_pilot=" << run.sa_s
	    << " refinement_stages=" << run.refinements.size() << '\n';
	for (std::size_t i = 0; i < run.refinements.size(); ++i) {
		const auto& stage = run.refinements[i];
		const auto& r = stage.method;
		out << "refine_stage=" << i + 1 << " refine=";
		if (r.outer) {
			out << "NLO(" << r.outer << ',' << (r.inner_sa_steps ? "SA+" : "") << r.local;
			if (r.gated_local) out << '+' << r.gated_local;
			out << ')';
		} else {
			out << "LO(" << r.local << ')';
		}
		if (r.inner_sa_steps) {
			out << " inner_warmup_steps=" << r.inner_sa_steps << " inner_cooling_steps=" << r.inner_sa_steps
			    << " inner_lo_steps=" << r.inner_lo_steps;
			if (r.inner_lo_max_steps) out << " inner_lo_max_steps=" << r.inner_lo_max_steps;
			if (r.gated_local) out << " gated_lo_max_steps=" << r.gated_lo_max_steps;
		}
		out << " refine_attempts=" << stage.attempts << " refine_s=" << stage.elapsed_s
		    << " start_log10_F=" << stage.start_log10_F << " best_log10_F=" << stage.best_log10_F << '\n';
	}
}
} // namespace example

#endif
