#ifndef NESTOPT_WINDOW_EXPANDERS_DFS_HPP
#define NESTOPT_WINDOW_EXPANDERS_DFS_HPP

#include "nestopt/window/expanders/traversal.hpp"

namespace nestopt {

struct DFSExpander : detail::TraversalExpander<TraversalOrder::dfs> {};

} // namespace nestopt

#endif
