#ifndef NESTOPT_WINDOW_EXPANDERS_BFS_HPP
#define NESTOPT_WINDOW_EXPANDERS_BFS_HPP

#include "nestopt/window/expanders/traversal.hpp"

namespace nestopt {

struct BFSExpander : detail::TraversalExpander<TraversalOrder::bfs> {};

} // namespace nestopt

#endif
