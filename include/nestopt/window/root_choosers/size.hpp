#ifndef NESTOPT_WINDOW_ROOT_CHOOSERS_SIZE_HPP
#define NESTOPT_WINDOW_ROOT_CHOOSERS_SIZE_HPP

#include "nestopt/window/root_choosers/weighted.hpp"

namespace nestopt {

struct SizeRootChooser : detail::WeightedRootChooser<RootWeight::size> {};

} // namespace nestopt

#endif
