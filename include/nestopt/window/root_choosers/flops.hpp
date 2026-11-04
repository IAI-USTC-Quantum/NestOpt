#ifndef NESTOPT_WINDOW_ROOT_CHOOSERS_FLOPS_HPP
#define NESTOPT_WINDOW_ROOT_CHOOSERS_FLOPS_HPP

#include "nestopt/window/root_choosers/weighted.hpp"

namespace nestopt {

struct FlopsRootChooser : detail::WeightedRootChooser<RootWeight::flops> {};

} // namespace nestopt

#endif
