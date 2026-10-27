#include "tree_test_support.hpp"
#include "nestopt/preprocess/preprocess.hpp"
#include "nestopt/builders/exact.hpp"
#include "nestopt/builders/random.hpp"
#include "nestopt/builders/random_cluster.hpp"
#include "nestopt/builders/random_partition.hpp"
#include "nestopt/optimizers/exact.hpp"
#include "nestopt/optimizers/ordered.hpp"

// A second translation unit checks that the public headers are ODR-safe.
bool tree_window_peer_check(const nestopt::TreeWindow<net::Network<double, double>>& window) {
	agent_of(window).validate(window);
	auto global = window.owner().global_window();
	agent_of(global).validate(global);
	return &window.flat_edges == &global.flat_edges && global.root == window.owner().tree;
}
