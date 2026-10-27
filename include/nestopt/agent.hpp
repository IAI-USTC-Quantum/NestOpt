#ifndef NESTOPT_AGENT_HPP
#define NESTOPT_AGENT_HPP

#include "nestopt/tree/contract.hpp"
#include "nestopt/slice/slice.hpp"
#include "nestopt/optimizers/counted.hpp"
#include "nestopt/tree/io.hpp"
#include "nestopt/window/window.hpp"
#include <random>

namespace nestopt {

// One agent operates on one Tree at a time. Windows only describe ranges.
template <typename LatType = TensorNetwork> class Agent {
	friend class CountedOptimizer;

  public:
	using Window = TreeWindow<LatType>;
	using Backup = typename Window::Backup;
	enum class State { idle, build, load, optimize, slice };
	State state() const noexcept { return state_; }
	bool has_tree() const noexcept { return tree_ != nullptr; }

	Agent() = default;
	Agent(const Agent&) = delete;
	Agent& operator=(const Agent&) = delete;
	Agent(Agent&&) = delete;
	Agent& operator=(Agent&&) = delete;
	~Agent() {
		if (tree_)
			tree_->agent_tree_ = nullptr;
	}

	// Binding does not build or modify the tree. Switching is allowed only while idle.
	void work_on(Tree<LatType>& tree) {
		if (state_ != State::idle)
			throw std::logic_error("work_on requires an idle Agent");
		if (tree_ == &tree)
			return;
		if (tree.agent_tree_)
			throw std::logic_error("a Tree can have only one Agent");
		if (tree_)
			tree_->agent_tree_ = nullptr;
		tree_ = &tree;
		tree_->agent_tree_ = &tree_;
	}

	// Nonnull only while an optimizer is running. Nested calls temporarily replace it.
	Window* view() const noexcept { return view_; }
	Tree<LatType>& tree() const {
		if (!tree_)
			throw std::logic_error("call work_on(tree) before using the Agent");
		return *tree_;
	}

	// Preprocess once, then keep the cheapest of build_trials trees above its leaves.
	// A builder failure preserves the completed preprocessing, but installs no tree.
	template <typename Preprocessor, typename Builder>
	void build_tree(Preprocessor&& preprocessor, Builder&& builder, std::default_random_engine& rand,
	                int build_trials = 1) {
		auto& target = tree();
		if (state_ != State::idle || target.built || target.tree)
			throw std::logic_error("build_tree requires an idle Agent and an unbuilt Tree");
		if (build_trials < 1)
			throw std::invalid_argument("build_trials must be positive");
		if (target.working_lat.empty())
			throw std::invalid_argument("cannot build an empty tensor network");
		StateScope scope(*this, State::build);
		preprocessor.run(target.working_lat, net::no_absorb(), Contract{target.flat_edges});
		const auto leaf_count = target.working_lat.size();
		if (leaf_count == 1) {
			target.tree = target.working_lat.begin()->second.val;
			target.built = true;
			return;
		}

		TreeNode* best = nullptr;
		std::vector<std::unique_ptr<TreeNode>> best_nodes;
		try {
			for (int trial = 0; trial < build_trials; ++trial) {
				for (const auto& [key, node] : target.working_lat)
					node.val->parent = nullptr;
				auto build_lat = target.working_lat;
				BuildContract combine{target.flat_edges, {}};
				combine.nodes.reserve(leaf_count - 1);
				auto* result = builder.run(build_lat, net::no_absorb(), combine, rand);
				if (!result || result->parent || combine.nodes.size() + 1 != leaf_count)
					throw std::logic_error("builder must join all current leaves into one tree");
				if (!best || result->val.contraction_cost < best->val.contraction_cost) {
					best = result;
					best_nodes = std::move(combine.nodes);
				}
			}
		} catch (...) {
			for (const auto& [key, node] : target.working_lat)
				node.val->parent = nullptr;
			throw;
		}
		// Trials share the input subtrees, whose parents must point into the winning tree.
		for (auto& node : best_nodes) {
			node->set_children(node->left_child, node->right_child);
			node.release();
		}
		target.tree = best;
		target.built = true;
	}

	// Slice one edge, keeping topology and node addresses. Cost caches become current.
	// tree_cost() remains the cost of one slice; slices records the multiplicities.
	Slice slice() {
		auto& target = tree();
		if (state_ != State::idle || !target.built)
			throw std::logic_error("slice requires an idle Agent and a built Tree");
		StateScope scope(*this, State::slice);
		const auto nodes = slice_nodes(target.tree);
		const int edge = choose_slice(nodes, target.flat_edges);
		const Slice result{edge, cost_domain::weight_score_to_log(target.flat_edges.edge_weight[edge])};
		target.slices.reserve(target.slices.size() + 1);
		remove_working_edge(target, edge);
		apply_slice(nodes, target.flat_edges, edge);
		target.slices.push_back(result);
		return result;
	}

	// Export the whole current tree, including contractions below preprocessed leaves.
	// Original tensor ids are stable slots, not positions in a shrinking list.
	CompactTree compact_tree() const {
		const auto& target = tree();
		if (!target.built)
			throw std::logic_error("compact_tree requires a built Tree");
		CompactTree result{{}, target.slices};
		if (!target.tree)
			return result;
		std::vector<int> active;
		tree::traverse(static_cast<const TreeNode*>(target.tree), [&](const TreeNode* node) {
			if (node->is_leaf()) {
				active.push_back(node->val.tensor_id);
			} else {
				const int right = active.back();
				active.pop_back();
				result.contractions.emplace_back(active.back(), right);
			}
		});
		return result;
	}

	// Copy the whole bound Tree, not only the current window. Leave caches as-is.
	std::unique_ptr<Tree<LatType>> duplicate_tree() const {
		return tree().duplicate();
	}

	// Serialize the bound Tree directly; no full-tree copy is needed.
	void save_tree(std::ostream& output) const requires std::is_same_v<LatType, TensorNetwork> {
		tree().write(output);
	}

	// Load creates and binds a new Tree. Destroying it also unbinds this Agent.
	[[nodiscard]] std::unique_ptr<Tree<LatType>> load_tree(const Tree<LatType>& source) {
		check_load_state();
		StateScope scope(*this, State::load);
		auto loaded = source.duplicate();
		bind_loaded_tree(*loaded);
		return loaded;
	}

	[[nodiscard]] std::unique_ptr<Tree<LatType>> load_tree(std::istream& input)
	    requires std::is_same_v<LatType, TensorNetwork> {
		check_load_state();
		StateScope scope(*this, State::load);
		auto loaded = Tree<LatType>::read(input);
		bind_loaded_tree(*loaded);
		return loaded;
	}

	// Contraction order input supplies topology; the bound, unbuilt Tree supplies the original TN.
	void load_tree(const CompactTree& compact_tree) {
		auto& target = tree();
		if (state_ != State::idle || target.built || target.tree)
			throw std::logic_error("loading a contraction order requires an idle Agent and an unbuilt Tree");
		StateScope scope(*this, State::load);
		const auto count = target.leaves.size();
		if (count == 0)
			throw std::invalid_argument("cannot load a contraction order into an empty tensor network");
		if (compact_tree.contractions.size() != (count ? count - 1 : 0))
			throw std::invalid_argument("contraction order must contain node_count - 1 contractions");
		std::vector<TreeNode*> active(count);
		for (auto* leaf : target.leaves) {
			const int id = leaf->val.tensor_id;
			if (!leaf->is_leaf() || id < 0 || static_cast<std::size_t>(id) >= count || active[id])
				throw std::invalid_argument("loading a contraction order requires the original tensor leaves");
			active[id] = leaf;
		}
		std::vector<bool> sliced(target.flat_edges.edge_weight.size(), false);
		for (const auto& slice : compact_tree.slices) {
			if (slice.edge < 0 || static_cast<std::size_t>(slice.edge) >= sliced.size() || sliced[slice.edge] ||
			    slice.log_dimension < 0. ||
			    (std::bit_cast<std::uint64_t>(slice.log_dimension) & 0x7ff0000000000000ULL) == 0x7ff0000000000000ULL)
				throw std::invalid_argument("invalid or repeated sliced bond");
			sliced[slice.edge] = true;
		}
		std::vector<std::unique_ptr<TreeNode>> nodes;
		nodes.reserve(compact_tree.contractions.size());
		try {
			for (const auto [a, b] : compact_tree.contractions) {
				if (a < 0 || b < 0 || static_cast<std::size_t>(a) >= count || static_cast<std::size_t>(b) >= count ||
				    a == b || !active[a] || !active[b])
					throw std::invalid_argument("contraction must use two distinct active tensor ids");
				auto node = std::make_unique<TreeNode>();
				node->set_children(active[a], active[b]);
				active[a] = node.get();
				active[b] = nullptr;
				nodes.push_back(std::move(node));
			}
			// Remove sliced indices before evaluating contractions, avoiding unsliced intermediates.
			target.slices = compact_tree.slices;
			for (const auto& slice : compact_tree.slices) {
				remove_working_edge(target, slice.edge);
				apply_slice(target.leaves, target.flat_edges, slice.edge);
			}
			for (auto& node : nodes)
				contract(*node, node->left_child, node->right_child, target.flat_edges);
		} catch (...) {
			for (auto* leaf : target.leaves)
				leaf->parent = nullptr;
			throw;
		}
		for (auto* node : active)
			if (node)
				target.tree = node;
		for (auto& node : nodes)
			node.release();
		target.built = true;
	}

	// Read the tree's cumulative cache without repairing it.
	double tree_cost() const { return tree().contraction_cost(); }

	// Largest tensor's element count, independent of the internal storage domain.
	double tree_memory() const {
		const auto* root = tree().tree;
		if (!root)
			throw std::logic_error("tree_memory requires a built tree");
		const double weight = root->val.hist_max_weight;
		if constexpr (cost_domain::is_linear)
			return weight * weight;
		else
			return std::pow(10., weight);
	}

	// Sum local contractions on demand; frontier subtree costs and scratch counts are ignored.
	double window_cost() const {
		return current().window_cost();
	}

	// Cost is an explicit input snapshot, forwarded without storing or recomputing it.
	// A view switch calls init/run/finish; the optimizer owns any count-layer changes.
	template <typename Optimizer, typename RandomEngine>
	bool optimize(Window& sub_window, Optimizer&& optimizer, double cost, RandomEngine& rand) {
		if (!tree().built || (state_ != State::idle && state_ != State::optimize))
			throw std::logic_error("optimize requires a built Tree and an idle or optimizing Agent");
		StateScope scope(*this, State::optimize);
		auto* parent = view_;
		check_owner(sub_window);
#ifndef NDEBUG
		if (parent)
			for (auto* leaf : *sub_window.leaves)
				if (!parent->is_leaf(leaf) &&
				    std::find(parent->internal_nodes->begin(), parent->internal_nodes->end(), leaf) ==
				        parent->internal_nodes->end())
					throw std::invalid_argument("sub-window descends below the current view");
#endif
		const bool switching = parent != &sub_window;
		if (switching) {
			clear_available_nodes(sub_window);
			view_ = &sub_window;
		}
		try {
			if (switching)
				optimizer.init(*this);
			const bool success = optimizer.run(*this, cost, rand);
			if (switching)
				optimizer.finish(*this, parent);
			if (parent && switching) {
				clear_available_nodes(sub_window);
			}
			update_available_nodes(parent ? *parent : sub_window, sub_window);
			view_ = parent;
			return success;
		} catch (...) {
			// A failed builder can leave incomplete links. Restore before further work.
			if (parent)
				clear_available_nodes(*parent);
			clear_available_nodes(sub_window);
			view_ = parent;
			throw;
		}
	}

	template <typename Chooser, typename Expander, typename RandomEngine>
	std::pair<Window, double> choose_sub_window(Chooser&& chooser, Expander&& expander,
	                         std::size_t size, RandomEngine& rand) {
		auto& window = current();
		const auto& nodes = available_nodes(size);
		if (nodes.empty())
			throw std::runtime_error("no window root has enough leaves for the requested size");
		auto* node = chooser.run(std::as_const(window), rand);
#ifndef NDEBUG
		if (!window.available_index_.contains(node))
			throw std::invalid_argument("chooser returned a node outside the available roots");
#endif
		auto expansion = expander.run(std::as_const(window), node, size, rand);
#ifndef NDEBUG
		if (expansion.leaves->size() != std::min(size, node->val.leaf_num))
			throw std::invalid_argument("expander must reach the target size or exhaust the root's leaves");
		if (expansion.internal_nodes->size() + 1 != expansion.leaves->size() ||
		    std::find(expansion.internal_nodes->begin(), expansion.internal_nodes->end(), node) ==
		        expansion.internal_nodes->end())
			throw std::invalid_argument("expander must return all internal nodes including root");
		for (auto* leaf : *expansion.leaves)
			if (!window.is_leaf(leaf) &&
			    std::find(window.internal_nodes->begin(), window.internal_nodes->end(), leaf) == window.internal_nodes->end())
				throw std::invalid_argument("expander descended below this window's leaves");
		for (auto* node : *expansion.internal_nodes) {
			if (std::find(window.internal_nodes->begin(), window.internal_nodes->end(), node) == window.internal_nodes->end())
				throw std::invalid_argument("expander returned an internal node outside this window");
		}
#endif
		const double cost = expansion.contraction_cost;
		return {Window(*tree_, std::move(expansion), node), cost};
	}

	// Builders reuse the current window's node pool through the contraction callback.
	// Backup/restore and ancestor repair remain the caller's responsibility.
	template <typename Builder> void rebuild_window(Builder&& builder, std::default_random_engine& rand) {
		auto& window = current();
		if (window.leaves->size() == 1)
			return;
		auto lat = make_working_lat(window);
		const auto root_pos = std::find(window.internal_nodes->begin(), window.internal_nodes->end(), window.root);
#ifndef NDEBUG
		if (root_pos == window.internal_nodes->end())
			throw std::logic_error("window root is missing from its internal nodes");
#endif
		std::iter_swap(root_pos, window.internal_nodes->end() - 1);
		ReuseContract combine{window.flat_edges, *window.internal_nodes};
		clear_available_nodes(window);
		[[maybe_unused]] auto* result = builder.run(lat, net::no_absorb(), combine, rand);
#ifndef NDEBUG
		if (result != window.root || combine.used != window.internal_nodes->size())
			throw std::logic_error("builder must join all window leaves into its original root");
#endif
	}

	Backup back_up() const { return back_up(current()); }
	// Updates must reuse all internal nodes and leave frontier subtrees/edges intact.
	Backup back_up(const Window& window) const {
		check_owner(window);
		Backup saved;
		saved.owner_ = tree_;
		saved.root_ = window.root;
		saved.nodes_.reserve(window.internal_nodes->size());
		for (auto* node : *window.internal_nodes)
			saved.nodes_.emplace_back(node, *node);
		return saved;
	}
	void restore(const Backup& saved) { restore(current(), saved); }
	// Restore the subtree and, when active, maintain the caller's count layer and roots.
	void restore(Window& sub_window, const Backup& saved) {
		check_owner(sub_window);
		if (!view_) {
			restore_window(sub_window, saved);
			return;
		}
		auto& parent = current();
		try {
			restore_window(sub_window, saved);
			for (auto* leaf : *parent.leaves)
				leaf->val.leaf_num = 0;
			for (auto* leaf : *sub_window.leaves)
				restore_leaf_count(leaf);
			for (auto* leaf : *parent.leaves)
				leaf->val.leaf_num = 1;
			for (auto* node : *sub_window.internal_nodes)
				node->val.leaf_num = 0;
			recount_leaves(sub_window.root);
			update_available_nodes(parent, sub_window);
		} catch (...) {
			clear_available_nodes(parent);
			throw;
		}
	}

	// Counts already describe the active frontier. Leave frontier summaries intact.
	double fix_cost(bool include_ancestors = false) {
		double cost = cost_domain::additive_zero();
		fix_cost(current().root, cost);
		if (include_ancestors)
			fix_ancestors();
		return cost;
	}
	void fix_ancestors() const { fix_ancestors(current()); }
	// The window root must already be current; do not traverse the window itself.
	void fix_ancestors(const Window& window) const {
		check_owner(window);
		for (auto* node = window.root->parent; node; node = node->parent)
			fix_node_cost(node);
	}

	// Read existing layer counts. Roots may cover 80% of the target size.
	const std::vector<TreeNode*>& available_nodes(std::size_t size) {
		auto& window = current();
		if (size < 2)
			throw std::invalid_argument("sub-window size must be at least two");
		if (window.last_sub_window_size_ != size)
			rebuild_available_nodes(window, size);
		return window.available_nodes_;
	}
	const std::vector<TreeNode*>& available_nodes() const { return current().available_nodes_; }
	void clear_available_nodes() { clear_available_nodes(current()); }
	void update_available_nodes(Window& sub_window) { update_available_nodes(current(), sub_window); }

	void set_leaves(std::vector<TreeNode*> leaves) {
		auto& window = current();
		std::vector<TreeNode*> nodes;
		visit_window_internal_nodes(window.root, leaves, [&](auto* node) { nodes.push_back(node); });
		*window.leaves = std::move(leaves);
		*window.internal_nodes = std::move(nodes);
		clear_available_nodes(window);
		prepare_leaf_counts();
	}
	void refresh_nodes() {
		refresh_nodes(current());
	}
	void refresh_nodes(Window& window) {
		check_owner(window);
		std::vector<TreeNode*> nodes;
		visit_window_internal_nodes(window.root, *window.leaves, [&](auto* node) { nodes.push_back(node); });
		*window.internal_nodes = std::move(nodes);
		clear_available_nodes(window);
		if (view_ == &window)
			prepare_leaf_counts();
	}
	void validate() const { validate(current()); }
	void validate(const Window& window) const {
		check_owner(window);
		validate_root(window);
		window.flat_edges.validate();
		std::unordered_set<TreeNode*> frontier(window.leaves->begin(), window.leaves->end());
		if (frontier.empty() || frontier.contains(nullptr) || frontier.size() != window.leaves->size())
			throw std::invalid_argument("window leaves must be distinct nonnull nodes");
		std::unordered_set<TreeNode*> remaining(window.internal_nodes->begin(), window.internal_nodes->end());
		if (remaining.size() != window.internal_nodes->size())
			throw std::invalid_argument("window internal node list is stale or duplicated");
		std::unordered_set<TreeNode*> visited;
		std::vector<TreeNode*> pending{window.root};
		while (!pending.empty()) {
			auto* node = pending.back();
			pending.pop_back();
			if (!visited.insert(node).second)
				throw std::invalid_argument("window contains a cycle or a shared child");
			validate_boundary(*node, window.flat_edges);
			if (frontier.erase(node))
				continue;
			validate_children(*node);
			if (node->is_leaf())
				throw std::invalid_argument("window leaves do not cover the subtree");
			if (!remaining.erase(node))
				throw std::invalid_argument("window internal node list does not match its frontier");
			pending.push_back(node->right_child);
			pending.push_back(node->left_child);
		}
		if (!frontier.empty())
			throw std::invalid_argument("window leaves overlap or lie outside its subtree");
		if (!remaining.empty())
			throw std::invalid_argument("window internal node list does not match its frontier");
	}

  private:
	// Own new internal nodes until the builder has successfully joined all leaves.
	struct BuildContract {
		const FlatEdges& flat_edges;
		std::vector<std::unique_ptr<TreeNode>> nodes;

		template <typename Inds>
		TreeNode* operator()(TreeNode* left, TreeNode* right, const Inds&) {
			auto node = std::unique_ptr<TreeNode>(contract(left, right, flat_edges));
			auto* result = node.get();
			nodes.push_back(std::move(node));
			return result;
		}
	};

	Tree<LatType>* tree_ = nullptr;
	Window* view_ = nullptr;
	State state_ = State::idle;

	struct StateScope {
		Agent& agent;
		State previous;
		StateScope(Agent& agent, State next) : agent(agent), previous(agent.state_) { agent.state_ = next; }
		~StateScope() { agent.state_ = previous; }
	};

	void check_load_state() const {
		if (state_ != State::idle || tree_)
			throw std::logic_error("load_tree requires an idle Agent without a bound Tree");
	}

	void bind_loaded_tree(Tree<LatType>& loaded) {
		if (loaded.tree) {
			tree::traverse(loaded.tree, [](TreeNode* node) {
				if (node->is_leaf()) {
					node->val.contraction_cost = cost_domain::additive_zero();
					node->val.hist_max_weight = node->val.this_weight;
				} else {
					fix_node_cost(node);
				}
			});
		}
		tree_ = &loaded;
		loaded.agent_tree_ = &tree_;
	}

	static void remove_working_edge(Tree<LatType>& target, int edge) {
		for (auto it = target.working_lat.edges.begin(); it != target.working_lat.edges.end(); ++it) {
			if (target.working_edge_ids_.at(&*it) != edge)
				continue;
			const auto ind = it->front();
			const auto key = ind->first;
			target.working_edge_ids_.erase(&*it);
			target.working_lat.del_edge(ind->second.node_itr, key);
			break;
		}
	}

	static std::size_t minimum_window_size(std::size_t size) {
		return size == 2 ? 2 : std::max(size * 4 / 5, std::size_t{3});
	}

	void prepare_leaf_counts() {
		auto& window = current();
		for (auto* node : *window.internal_nodes)
			node->val.leaf_num = 0;
		for (auto* leaf : *window.leaves)
			leaf->val.leaf_num = 1;
		recount_leaves(window.root);
	}

	void restore_parent_leaf_counts(const Window& parent) {
		// Child frontier descendants still hold parent-layer counts. Mark parent leaves
		// so opaque subtrees are not inspected while restoring the child's region.
		for (auto* leaf : *parent.leaves)
			leaf->val.leaf_num = 0;
		restore_leaf_counts(current().root);
		for (auto* leaf : *parent.leaves)
			leaf->val.leaf_num = 1;
	}

	// Descendants retain parent-layer counts; zero-marked parent leaves count as one.
	static std::size_t restore_leaf_count(TreeNode* node) {
		if (node->val.leaf_num == 0)
			return node->val.leaf_num = 1;
		node->val.leaf_num = std::max(node->left_child->val.leaf_num, std::size_t{1}) +
		                     std::max(node->right_child->val.leaf_num, std::size_t{1});
		return node->val.leaf_num;
	}

	static std::size_t restore_leaf_counts(TreeNode* node) {
		if (node->val.leaf_num <= 1)
			return restore_leaf_count(node);
		node->val.leaf_num = restore_leaf_counts(node->left_child) + restore_leaf_counts(node->right_child);
		return node->val.leaf_num;
	}

	static std::size_t recount_leaves(TreeNode* node) {
		if (node->val.leaf_num != 0)
			return node->val.leaf_num;
#ifndef NDEBUG
		if (!node->left_child || !node->right_child)
			throw std::invalid_argument("sub-window descends below this window's leaves");
#endif
		node->val.leaf_num = recount_leaves(node->left_child) + recount_leaves(node->right_child);
		return node->val.leaf_num;
	}

	static void clear_available_nodes(Window& window) {
		window.last_sub_window_size_ = 0;
		window.available_nodes_.clear();
		window.available_index_.clear();
	}

	// Counts must already belong to the parent layer. Only update candidate membership.
	static void update_available_nodes(Window& window, const Window& sub_window) {
#ifndef NDEBUG
		if (&sub_window.owner_ != &window.owner_)
			throw std::invalid_argument("sub-window belongs to a different tree");
		for (auto* leaf : *sub_window.leaves)
			if (!window.is_leaf(leaf) &&
			    std::find(window.internal_nodes->begin(), window.internal_nodes->end(), leaf) == window.internal_nodes->end())
				throw std::invalid_argument("sub-window descends below this window's leaves");
#endif
		if (window.last_sub_window_size_ == 0)
			return;
		const auto min_size = minimum_window_size(window.last_sub_window_size_);
		for (auto* node : *sub_window.internal_nodes) {
#ifndef NDEBUG
			if (std::find(window.internal_nodes->begin(), window.internal_nodes->end(), node) == window.internal_nodes->end())
				throw std::invalid_argument("sub-window must reuse internal nodes within this window");
#endif
			if (node == sub_window.root)
				continue;
			if (node->val.leaf_num >= min_size)
				insert_available_node(window, node);
			else
				erase_available_node(window, node);
		}
	}

	static void insert_available_node(Window& window, TreeNode* node) {
		if (window.available_index_.contains(node))
			return;
		window.available_index_.emplace(node, window.available_nodes_.size());
		window.available_nodes_.push_back(node);
	}

	static void erase_available_node(Window& window, TreeNode* node) {
		const auto it = window.available_index_.find(node);
		if (it == window.available_index_.end())
			return;
		const auto pos = it->second;
		if (pos + 1 != window.available_nodes_.size()) {
			auto* last = window.available_nodes_.back();
			window.available_nodes_[pos] = last;
			window.available_index_.at(last) = pos;
		}
		window.available_nodes_.pop_back();
		window.available_index_.erase(it);
	}

	static void rebuild_available_nodes(Window& window, std::size_t size) {
		window.available_index_.clear();
		window.available_nodes_.clear();
		window.available_index_.reserve(window.internal_nodes->size());
		window.available_nodes_.reserve(window.internal_nodes->size());
		const auto min_size = minimum_window_size(size);
		for (auto* node : *window.internal_nodes)
			if (node->val.leaf_num >= min_size)
				insert_available_node(window, node);
		window.last_sub_window_size_ = size;
	}

	// Restore without repairing ancestor caches or switching the active count layer.
	static void restore_window(Window& window, const Backup& saved) {
#ifndef NDEBUG
		if (saved.owner_ != &window.owner_ || saved.root_ != window.root)
			throw std::invalid_argument("backup belongs to a different window");
		if (window.internal_nodes->size() != saved.nodes_.size())
			throw std::invalid_argument("backup and current window have different node counts");
		const std::unordered_set<TreeNode*> current_set(window.internal_nodes->begin(), window.internal_nodes->end());
		for (const auto& [node, copy] : saved.nodes_)
			if (!current_set.contains(node))
				throw std::invalid_argument("restore requires the original internal nodes");
#endif
		// A failed build may leave incomplete links; restore from the node pool.
		// Copy before touching the live tree, so saved can be used again.
		restore_nodes(window, saved);
	}

	static void restore_nodes(Window& window, Backup saved) {
		auto* parent = window.root->parent;
		for (auto& [node, copy] : saved.nodes_) {
			*node = std::move(copy);
			node->set_children(node->left_child, node->right_child);
		}
		window.root->parent = parent;
		clear_available_nodes(window);
	}

	static void fix_cost(TreeNode* node, double& cost) {
		if (node->val.leaf_num == 1)
			return;
		fix_cost(node->left_child, cost);
		fix_cost(node->right_child, cost);
		fix_node_cost(node);
		node->val.leaf_num = node->left_child->val.leaf_num + node->right_child->val.leaf_num;
		cost = cost_domain::combine_cost(cost, node->val.this_cost);
	}

	static net::Network<TreeNode*, double, int, std::pair<int, int>> make_working_lat(const Window& window) {
		net::Network<TreeNode*, double, int, std::pair<int, int>> lat;
		std::unordered_map<int, int> first_leaf;
		for (std::size_t i = 0; i < window.leaves->size(); ++i)
			lat.add(static_cast<int>(i), (*window.leaves)[i]);
		for (std::size_t i = 0; i < window.leaves->size(); ++i) {
			for (const int edge : (*window.leaves)[i]->val.flat_inds) {
				auto [pos, inserted] = first_leaf.emplace(edge, static_cast<int>(i));
				if (inserted)
					continue;
				if (pos->second < 0)
					throw std::invalid_argument("a window edge has more than two endpoints");
				lat.add_edge(pos->second, static_cast<int>(i), {edge, 0}, {edge, 0}, window.flat_edges.edge_weight[edge]);
				pos->second = -1;
			}
		}
		for (const auto& [edge, leaf] : first_leaf)
			if (leaf >= 0)
				lat.add_ind(leaf, {edge, 0}, window.flat_edges.edge_weight[edge]);
		return lat;
	}

	void validate_root(const Window& window) const {
		if (!window.root)
			throw std::invalid_argument("window root must not be null");
		std::unordered_set<const TreeNode*> visited;
		auto* node = window.root;
		while (node->parent) {
			if (!visited.insert(node).second)
				throw std::invalid_argument("cycle in window root's ancestor path");
			const auto* parent = node->parent;
			if (parent->left_child != node && parent->right_child != node)
				throw std::invalid_argument("window root's ancestor links disagree");
			node = node->parent;
		}
		if (node != tree_->tree)
			throw std::invalid_argument("window root belongs to a different tree");
	}

	Window& current() const {
#ifndef NDEBUG
		if (!view_)
			throw std::logic_error("this operation requires an active optimizer");
#endif
		return *view_;
	}
	void check_owner([[maybe_unused]] const Window& window) const {
#ifndef NDEBUG
		if (&window.owner() != tree_)
			throw std::invalid_argument("window belongs to a different tree");
#endif
	}
};

} // namespace nestopt

#endif
