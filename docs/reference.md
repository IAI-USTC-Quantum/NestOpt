# NestOpt API Reference: Objects and Operations

[English](reference.md) | [简体中文](reference.zh-CN.md)

## Objects and Their Data

- **TensorNetwork (the input TN)**:
  - `type`: `Scale::linear` or `Scale::log`, corresponding to the file headers `linear scale` / `log scale`.
  - `bond_dimensions`: an int array used by linear scale, storing actual bond dimensions.
  - `log_bond_dimensions`: a double array used by log scale, storing the log10 of each bond dimension. Only one dimension array is used; the other is empty.
  - `node_indices`: the bond IDs of each node. Nodes and bonds are identified by array indices; an empty index list denotes a scalar node.
  - `node_count()` / `bond_count()`: counts derived from the array lengths. Tree computes initial tensor sizes from these indices and dimensions. A TN must contain at least one tensor; a single scalar tensor with no indices is valid, but an empty TN is not.

- **Tree (the complete contraction problem)**:
  - **`built`**: whether a complete contraction tree has been constructed. Initially false, set to true after successful build_tree or load_tree, and reset to false by clear. Both optimize and slice require true.
  - **Contraction tree**: records the current contraction order. Each node stores:
    - `tensor_id`: the original tensor ID; -1 for internal nodes.
    - `flat_inds`: edges remaining after contracting the subtree, namely the output tensor's indices.
    - `this_weight`: the size of the node's output tensor, stored in the current numerical domain.
    - `this_cost`: the cost of contracting the node's two children into this node. Original tensor leaves do not perform a contraction.
    - `contraction_cost`: the sum of contraction costs of this node and all its descendants, without stopping at window leaves.
    - `hist_max_weight`: the largest this_weight among this node and all its descendants, including original tensor leaves.
    - `children_num`: the number of original tensors in the subtree, independent of the current window level.
    - `leaf_num`: the number of leaves of the current counting level in the subtree. Regular optimizers count relative to their own window leaves. ExactOptimizer and OrderedOptimizer retain the caller's counting level rather than setting their small-window leaves to 1.
  - **`working_lat`**: the preprocessed TN. Each node points to its corresponding contraction-tree node; these nodes form the leaves of preprocessed_window. Preprocessing modifies this network.
  - **`leaves`**: the contraction-tree nodes corresponding to all original tensors, used as the leaves of global_window. Preprocessing does not replace these pointers.
  - **`flat_edges`**: global edge weights. Tree nodes retrieve weights using the edge IDs in flat_inds.
  - **`slices`**: edges already sliced. Each record stores the edge ID and the log10 of its original bond dimension (log_dimension), used to compute the total number of slices.

- **FlatEdges (global edge weights)**: stores each edge's weight. Node indices contain only edge IDs and retrieve weights from this table.

- **CompactTree (a compact representation of the contraction tree)**:
  - `contractions`: `std::vector<std::pair<int, int>>`. Each `(a,b)` means that a absorbs b: the result retains ID a, and b is retired. IDs are the original node indices in the input TN and are not renumbered during contraction. Pairs are in executable order and include the lower-level contractions fixed by preprocessing. N original tensors produce N-1 pairs; a single tensor produces an empty list. An empty TN cannot be used to construct a Tree.
  - `slices`: `std::vector<Slice>`, storing each sliced bond's input ID (edge) and the log10 of its original dimension (log_dimension). Empty if no bonds have been sliced.
  - `os << compact_tree` / `is >> compact_tree`: writes or reads the pair count, one pair per line, the sliced-bond count, and one `bond_id log10_dimension` record per sliced bond. The slice section may be omitted if the file ends after the pairs. If a slice count is present, all records must be present. Dimensions are written with full double precision; the stream's numeric format and precision are restored afterward.
  - Represents the same contraction tree as Tree, using tensor IDs and pairs instead of node pointers. It captures the complete tree structure and slicing records at the time of export, not optimization history or cost. After slicing, contractions describes the tree shared by every slice.

- **TreeWindow (a window within the contraction tree)**:
  - Window root: a contraction-tree node at the top of the window.
  - Window leaves: contraction-tree nodes satisfying these conditions:
    - Every leaf is within the root's subtree and may equal the root.
    - The sets of original leaves in their respective subtrees are disjoint and together cover all original leaves under the root.
  - Window internal nodes: all nodes from the window root down to, but excluding, the window leaves. Includes the root unless the window contains only one node. The list has no guaranteed traversal order.
  - Tree and edge weights: references to the owning Tree and its global edge table.
  - Available roots: nodes in the window meeting the minimum size for the current target. A chooser can read the corresponding target size through sub_window_size(); it returns 0 if the list has not been built or has been cleared.

- **Backup (a window's previous state)**: saves the window's contraction relationships and node values for restoration after rejecting an update. It does not save the interiors of the window leaves.

- **Agent (performs tree and window operations)**:
  - `state()`: idle, build, load, optimize, or slice. Initial build_tree, load_tree, and slice may start only from idle; optimize may start from idle or optimize. duplicate_tree and save_tree only require a bound, built Tree and do not change state. Normal return or an exception restores the previous state.
  - Bound Tree: set with `work_on(tree)`, or created and bound with `load_tree(is)` while unbound. An Agent operates on one Tree at a time, and a Tree can have only one Agent at a time. An idle Agent may switch to another Tree of the same type.
  - `has_tree()`: whether the Agent is still bound to a live Tree. Destroying the Tree automatically clears the binding, after which this returns false and the Agent's destructor will not access that Tree. Destroying the Agent first also clears the binding; no particular destruction order is required.
  - Initial construction: `build_tree(preprocessor, builder, rand, build_trials=1)` preprocesses working_lat, then joins the preprocessed leaves. With multiple builds, it retains the lowest-cost tree. Tree stores data and does not itself provide preprocess/build operations.
  - `view()`: a pointer to the window currently being optimized, or nullptr outside the outermost optimize call. Managed by optimize; users do not switch it manually.
  - Window operations: directly implements subwindow selection, building, optimization, backup, restoration, value repair, counting, and available-root maintenance. These operations are not forwarded to TreeWindow. TreeWindow holds window data and read-only queries; each window retains its own available-root list. Ordinary operations use the current view; optimize temporarily enters a subwindow and then returns.
  - Cost and memory queries: tree_cost() and tree_memory() read the aggregate caches at the tree root; tree_memory() returns the largest tensor's actual element count. window_cost() computes the current view's internal cost on demand. None takes an argument, repairs caches, or changes the view.

- **WindowExpansion (an expansion result)**: window leaves, internal nodes, and the cost accumulated during expansion. Cost is returned separately from the window and is not stored in TreeWindow.

- **Preprocessor (a preprocessing strategy)**: determines which tensors may be absorbed in advance. `nestopt::Preprocess<NodeKey>` accepts `PreprocessMode::none`, `bounded`, or `aggressive`, plus an optional `avoids` set. `bounded` applies the two-neighbor $q o \le p$ rule and bounds optimal dense-FLOP degradation by the fixed contraction cost; it does not preserve the unconstrained optimum. `NonPreprocess` is the no-op compatibility strategy.

- **Chooser (a root-selection strategy)**: determines which root to select. RandomRootChooser samples uniformly from available roots. BalanceRootChooser samples with weight `4*L*R/(L+R)^2 + weight_floor`; more similar left and right sizes give a larger weight.

- **BalanceRootChooser (selects roots by left/right balance)**: defined in `nestopt/window/root_choosers/balance.hpp`. Defaults to `local_counts=true` and `weight_floor=0`, corresponding to the previous local_balance strategy. L and R count visible nodes within `floor(target size/2)` levels below the left and right children, respectively. Each child counts as the first level, and traversal stops at a current window leaf. Target size 100 therefore gives local N50. With `local_counts=false`, corresponding to the previous balance strategy, L and R instead count current-window leaves in the two subtrees. weight_floor must be nonnegative; setting it to 0.1 adds 0.1 to every candidate's weight. Weights are recomputed at each selection; only temporary-container capacity is reused, not weights across tree updates. It does not modify counts, the tree, or candidate order, and does not move the selected root toward its parent. The expander still determines the window shape.

- **Expander (a window-shape strategy)**: determines how to expand a window from its root. RandomExpander randomly splits expandable nodes until reaching the target size or until no further split is possible.

- **Optimizer (a window-solving strategy)**: provides `init(agent)`, `run(agent, cost, rand)`, and `finish(agent, parent)`. run obtains the window from agent.view() and returns bool. The caller passes cost explicitly; Agent does not store it. init and finish establish and restore counting levels. An optimizer may select and optimize subwindows or solve the current window directly. ExactOptimizer supports randomness and a connected-contraction requirement; its init and finish do nothing.

- **OrderedOptimizer (optimal parenthesization for a fixed order)**: defined in `nestopt/optimizers/ordered.hpp`. Defaults to `connected=true`, allowing a contraction only when its two inputs share an edge. Each call randomly chooses the left/right traversal order at nodes of the current tree, then uses interval DP to find the optimal contraction tree for the resulting leaf order. It does not arbitrarily shuffle leaves and does not guarantee the global optimum over all orders. It retains reusable temporary containers, not another tree; time complexity is O(n^3) and space complexity O(n^2). init and finish are empty and do not switch counting levels. Each call solves one order; the enclosing optimizer organizes repeated iterations.

- **CountedOptimizer (the counting base class for regular optimizers)**: user-defined regular optimizers inherit from it and implement run. Its init asks Agent to establish the current window's counts; finish asks Agent to restore the parent's counting level, if a parent exists, without repairing cost or memory. It has no virtual functions and stores no separate count table. ExactOptimizer and OrderedOptimizer do not inherit from it.

## Data Contracts

- **Ownership**: Tree owns the nodes; Agent does not own Tree. Destruction of either clears their binding. After Tree destruction, Agent may query has_tree or bind another Tree, but cannot keep operating on the old tree. Tree must remain alive during operations, and windows and Backups must not outlive it. Agent cannot be copied or moved. The current view and windows awaiting a return from nested calls must remain alive at stable addresses. Copying a window still shares tree nodes; it is not a tree backup.

- **Window scope**: traverse downward from the root and stop at the leaves. No window leaf contains another; together they cover the subtree. A window with k leaves has k-1 internal nodes.

- **Edges and units**: flat_inds is sorted, contains no duplicates, and refers to the same Tree's flat_edges. Edge IDs equal input TensorNetwork bond IDs. The input header selects actual integer dimensions or log10 dimensions independently of compile-time units. Internally, LOG stores both weights and costs as log10 values; LINEAR stores weights as square roots and costs as ordinary linear values.

- **After slicing**: the sliced edge disappears from every node's flat_inds and from working_lat. Its slot in flat_edges is set to the weight identity; other IDs stay unchanged. tree_cost is the cost of one slice. The log10 total cost of all slices is `cost_domain::to_log(tree_cost()) + sum(log_dimension for each entry in slices)`. Slicing does not change a window's node set, but earlier cost inputs and Backups are stale. Do not restore pre-slicing node values from an old Backup.

- **Cost scope**: this_cost describes a single contraction; a node's contraction_cost covers its entire subtree. A window's internal cost is the sum of this_cost over internal nodes, excluding its leaves and their descendants. TreeWindow does not store cost. choose_sub_window returns the internal cost at selection time, which the caller passes to optimize; exact uses it to set the cap. A node's aggregate cost is not interchangeable with window-internal cost.

- **Cost validity**: exact and ordered maintain correct this_cost, this_weight, and indices, but do not update aggregate cost/max-weight caches. Arrange repairs before reading tree_cost() or tree_memory(). A separate cost value does not change when the tree changes. To get a new window-internal cost, call window.window_cost(), call agent.window_cost() in the current view, expand again, or use the return value of fix_cost().

- **Counting levels**: windows share leaf_num. Each optimizer's init and finish maintain it; Agent invokes these hooks in order. A regular optimizer derived from CountedOptimizer establishes its window's counts before run and restores the parent level after normal return. Exact and ordered do not switch levels; write-back sums the children's existing leaf_num values, keeping parent-window counts correct. Selecting subwindows, building or updating candidate lists, and fix_cost all require correct counts for the relevant window; none switches counting levels itself.

- **Backup scope**: restoration covers only the window interior, not the interiors of its leaves, ancestors, the TN, or RNG state. Backups preserve values as they were; they do not repair them.

- **Shared data**: use the same Agent for nested operations. An optimizer's finish must leave the caller's counts correct; Agent then updates the caller's available roots. There is no current view after the outermost call finishes. The next optimize entry clears that window's old candidate list, and optimizer.init decides whether to establish counts. Do not bypass Agent to run count-dependent operations on a noncurrent window.

## Operations

"Maintains" lists the data that an operation establishes, updates, or restores. "Does not maintain" identifies data that it does not repair; completion of the operation does not imply that those values are correct.

### Top Level: Create a Tree, Obtain a Window, and Optimize It

- **`Tree(lat)`**
  - Purpose: prepare the contraction problem.
  - Maintains: creates original tensor nodes with their indices, weights, and initial costs; establishes the correspondence among working_lat, flat_edges, and global leaves. Sets built=false and leaves slices empty.
  - Does not maintain: does not yet create a complete contraction tree or establish window-level leaf_num counts or available roots.
  - Contract: input must contain at least one tensor and is not modified. Dimensions are converted according to type into the internal numerical domain; tensor_id and flat edge IDs retain the input array indices. Each edge has one endpoint on a tensor (an open index), or two endpoints on two distinct tensors (an internal edge to contract). Hyperedges connecting three or more tensors are unsupported. Self-loops with both ends on the same tensor must be traced out before input.

- **`Agent agent; agent.work_on(tree)`**
  - Purpose: select the Tree for subsequent operations.
  - Maintains: records the Tree and checks that no other Agent is using it. Switching to another Tree while idle clears the previous binding; rebinding the current Tree does nothing extra. Destruction of either Tree or Agent clears the binding.
  - Does not maintain: does not build a tree, modify working_lat, leaves, counts, or values, or set the view.
  - Contract: bind before operating on an existing Tree. Loading a complete tree file does not require this step. After Tree destruction, has_tree is false and accessing tree or performing a tree-dependent operation throws rather than dereferencing the old pointer. work_on requires idle. TensorNetwork is the default input type; the retained legacy net::Network input uses `Agent<LegacyLat>`.

- **`agent.build_tree(preprocessor, builder, rand, build_trials=1)`**
  - Purpose: preprocess, then construct the first complete contraction tree.
  - Maintains: sets state=build during the operation. The preprocessor absorbs tensors in working_lat once. The builder then performs build_trials builds, each joining the same preprocessed nodes using a copy of working_lat. Retains the tree with the lowest contraction_cost, keeping the earlier candidate on a tie. Releases other candidates' newly created internal nodes and repairs the shared leaves' parent pointers to point into the winning tree. Tree.leaves still contains the original tensor nodes. Contraction functions compute new nodes' indices, this_weight, this_cost, contraction_cost, hist_max_weight, and children_num. On success, built=true and state returns to idle.
  - Does not maintain: does not repair existing input-node values, establish window-level counts or available roots, or set the view.
  - Contract: Agent must be bound and idle, Tree unbuilt, and the working TN nonempty. build_trials must be positive. Pass `NonPreprocess{}` to skip preprocessing, or `Preprocess<NodeKey>` or a custom absorption strategy to enable it. Original tensors remain in subtrees under preprocessed nodes; flat edge IDs and weights are unchanged. The builder does not modify the preprocessed working_lat or original leaves. If only one preprocessed node remains, it becomes the tree root directly. If any trial throws or fails to join all leaves, all candidates' new internal nodes are released and no partial tree is installed: built remains false, state returns to idle, and completed preprocessing is retained. build_tree may be called again to retry.

- **`auto sliced = agent.slice()`**
  - Purpose: select an edge and fix its index to one value, minimizing total work when repeating the contraction over all values of that index.
  - Maintains: temporarily sets state=slice. Among remaining edges with dimension greater than 1, selects the minimum of `original bond dimension * whole-tree cost after slicing`. Removes that edge from every node's flat_inds and from working_lat, sets its flat_edges slot to the weight identity, updates affected this_weight and this_cost values, and recomputes contraction_cost and hist_max_weight for the entire tree from the bottom up. Records and returns Slice{edge, log_dimension}, then returns to idle.
  - Does not maintain: does not change tree connections, node addresses, global leaves, children_num, or leaf_num. Does not optimize a new contraction order, restore old Backups, or rewrite them.
  - Contract: Agent must be bound and idle and Tree built. this_cost, this_weight, and indices must be correct; aggregate caches may be stale. As with the previous slice implementation, candidates include internal edges, open indices, and edges inside preprocessed subtrees. If no edge can be sliced, it throws without modifying the tree. Existing windows may still be optimized afterward, but their cost must be obtained again and pre-slicing Backups must not be used.

- **`agent.compact_tree()`**
  - Purpose: obtain the complete current contraction-tree structure as an independent CompactTree.
  - Maintains: exports all contraction relationships using original tensor IDs, and copies all sliced bond IDs and the log10 of their original dimensions. Returns the whole tree even while Agent is optimizing a subwindow.
  - Does not maintain: does not modify the tree, Agent state, or windows; does not read or repair cost, memory, or counts. Later tree changes do not modify the returned list.
  - Contract: Agent must be bound and Tree built. After slicing, returns the structure shared by all slices, with slicing records in the returned object's slices.

- **`auto saved = agent.duplicate_tree()`**
  - Purpose: obtain an independent copy of the entire Tree for later restoration or separate optimization.
  - Maintains: calls `tree.duplicate()` to copy all nodes, node values, global leaves, working_lat, flat_edges, and slicing records, rebuilding pointer relationships within the copy. Returns `std::unique_ptr<Tree<LatType>>`; the copy is a Tree, not a separate snapshot object type.
  - Does not maintain: does not modify the original tree, repair caches, or copy the Agent, windows, optimizer, or RNG state.
  - Contract: Agent must be bound and Tree built. May be called inside an optimizer. The copy has an independent lifetime and may be bound to another Agent. Moving the unique_ptr does not move the Tree object.

- **`agent.save_tree(os)` / `tree.write(os)`**
  - Purpose: write the full Tree to a text stream.
  - Maintains: saves node connections and values, global leaves, working_lat, flat_edges, and slicing records. Reading it back does not require the original TN.
  - Does not maintain: does not copy the tree first, repair caches, change tree or Agent state, or record RNG or optimizer state.
  - Contract: Tree must be built and use the default TensorNetwork type. Calling through Agent also requires a binding. File format version 2 stores original leaves separately from the preprocessed working TN and records the LINEAR/LOG domain; files cannot be read across different domains.

- **`auto saved = Tree<>::read(is)`**
  - Purpose: read an independent Tree from a file.
  - Maintains: validates the file structure and reconstructs relationships among nodes, global leaves, working_lat, flat_edges, and slicing records. Returns an owning unique_ptr with built=true.
  - Does not maintain: does not modify an existing Tree, bind an Agent, or repair aggregate cost or memory stored in the file.
  - Contract: include `tree/io.hpp`. Invalid, truncated, or empty-tree files cause errors. Version 1 is also supported: original leaves are recovered from the whole tree while preserving the file's preprocessing groups.

- **`tree = agent.load_tree(*saved)` / `tree = agent.load_tree(is)`**
  - Purpose: create and bind a new Tree from another Tree or an input stream.
  - Maintains: temporarily sets state=load. Loading from a Tree first duplicates it without consuming or modifying the source; loading from a stream reads directly without an extra copy. Preserves original leaves, preprocessed working_lat, flat_edges, and slicing records. Recomputes contraction_cost and hist_max_weight for the entire tree, including subtrees below preprocessed leaves. Returns an owning unique_ptr with built=true, binds Agent to it, and returns to idle.
  - Does not maintain: does not modify any existing Tree; does not recompute this_cost, this_weight, indices, or counts; does not restore RNG or optimizer state.
  - Contract: Agent must be idle and unbound; a source Tree must be built. Input this_cost and this_weight must be correct, but aggregate caches may be stale. Repair does not depend on leaf_num. Destruction of the returned Tree automatically clears the Agent binding. A failed read leaves Agent unbound.

- **`agent.load_tree(compact_tree)`**
  - Purpose: build the current Tree from a supplied contraction order.
  - Maintains: joins original tensor nodes, restores slicing using input bond IDs, and computes indices, this_weight, this_cost, contraction_cost, hist_max_weight, and leaf counts. On success, built=true; the Tree object and Agent binding remain the same.
  - Does not maintain: does not run preprocessing or a random builder, restore prior preprocessing groups, RNG or optimizer state, or build a window's available-root list.
  - Contract: Agent must be bound and idle. Tree must have been constructed from the original TN and remain unbuilt. Input pairs use original tensor IDs, with the result retaining the left ID. Global leaves remain the original tensors. An omitted slice section means no sliced bonds.

- **`tree.global_window()`**
  - Purpose: obtain a window covering all original tensors, with the complete tree's top node as root and Tree.leaves as window leaves.
  - Maintains: establishes the global window's root, leaves, and internal nodes.
  - Does not maintain: does not repair node values, establish this level's leaf_num counts or available roots, or change Agent's view.
  - Contract: Tree must be built. This window includes lower-level contractions fixed by preprocessing and is not the examples' default optimization entry point.

- **`tree.preprocessed_window()`**
  - Purpose: obtain the usual optimization window while retaining lower-level contractions fixed by preprocessing.
  - Maintains: uses the complete tree's top node as root and the tree nodes referenced by working_lat as leaves; establishes internal nodes.
  - Does not maintain: does not repair node values, establish this level's leaf_num counts or available roots, or change Agent's view.
  - Contract: Tree must be built, and preprocessing-group subtrees must remain intact. Without preprocessing, this has the same scope as global_window. Before the first optimize call there is no current view; obtain internal window cost through `window.window_cost()`, not tree_cost, which includes preprocessing costs.

- **`tree.preprocessing_summary()`**
  - Purpose: report the number and total contraction cost of the fixed preprocessing contractions below the working-network frontier.
  - Maintains: sums each disjoint frontier subtree's cached `contraction_cost` with the configured LINEAR/LOG cost-domain operation and returns `PreprocessingSummary{contractions, total_cost}`.
  - Does not maintain: does not include builder or optimizer contractions above the preprocessing frontier, repair caches, or modify the tree.
  - Contract: Tree must be built and the preprocessing subtrees' cumulative costs must be current. A zero contraction count represents zero preprocessing cost; callers should report its log10 value as `-inf` rather than converting the internal additive-zero sentinel.

- **`TreeWindow(tree, root, leaves)`**
  - Purpose: create a window from an explicit root and leaves instead of obtaining a global window.
  - Maintains: establishes the specified window's root, leaves, and internal nodes.
  - Does not maintain: does not repair node values, establish this level's leaf_num counts or available roots, or change Agent's view.
  - Contract: Tree must be built, and leaves must be nonempty and satisfy the window-scope constraints. Construction does not compute cost.

- **`agent.optimize(global, optimizer, cost, rand)`**
  - Purpose: start the complete optimization process by passing the global window to an optimizer.
  - Maintains: sets the current view, clears the old candidate list, and calls optimizer.init(agent), optimizer.run(agent, cost, rand), and optimizer.finish(agent, nullptr) in order. Returns run's bool; view returns to nullptr when the outermost call finishes. The optimizer maintains counts. Cost is passed unchanged, not stored or recomputed.
  - Does not maintain: does not perform additional aggregate-value repair or automatically accept or restore the tree.
  - Contract: Tree must be built, and Agent must be idle or optimizing. global must belong to the same Tree and have a valid scope. During the operation state=optimize; normal return or an exception restores the previous state. The optimizer operates on the current view. Nested and leaf-level optimization use the same interface without extra entry or exit calls.

- **`agent.tree_cost()`**
  - Purpose: read the entire tree's aggregate contraction cost.
  - Maintains: nothing; reads the root's existing contraction_cost.
  - Does not maintain: repairs no values.
  - Contract: Tree must be built, and the caller must have arranged aggregate-cost repair.

- **`agent.tree_memory()`**
  - Purpose: read the size of the largest tensor in the current contraction tree.
  - Maintains: reads the root's existing hist_max_weight and converts it to an actual tensor element count, including original tensor leaves.
  - Does not maintain: repairs no values and does not compute the total memory of simultaneously live tensors.
  - Contract: Tree must be built, and the caller must have arranged hist_max_weight repair. In both LINEAR and LOG domains, the return value is an actual element count, not bytes. The caller decides whether to take its logarithm.

- **`window.window_cost()` / `agent.window_cost()`**
  - Purpose: obtain internal window cost. A window can be queried directly; the Agent interface calls the same method on its current view.
  - Maintains: sums this_cost over internal nodes on every call, excluding window leaves and their descendants. A single-node window returns the additive identity of the current numerical domain.
  - Does not maintain: does not repair aggregate cost/max-weight caches, modify counts, candidate lists, or the view, or store the result.
  - Contract: the internal_nodes list and this_cost values must be correct. The query does not depend on valid leaf_num or aggregate caches. The window interface is usable before and after optimize; the Agent interface requires an active optimizer. It queries the subwindow while inside it and the parent window after returning.

### Nested Optimization: Optimize a Window Through Its Subwindows

These operations can be composed inside a user-defined `optimizer.run(agent, cost, rand)`. The current window is `*agent.view()`. After selecting a sub_window, pass it to the next optimizer level using the same Agent. The caller decides iteration counts, whether to rebuild, and whether to accept results.

- **`agent.rebuild_window(builder, rand)`**
  - Purpose: rebuild the current window's internal contraction tree with a builder. This step is optional; an optimizer may retain the current tree instead.
  - Maintains: reuses internal nodes to establish window connections and compute indices, this_weight, this_cost, contraction_cost, hist_max_weight, and children_num. Computes new internal-node counts from the leaves' current leaf_num values and clears this window's old available-root list.
  - Does not maintain: does not repair the interiors of leaves or ancestor aggregate values, separately accumulate window-internal cost, or update the parent's available-root list.
  - Contract: this is a rebuild of the current window inside an optimizer, in optimize state, not the initial idle-state build_tree. The root address, node pool, interiors of leaf subtrees, Tree.working_lat, and edge weights remain unchanged. The builder must join every window leaf; leaf values must be correct. Back up first if failure restoration is required.

- **`auto [sub_window, cost] = agent.choose_sub_window(chooser, expander, size, rand)`**
  - Purpose: choose a subwindow of the current window by selecting its root with the chooser and expanding it with the expander.
  - Maintains: builds available roots from existing leaf_num values when necessary. Produces the subwindow's root, leaves, and internal_nodes and returns `std::pair<TreeWindow, double>` containing the window and its internal cost accumulated during expansion, without an extra traversal.
  - Does not maintain: does not initialize or repair leaf_num or repair indices, cost, or weight. leaf_num still refers to the parent window's counting level.
  - Contract: size must be at least 2. A candidate root must cover at least `max(floor(0.8*size),3)` parent-level leaves, or at least 2 when size=2. No candidates is an error. The actual subwindow leaf count is the smaller of the target size and the root's parent-level leaf count. A chooser implements `run(window,rand)` and returns a node from window.available_nodes(); an expander implements `run(window,root,size,rand)` and returns a complete WindowExpansion. The strategies can be combined independently.

- **`agent.back_up(sub_window)`**
  - Purpose: save a subwindow for restoration after rejecting an update.
  - Maintains: saves only the original address and a node copy for each internal_nodes entry, including connections and node values. No parent/child ordering of the list is required.
  - Does not maintain: does not repair the current tree or save the interiors of leaf subtrees or ancestor state. Stale values are copied unchanged. The caller retains the separate cost input; it is not part of Backup.
  - Contract: does not modify the tree or view. The window structure must be valid, and subsequent updates must preserve the original frontier and node pool. `agent.back_up()` backs up the current view.

- **`agent.optimize(sub_window, sub_optimizer, cost, rand)`**
  - Purpose: optimize a subwindow and leave the parent window ready for further selections.
  - Maintains: temporarily switches view to sub_window, then calls sub_optimizer.init(agent), run(agent, cost, rand), and finish(agent, parent). During finish, view is still the subwindow and parent is the caller's window. Agent then updates the parent's existing available-root list and restores the original view. finish is called whether run returns true or false, even if no candidate list exists. Passing the current view itself does not call init or finish again. The sub_optimizer maintains subwindow values.
  - Does not maintain: does not recompute or store the cost input or perform additional repair of aggregate contraction_cost, hist_max_weight, or ancestor caches.
  - Contract: call inside the current optimizer.run. sub_window must lie within the current view, and optimization must retain the frontier and node pool. The user organizes backup, acceptance, and rollback; false does not imply rollback. If init or run throws, finish is not called. Agent returns to the caller's view and clears candidate lists, but the tree may be partially modified, is not restored automatically, and may have invalid counts. Restore before continuing. Regular optimizers may inherit CountedOptimizer for counting hooks; custom hooks must preserve or restore parent-level counts before normal return.

- **`agent.restore(sub_window, saved)`**
  - Purpose: restore a subwindow and leave the parent ready for further selections.
  - Maintains: writes saved copies back into the original nodes, restores subwindow connections and values, and repairs the children's parent pointers. When a current view exists, restores parent-level leaf_num and updates available roots. The subwindow prepares its own selection state when it next selects a window.
  - Does not maintain: does not modify the leaves or internal_nodes lists or their order, repair the interiors of leaves or ancestor aggregate values, or recompute internal window cost. Node values return to their backed-up values, which were not necessarily correct at backup time.
  - Contract: if a current view exists, it must be the enclosing parent window or sub_window itself. The explicit-sub_window overload can also restore after the outermost optimize returns, when no active counting level needs maintenance. saved must belong to sub_window, whose frontier and node pool must not have been replaced. The root address and external parent remain unchanged. A backup can be reused. `agent.restore(saved)` restores the current view. If proposed values were already propagated to ancestors, also call `agent.fix_ancestors(sub_window)` after restoration.

- **`agent.update_available_nodes(sub_window)`**
  - Purpose: update the parent's existing available-root list after directly modifying a subwindow.
  - Maintains: uses current leaf_num values to update affected nodes' membership in the available-root list. Does nothing if no candidate list has been built.
  - Does not maintain: does not prepare, switch, or restore leaf_num, or repair indices, cost, or weight.
  - Contract: leaf_num must already be correct for the current view, and the subwindow's frontier and node pool must remain unchanged. agent.optimize and agent.restore already handle this update; do not repeat it afterward.

- **`double cost = agent.fix_cost()`**
  - Purpose: repair aggregate values in the current window after a batch of subwindow optimizations.
  - Maintains: recomputes internal nodes' contraction_cost, hist_max_weight, and leaf_num. Returns the sum of internal this_cost values, excluding costs inside window leaves.
  - Does not maintain: does not repair flat_inds, this_cost, this_weight, children_num, interiors of leaves, or ancestor aggregate values. The returned cost is not stored in the window.
  - Contract: this_cost, this_weight, and leaf aggregate values must be correct. Traversal stops directly at leaf_num=1 in the current view without resetting the counting frontier. Call before this level's run returns when the caller needs correct aggregate values. `agent.fix_cost(true)` also repairs ancestors afterward.

- **`agent.fix_ancestors(sub_window)`**
  - Purpose: propagate changes upward once the subwindow's aggregate values are correct.
  - Maintains: recomputes contraction_cost and hist_max_weight from sub_window.root's parent up to the complete tree's top node.
  - Does not maintain: does not enter the subwindow, repair leaf_num, change view, or recompute internal window cost.
  - Contract: aggregate values must be correct at the subwindow root and at the other children along the ancestor chain. `agent.fix_ancestors()` repairs upward from the current view's root.

- **`agent.set_leaves(new_leaves)`**
  - Purpose: change where traversal stops in the current window when continuing optimization at a different coarsening level.
  - Maintains: updates the current view's leaves and internal_nodes, clears old candidate lists, and establishes leaf_num for the new frontier.
  - Does not maintain: does not repair node values, recompute cost, or synchronize Tree.leaves or other windows' lists.
  - Contract: new_leaves must be a valid frontier. This changes the window's scope, not the tree topology, and does not execute a coarsening algorithm. Old cost does not represent the new scope's internal cost. Before nested optimize returns, retain the frontier of the window originally passed in. To optimize a different frontier independently, create another window and pass it to a subsequent outermost optimize call.

### Leaf-Level Optimization: Solve the Window Directly

The innermost level uses the same optimize interface, with ExactOptimizer or OrderedOptimizer as sub_optimizer. They solve the supplied sub_window directly rather than selecting smaller windows.

- **`agent.optimize(sub_window, exact, cost, rand)`**
  - Purpose: directly solve and update the subwindow's contraction tree without another optimizer level.
  - Maintains: within the subwindow view, exact maintains tree connections, flat_inds, this_weight, this_cost, and children_num, and updates internal-node leaf_num by summing the children's existing counts. init and finish are empty: parent-level counts are retained throughout, with no count traversal on entry or exit. Agent updates the parent's available roots on return.
  - Does not maintain: does not repair aggregate contraction_cost, hist_max_weight, or ancestor caches, or update the caller's cost variable.
  - Contract: the subwindow root address, node pool, and interiors of leaf subtrees remain unchanged. Input leaf_num must be correct for the caller's level. The exact view is used only to read and write the window; count-dependent operations such as choose_sub_window or fix_cost must not be used there as if counts described the small window. The supplied cost is the exact kernel's cap input; use the value returned by selection or explicitly recompute internal window cost. false means no solution was found and the tree is unchanged; true does not guarantee a strict decrease. The caller may batch exact updates before fix_cost rather than repairing ancestors every time.

- **`agent.optimize(sub_window, ordered, cost, rand)`**
  - Purpose: randomly obtain a leaf order compatible with the current tree, then find the optimal parenthesization for that order.
  - Maintains: reuses all internal nodes and maintains connections, flat_inds, this_weight, this_cost, children_num, and caller-level leaf_num. Does not reorder window.leaves or internal_nodes. Agent updates the parent's available roots on return.
  - Does not maintain: does not repair aggregate contraction_cost, hist_max_weight, or ancestor caches, or update cost. The cost parameter is retained for a uniform calling interface; ordered does not use it as a cap or read leaf aggregate costs.
  - Contract: the root address, root indices buffer, and interiors of leaf subtrees remain unchanged. Input leaf_num must be correct for the caller's level. As with exact, do not use operations that require small-window counts inside this solver. false means the order has no valid connected contraction tree and leaves the tree unchanged; connected=false allows outer products. If the original tree satisfies the connectivity requirement, it belongs to the search space, so the result is theoretically no worse, apart from small floating-point approximation differences. The caller explicitly runs fix_cost after a batch of updates.
