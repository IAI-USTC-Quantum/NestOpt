# NestOpt API Reference: Objects and Operations

[English](reference.md) | [简体中文](reference.zh-CN.md)

See the [algorithm guide](algorithms.md) for the update rules, cost model, and proofs.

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
  - `state()`: idle, build, optimize, or slice. Initial build_tree and slice may start only from idle; optimize may start from idle or optimize. Loading belongs to Tree and does not bind an Agent. Normal return or an exception restores the previous state.
  - Bound Tree: `work_on(tree)` selects the full tree for building and optimization. An optional `work_on(tree, component_root)` restricts a caller's search to one complete connected-component subtree. Programs search components separately when connected output is required. A Tree can have only one Agent at a time.
  - `has_tree()`: whether the Agent is still bound to a live Tree. Destroying the Tree automatically clears the binding, after which this returns false and the Agent's destructor will not access that Tree. Destroying the Agent first also clears the binding; no particular destruction order is required.
  - Initial construction: `build_tree(preprocessor, builder, rand, build_trials=1)` preprocesses working_lat, then joins the preprocessed leaves. With multiple builds, it retains the lowest-cost tree. Tree stores data and does not itself provide preprocess/build operations.
  - `view()`: a pointer to the window currently being optimized, or nullptr outside the outermost optimize call. Managed by optimize; users do not switch it manually.
  - `component_root()`: the search boundary, unchanged by nested window switches. With explicit component binding, optimization cannot enter another component or the merges above it. `component_scoped()` distinguishes this binding from the general whole-tree form. Slicing invalidates an explicit component binding; rebind before optimizing again.
  - Window operations: directly implements subwindow selection, building, optimization, backup, restoration, value repair, counting, and available-root maintenance. These operations are not forwarded to TreeWindow. TreeWindow holds window data and read-only queries; each window retains its own available-root list. Ordinary operations use the current view; optimize temporarily enters a subwindow and then returns.
  - Cost and memory queries: tree_cost() and tree_memory() read the full tree's aggregate caches; component_cost() reads the bound component's full cumulative cost, including frozen frontier subtrees. window_cost() sums only the current window's internal contractions. None repairs caches or switches the view.

- **WindowExpansion (an expansion result)**: window leaves, internal nodes, and the cost accumulated during expansion. Cost is returned separately from the window and is not stored in TreeWindow.

- **Preprocessor (a preprocessing strategy)**: determines which tensors may be absorbed in advance. `nestopt::Preprocess<NodeKey>` accepts `PreprocessMode::none`, `bounded`, or `unbounded`, plus an optional `avoids` set. `bounded` applies $q o \le p$ to one or two neighbors, with $q=1$ when there is no second neighbor; initial-state tensors can therefore be absorbed. It bounds optimal dense-FLOP degradation by the fixed contraction cost, rather than preserving the unconstrained optimum. `NonPreprocess` is the no-op compatibility strategy.

- **GreedyBuilder (initial or window construction)**: defined in `nestopt/builders/greedy.hpp`. Public fields `costmod=1` and `temperature=0` must be finite, with `costmod>0` and `temperature>=0`. `run(lat, absorb, contract, rand)` joins all input nodes and returns the resulting node value. It uses the [Cotengra size-score convention](https://cotengra.readthedocs.io/en/latest/autoapi/cotengra/pathfinders/path_basic/index.html): `s = S_AB/costmod - costmod*(S_A+S_B)`. `S` is the physical element count, not the stored square-root weight in LINEAR mode. Scores are compared by sign and log magnitude to avoid exponentiating large LOG-domain sizes. At zero temperature it minimizes `s` without consuming RNG draws. At positive temperature it minimizes `sign(s)*ln(abs(s)) - temperature*Gumbel`, taking the signed-log term as 0 for `s=0`. Candidate priorities are cached until an endpoint changes; exact priority ties keep insertion order. Following cotengrust 0.2.1, each nonunit parallel bond adds an independently perturbed initial candidate; after a merge, only one candidate per distinct neighbor is added. All parallel bonds between the selected tensors are contracted together; dangling legs contribute to tensor sizes. A lazy-invalidating heap updates only pairs touching the new tensor. After all effective connected pairs are exhausted, component outputs are merged smallest-first without random draws. Dimension-one bonds do not connect search components, but remain in the source network and cost accounting. Parameters are fixed per call; it stores no tree, population, preprocessing policy, or cross-call RNG/cache state. Use `Agent::build_tree(..., build_trials)` for repeated candidates and best-FLOP selection, or `Agent::rebuild_window` for a window. Self-loops and hyperedges are unsupported, as in `TensorNetwork`. This native rule-level implementation does not reproduce Rust hash-map iteration order, float32 precision or random streams.

- **Chooser (a root-selection strategy)**: determines which root to select. RandomRootChooser samples uniformly from available roots. BalanceRootChooser samples with weight `4*L*R/(L+R)^2 + weight_floor`; more similar left and right sizes give a larger weight.

- **BalanceRootChooser (selects roots by left/right balance)**: defined in `nestopt/window/root_choosers/balance.hpp`. Defaults to `local_counts=true` and `weight_floor=0`, corresponding to the previous local_balance strategy. L and R count visible nodes within `floor(target size/2)` levels below the left and right children, respectively. Each child counts as the first level, and traversal stops at a current window leaf. Target size 100 therefore gives local N50. With `local_counts=false`, corresponding to the previous balance strategy, L and R instead count current-window leaves in the two subtrees. weight_floor must be nonnegative; setting it to 0.1 adds 0.1 to every candidate's weight. Weights are recomputed at each selection; only temporary-container capacity is reused, not weights across tree updates. It does not modify counts, the tree, or candidate order, and does not move the selected root toward its parent. The expander still determines the window shape.

- **FlopsRootChooser / SizeRootChooser (weighted random roots)**: defined in `nestopt/window/root_choosers/flops.hpp` and `size.hpp`. The score is the node's local contraction FLOPs (`this_cost`) or physical intermediate tensor size (`this_weight` converted from the configured cost domain), not cumulative cost or historical peak size. Probability is proportional to `score^(1 / weight_power)`, with `weight_power=2` by default; it must be finite and positive. Log-score normalization avoids overflow. Each call recomputes weights without changing nodes or candidate order. Use `run(window,rand)` with a prepared window, or `run(roots,rand)` with an application-filtered, nonempty `std::vector<TreeNode*>`; local scores must be up to date. The shared implementation uses the named `RootWeight::{flops,size}` enum.

- **Expander (a window-shape strategy)**: determines how to expand a window from its root. `RandomExpander`, `BFSExpander` and `DFSExpander` are defined in `nestopt/window/expanders/random.hpp`, `bfs.hpp` and `dfs.hpp`. Random expansion splits randomly chosen expandable nodes. BFS visits shallow nodes first, enqueueing the child with fewer current-window leaves first; DFS descends into the child with more current-window leaves first. The deterministic strategies share an implementation selected by `TraversalOrder::{bfs,dfs}` and do not draw random numbers. All three stop at the target size or the root's full effective frontier, treat current-window leaves as opaque, and return complete `WindowExpansion` results. They reuse unshared buffers without overwriting lists held by live windows or copied expanders.

- **Optimizer (a window-solving strategy)**: provides `init(agent)`, `run(agent, cost, rand)`, and `finish(agent, parent)`. run obtains the window from agent.view() and returns bool. The caller passes cost explicitly; Agent does not store it. init and finish establish and restore counting levels. An optimizer may select and optimize subwindows or solve the current window directly. ExactOptimizer supports randomness and a connected-contraction requirement; its init and finish do nothing.

- **OrderedOptimizer (optimal parenthesization for a fixed order)**: defined in `nestopt/optimizers/ordered.hpp`. Defaults to `connected=true`, allowing a contraction only when its two inputs share an edge. Each call randomly chooses the left/right traversal order at nodes of the current tree, then uses interval DP to find the optimal contraction tree for the resulting leaf order. It does not arbitrarily shuffle leaves and does not guarantee the global optimum over all orders. It retains reusable temporary containers, not another tree; time complexity is O(n^3) and space complexity O(n^2). init and finish are empty and do not switch counting levels. Each call solves one order; the enclosing optimizer organizes repeated iterations.

- **CountedOptimizer (the counting base class for regular optimizers)**: user-defined regular optimizers inherit from it and implement run. Its init asks Agent to establish the current window's counts; finish asks Agent to restore the parent's counting level, if a parent exists, without repairing cost or memory. It has no virtual functions and stores no separate count table. ExactOptimizer and OrderedOptimizer do not inherit from it.

- **AnnealingOptimizer (one temperature segment)**: defined in `nestopt/reference_optimizer/annealing.hpp`; inherits CountedOptimizer. `schedule` configures the temperature endpoints, per-attempt cooling factor, connectivity and energy. `stop`, `best_policy` and independent output/save callbacks control execution. Fixed-temperature runs use equal endpoints; rotations remain direct kernel calls.

- **Reference optimizers**: `nestopt/reference_optimizer/` provides `LocalOptimizer`, `NestedOptimizer`, `AnnealingOptimizer`, and `ForestOptimizer<Optimizer>`. Each owns stopping settings, output/save callbacks and its invocation identifier, and runs through `Agent::optimize`. Programs parse options, assemble algorithms and supply file callbacks.

The Greedy score subtraction treats `abs(ln(added) - ln(removed)) <= 1e-12` as zero. This small relative cancellation tolerance prevents floating-point residue at a true zero from being amplified by the signed logarithm. Other priorities use their computed floating-point ordering; equal mathematical scores need not be bitwise identical across cost domains or compilers.

The 2026-11-04 alignment targets the Rust backend, without an additional Python-compatibility mode. The repeated three-tensor equal-score test selected the pair with two parallel bonds in 2003/4096 native trials, 2014/4096 Python trials and 2025/4096 Rust trials, consistent with probability 1/2. The dimension-one fixture now has total cost 20200 in all three implementations. General simplification remains caller policy; official comparisons use `simplify=False`. Tie ordering and numerical representation still matter: on PEPS 24x24, `costmod=1`, `temperature=0`, `simplify=False`, single returned log10 costs were 27.7290 (native), 25.6388 (Python), and 30.7135 (Rust); the first divergent choices had equal scores. These are untuned consistency checks, not a performance ranking or a claim of identical seeded paths.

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

- **`agent.work_on(tree, component_root)` / `agent.work_on(tree)`**
  - Purpose: bind the whole Tree for building/search, or optionally restrict optimization to one component.
  - Maintains: records the Tree and search boundary, checks exclusive Agent ownership, and validates an explicit component root against `tree.component_roots()`. Rebinding the same Tree can select a different component. Destruction of either object clears the binding.
  - Does not maintain: does not build a tree, modify working_lat, leaves, counts, or values, or set the view.
  - Contract: work_on requires idle. The explicit component form requires a built Tree and a complete component subtree; it rejects mixed-component starting orders without modifying them. Tree loading and binding are separate operations. TensorNetwork is the default input type; legacy net::Network input uses `Agent<LegacyLat>`.

- **`agent.build_tree(preprocessor, builder, rand, build_trials=1)`**
  - Purpose: preprocess, then construct the first complete contraction tree.
  - Maintains: sets state=build during the operation. The preprocessor absorbs tensors in working_lat once. The builder then performs build_trials builds, each joining the same preprocessed nodes using a copy of working_lat. Retains the tree with the lowest contraction_cost, keeping the earlier candidate on a tie. Releases other candidates' newly created internal nodes and repairs the shared leaves' parent pointers to point into the winning tree. Tree.leaves still contains the original tensor nodes. Contraction functions compute new nodes' indices, this_weight, this_cost, contraction_cost, hist_max_weight, and children_num. On success, built=true and state returns to idle.
  - Does not maintain: does not repair existing input-node values, establish window-level counts or available roots, or set the view.
  - Contract: Agent must be bound and idle, Tree unbuilt, and the working TN nonempty. build_trials must be positive. Pass `NonPreprocess{}` to skip preprocessing, or `Preprocess<NodeKey>` or a custom absorption strategy to enable it. Original tensors remain in subtrees under preprocessed nodes; flat edge IDs and weights are unchanged. The builder does not modify the preprocessed working_lat or original leaves. If only one preprocessed node remains, it becomes the tree root directly. If any trial throws or fails to join all leaves, all candidates' new internal nodes are released and no partial tree is installed: built remains false, state returns to idle, and completed preprocessing is retained. build_tree may be called again to retry.

- **`auto sliced = agent.slice()`**
  - Purpose: select an edge and fix its index to one value, minimizing total work when repeating the contraction over all values of that index.
  - Maintains: temporarily sets state=slice. Among remaining edges with dimension greater than 1, selects the minimum of `original bond dimension * whole-tree cost after slicing`. Removes that edge from every node's flat_inds and from working_lat, sets its flat_edges slot to the weight identity, updates affected this_weight and this_cost values, and recomputes contraction_cost and hist_max_weight for the entire tree from the bottom up. Records and returns Slice{edge, log_dimension}, then returns to idle.
  - Does not maintain: does not change tree connections, node addresses, global leaves, children_num, or leaf_num. Does not optimize a new contraction order, restore old Backups, or rewrite them.
  - Contract: Agent must be bound and idle and Tree built. this_cost, this_weight, and indices must be correct; aggregate caches may be stale. Candidates include internal edges, open indices, and edges inside preprocessed subtrees. If no edge can be sliced, it throws without modifying the tree. After slicing, obtain fresh costs and component roots, rebind an explicitly scoped Agent, and discard pre-slicing backups. A split component may require an explicitly rebuilt component-wise tree before further scoped optimization.

- **`tree.compact_tree()` / `agent.compact_tree()`**
  - Purpose: obtain the complete current contraction-tree structure as an independent CompactTree.
  - Maintains: exports all contraction relationships using original tensor IDs, and copies all sliced bond IDs and the log10 of their original dimensions. Returns the whole tree even while Agent is optimizing a subwindow.
  - Does not maintain: does not modify the tree, Agent state, or windows; does not read or repair cost, memory, or counts. Later tree changes do not modify the returned list.
  - Contract: Tree must be built; the Agent convenience method additionally requires a binding. After slicing, returns the structure shared by all slices, with slicing records in the returned object's slices.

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

- **`tree.fix_cost()`**
  - Purpose: repair cumulative cost and peak-size caches after reading or copying a Tree.
  - Maintains: recomputes contraction_cost and hist_max_weight throughout the full tree, including frozen preprocessing subtrees, without relying on scratch leaf_num counts.
  - Does not maintain: does not recompute this_cost, this_weight, indices, or counts, bind an Agent, or restore optimizer/RNG state.
  - Contract: Tree must be built and local values correct. Include `tree/io.hpp`. Replace the former Agent load operation with `Tree<>::read(input)` or `source.duplicate()`, then `tree->fix_cost()` and explicit `agent.work_on(*tree, root)`.

- **`tree.load_tree(compact_tree)`**
  - Purpose: build an unbuilt Tree from a supplied contraction order, independently of Agent.
  - Maintains: joins original tensor nodes, restores slicing using input bond IDs, and computes indices, this_weight, this_cost, contraction_cost, hist_max_weight, and leaf counts. On success, built=true.
  - Does not maintain: does not run preprocessing or a random builder, restore prior preprocessing groups, RNG or optimizer state, or build a window's available-root list.
  - Contract: include `tree/io.hpp`. Tree must have been constructed from the original TN and remain unbuilt. Input pairs use original tensor IDs, with the result retaining the left ID. Global leaves remain the original tensors. An omitted slice section means no sliced bonds.

- **`tree.component_roots()` / `tree.component_window(root)` / `tree.component_windows()`**
  - Purpose: identify connected components of the working TN and obtain their optimization windows.
  - Maintains: computes connectivity using two-ended working-network edges, treating preprocessing subtrees as opaque tensors. Dangling indices do not connect components. Each window retains the working frontier's original order. Component roots must occur as complete subtrees below the explicit cross-component merges.
  - Does not maintain: does not rearrange imported trees, change top-level merges, repair cost caches, or bind an Agent.
  - Contract: Tree must be built. A starting order that interleaves incomplete components is rejected. Requery after slicing or other connectivity changes; returned pointers/windows must not outlive their nodes.

- **`tree.is_component_separated()`**
  - Returns whether every connected component is a complete subtree containing only connected contractions, with cross-component outer products confined to the top. A connected component containing an outer product that is later reconnected does not satisfy this property.
  - Includes frozen preprocessing descendants. Dangling indices do not connect components. Returns false for an unbuilt tree or an incompatible structure; does not modify topology, caches or the Agent binding. This structural property does not prescribe the order of the top merges.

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

- **`agent.optimize(window, optimizer, cost, rand)`**
  - Purpose: start an optimizer on a whole-tree or local window within the current binding.
  - Maintains: sets the current view, clears the old candidate list, and calls optimizer.init(agent), optimizer.run(agent, cost, rand), and optimizer.finish(agent, nullptr) in order. Returns run's bool; view returns to nullptr when the outermost call finishes. The optimizer maintains counts. Cost is passed unchanged, not stored or recomputed.
  - Does not accept or restore candidates automatically. Only a required connected-output repair also refreshes aggregate values; otherwise cost repair remains the optimizer's responsibility.
  - Contract: Tree must be built, and Agent must be idle or optimizing. The window must belong to the same Tree and lie within the bound component and current parent window. These root-boundary checks also run in release builds. During the operation state=optimize; normal return or an exception restores the previous state. Nested and leaf-level optimization use the same interface.

- **`agent.component_cost()`**
  - Reads an explicitly bound component root's cumulative contraction_cost, including fixed frontier-subtree costs. For whole-tree binding it reads the whole-tree cost. It does not repair caches. After a local update or restore, repair ancestors before querying the full-tree cost.

- **`agent.set_require_connected_output(value)` / `agent.require_connected_output()`**
  - Defaults to true and may be changed only while idle. It requires a connected window on return from the outermost `optimize`, not at every intermediate step. Disconnected networks are optimized component by component; their unavoidable top-level outer products remain outside these windows. False disables the output requirement, not connected optimizers.
  - `window.connected` means every contraction above its opaque frontier is connected. Public window construction establishes the initial tag once. Selected subwindows inherit the current tag without scanning. A distinct child inherits again on entry and, on return, applies `parent.connected &= child.connected` to its direct parent only. Same-window nested calls share the tag and do not publish to the caller early. `window.parent` points to the active direct caller and is restored on return.
  - `agent.validate_connected(true)` rejects a false tag; Debug builds additionally check the invariant. Exact, Ordered, Local and SA check their own `connected` setting this way. Unrestricted updates conservatively leave false, even if the resulting tree happens to contain no outer products. A false parent is never upgraded by a true child or a restored snapshot.
  - `agent.reorder_connected()` repairs only the current window, preserving its root, reusable nodes and opaque frontier. It alone can upgrade that window's existing false tag. It throws if the window itself contains independent components. `agent.finish_connected_output()` performs this repair only for the outermost invocation when required, and refreshes costs before final callbacks. The Agent also enforces this condition on normal return. SA-to-LO repairs between stages when the following LO requires connected input.
  - Per-node connectivity caching, invalidation and root filtering have been removed. `agent.is_connected(root)` remains an uncached diagnostic of induced-network connectivity, which is different from the window tag. Effective connectivity ignores dimension-one bonds but preserves their indices and costs. `agent.validate_connected_tree()` explicitly checks whole-tree component separation when the output requirement is enabled.

- **`prepare_connected_search(agent, window, rand)`**
  - Include `nestopt/component_search.hpp`. Removes internal outer products by carrying disconnected pieces upwards along the original tree until they can be joined through real bonds. If several connected pairs are available, it chooses the lowest local contraction cost. The complete component outputs are then joined smallest-first by element count, reinserting each product into the size queue. No RNG is consumed.
  - Requires an idle, whole-tree-bound Agent and a whole-tree window exposing the contractions to rearrange. Reuses the original internal-node pool and global root, recomputes costs and peak sizes, and refreshes the supplied window's nodes and candidate cache. Already component-separated interiors remain unchanged. Frozen frontier subtrees are not unfolded; hidden outer products raise an error. Returns whether the tree changed; with filtering off, returns false without doing anything.
  - LO, NLO, SA and Forest programs call it before saving the initial restart snapshot or logging the initial cost, including zero-update runs and resume. The Cotengra comparison driver also calls it when filtering is enabled; its unrestricted SA mode is unchanged. Component searches then leave the top fixed. This preparation is not a claim of global FLOP optimality.

- NLO uses the enclosing window root's cumulative cost for acceptance. Component dispatch keeps unrelated components outside that window. Program logs and final best-result selection still use the full-tree cost.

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
  - Contract: size must be at least 2. A candidate root covers at least `max(floor(0.8*size),3)` parent-level leaves, or at least 2 when size=2. There is no connectivity filter. The optimizer caps its requested size by the current component's frontier size. No candidates is an error; the programs check for this and stop cleanly. The actual subwindow leaf count is the smaller of the target size and the root's parent-level leaf count. A chooser implements `run(window,rand)` and returns a node from window.available_nodes(); an expander implements `run(window,root,size,rand)` and returns a complete WindowExpansion.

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

### Simulated Annealing

`AnnealingOptimizer` runs NNI attempts through a configurable temperature segment, checking its own `stop.max_steps` and `stop.time_limit_s`. It samples uniformly from internal nodes other than the window root, then selects one child to exchange with the sibling. The same edge and side reverse the move. `schedule.connected=true` requires a true window tag and preserves connected contractions, rejecting disconnected proposals without resampling. False allows outer products and leaves a false tag; no per-rotation connectivity cache or root filtering is used. When SA is the outermost invocation and connected output is required, it repairs both the returned tree and exported best snapshot before final reporting. Nested SA leaves repair to its caller.

Metropolis uses $E=\log_{10}F$. With the default `RotationEnergy::global`, $F$ is the cumulative cost of the fixed window, including fixed frontier costs but excluding components outside that window. With `RotationEnergy::local`, $F$ is the sum of the two changed nodes' own merge costs (`this_cost`), not their cumulative subtree costs. The sign of a cost change is the same; its relative magnitude can differ. Metropolis accepts improvements and ties, and accepts an increase with probability $\exp[-(E'-E)/T]$. Temperature zero accepts only non-increasing proposals. LINEAR and LOG builds use this same definition. The protocol's `cost` argument is unused; SA repairs the active window's aggregates on entry. Frontier-subtree caches must already be correct. Observer costs, `result.final_cost` and best-tree selection describe the full active window.

The kernel in `nestopt/kernels/rotation3.hpp` is a set of inline functions, not an Optimizer. `propose_three_subtree_rotation` fills a reusable `ThreeSubtreeRotation` scratch object without modifying the tree. `rotation_cost` evaluates the affected ancestor path up to a supplied root, and `apply_three_subtree_rotation` commits a valid proposal, repairs cost/max-size caches along that path, and consumes the proposal. No subwindow construction, whole-window traversal, or backup is performed per proposal. The selected lower node must be internal and have an internal parent within the window; the tree must not change between proposal and commit. Root/frontier addresses, boundary indices, and the internal-node pool remain fixed. Direct kernel callers maintain candidate-root lists themselves.

Candidate-root lists are cleared at callback or return boundaries, not at every rotation. With local energy and `best_policy=none`, cumulative cost/max-size repair is deferred until a callback or return; proposal acceptance does not need these caches. Global energy and best tracking maintain them eagerly. Connectivity tags are handled at optimizer boundaries, not per rotation. `result.stats` counts attempts, valid proposals, acceptances and uphill acceptances. Independent `callbacks.output` and `callbacks.save` receive progress, the actual Agent and an optional forest identifier. Time intervals are set in `callbacks`; `output_interval_steps` and `save_interval_steps` optionally add step gates (0 disables the gate). Start and finish always notify installed callbacks. Callbacks must not mutate the tree. With no callbacks and no time limit, the hot loop does not read the clock, except when timing a newly tracked best.

```cpp
#include "nestopt/reference_optimizer/annealing.hpp"

nestopt::AnnealingOptimizer annealing;
annealing.schedule.initial_temperature = 0.1;
annealing.schedule.final_temperature = 0.0001;
annealing.schedule.cooling_factor = std::pow(0.0001 / 0.1, 1. / 99999.);
annealing.stop.max_steps = 100000;
annealing.best_policy = nestopt::AnnealingBestPolicy::restore;
agent.optimize(window, annealing, window.window_cost(), rand);
const auto& result = annealing.result;
```

On attempt $i+1$, $T_i=\max(T_{\rm final},T_{\rm initial}q^i)$, where `schedule.cooling_factor` is $q\in(0,1]$. Invalid and rejected attempts also advance cooling. Once the final temperature is reached, the optimizer continues there until its stopping condition is met. Equal endpoints give a constant-temperature run; both endpoints may be zero for downhill-only moves. Otherwise `0 < final <= initial`. At least one positive step limit or a time limit is required. A time limit can be used without a step limit and never rescales the cooling rate.

`AnnealingBestPolicy::none` (default) returns the terminal state without best tracking or backups. `track` retains the best snapshot but leaves the live terminal state; `restore` restores the best before the final callback. `best_tree()` exposes the tracked backup and throws when tracking is disabled. `result.initial_cost`, `final_cost`, `best_cost`, `best_step` and `time_to_best_s` reset per call; untracked `best_cost` is NaN. `AnnealingProgress` reports event, attempt number, temperature, current and best cost. `run` returns whether any proposal was accepted. Forest treats a whole call as atomic.

The application composes hot warmup, cooling and final-temperature hold using this same optimizer. All stages share the live tree and RNG. Warmup and cooling use `none`; with `sa_return_state=best`, only the hold uses `track`, including its entry state, and the application restores that best after saving the live terminal tree. `terminal` disables tracking throughout. `sa_total_steps` includes `sa_warmup_steps` and `sa_hold_steps`; the remainder is cooling. Either hold defaults to zero; without a low-temperature hold, the selected state is `terminal`. Output defaults to every 100,000 attempts per stage plus endpoints. Cooling-boundary and completed-phase saves are enabled by default; periodic checkpoint saves remain optional. The low-level optimizer contains no warmup/hold-specific loop.

`sa_save_times_s dv 1 2 4 ...` saves separate current trees at increasing positive elapsed times within each run, plus a final tree even when the time limit interrupts a phase. It works independently of progress output; `.time_checkpoints.tsv` records the requested and actual times, attempt, component, cost, weight, and filename. Times are checked at intervals no greater than 0.1 s, subject to the optimizer's clock polling and I/O. Set `log_interval_steps=0` and `log_interval_s=0.1` for time-based binary output.

Complete-search restarts are application policy, implemented by the shared `example::run_restarts` function in `source/run_common.hpp`, not by `AnnealingSchedule` or an Optimizer. The same wrapper is used by LO, NLO, SA and Forest. It restores the original tree before each additional search and finally restores the lowest-cost returned result. The search callback owns its optimizer and random stream, and must leave cost caches current and preserve the window's root, node pool and frontier. Program option `restarts` counts additional searches (default 0); step and time limits apply per search. Per-run costs, the selected best run and cumulative elapsed time are written to `.restarts.tsv`.

### Reference Optimizers

The application option `sa_warmup_temperatures dv 5 4 3 2 1` divides the total `sa_warmup_steps` equally among these constant-temperature stages, with any remainder assigned to the first stages. Temperatures must be nonincreasing and end at `sa_initial_temperature`; an empty list retains the original single-temperature warmup. Intermediate stages save `warm1.tree`, `warm2.tree`, etc.; `warm.tree` remains the final warmup boundary. All warmup stages continue the same tree and RNG without best tracking.

`annealing_local.hpp` provides `AnnealingLocalOptimizer<LatType>`: by default, 1,000,000 local-energy SA attempts at fixed temperature 1, followed by 1,000 LO(12) updates with the usual randomness 0.01. To insert a cooling segment before LO, configure `cooling.emplace()` as a second `AnnealingOptimizer`. Each stage owns its settings, statistics and stopping conditions. SA has no output/save callbacks and no best tracking by default. All stages use the same live window and RNG; the result is the LO terminal tree, with no extra best selection. The wrapper forwards `identifier` to each stage and can also be used as the inner optimizer of `NestedOptimizer<AnnealingLocalOptimizer<>>`. If the next stage requires a connected input, the wrapper first repairs a false connectivity tag; otherwise it continues directly. The outermost invocation enforces the Agent's output requirement. Local uses the same window-tag protocol without changing the Agent's policy.

`nestopt/reference_optimizer/local.hpp` provides `LocalOptimizer<LatType, Chooser, Expander>`, which repeatedly selects windows and calls ExactOptimizer. Defaults are `RandomRootChooser` and `RandomExpander`. Pass alternatives at construction, for example `LocalOptimizer local(FlopsRootChooser{}, BFSExpander{});`; strategy types are deduced and stored as the `chooser` and `expander` members. `nested.hpp` provides `NestedOptimizer<InnerOptimizer, Builder, LatType>`: select a larger window, construct a candidate using the builder and inner optimizer, then accept using the original randomized threshold or restore the previous state. The one-exact-solve policy for connected components of at most 16 leaves remains in the programs.

Each optimizer **owns** a `StopCondition stop`. Both `max_steps` and `time_limit_s` are optional; either configured limit can end the run. Zero means no updates; `std::nullopt` means no limit. Counts and timers start afresh per invocation rather than being inherited by candidates. Steps count local solve attempts in Local, candidate attempts in Nested, and completed child calls in Forest, regardless of whether they improve the tree. In Nested, `steps_run`, `attempts`, and `NestedProgress::step` use the candidate-attempt count; `windows_run` and `NestedProgress::window` count outer windows, while `trial` is the attempt within the current window. Both limits are checked before every candidate, so a step budget need not finish all trials in a window. NLO's inner optimizer has its own stopping settings and an in-flight inner call is not interrupted.

Independent optional `callbacks.output` and `callbacks.save` use `void(const Progress&, const Agent<LatType>&, const OptimizerIdentifier&)`. Their `output_interval_s` and `save_interval_s` default to zero (every progress notification); start and finish force notification. `OptimizerEvent::{start,update,finish}` identifies the phase. Aggregate caches are repaired before callbacks. Save using the supplied Agent's `save_tree`, not a captured original tree, and do not mutate the tree or retain borrowed references past candidate destruction. Disabling callbacks does not disable rollback, algorithmic best retention or final cost repair.

`OptimizerIdentifier` is a path of `ForestPosition{generation, tree}`. Standalone calls default to an empty path. Forest assigns zero-based generation/tree indices, and nested forests append another entry. This identifies invocations within a forest run, not across restarts or processes; application callbacks can add a run/component prefix or directory. Identifiers do not affect sampling, acceptance or ranking.

### Generic Serial Forest

`nestopt/reference_optimizer/forest.hpp` provides the complete `ForestOptimizer<Optimizer, LatType>`. A serial forest uses one copyable optimizer type. Every candidate owns its Tree, Agent, window, optimizer state and RNG. Candidates copy their parent's tree and optimizer state but receive fresh seeds from the outer RNG. Mutable state must be copied by value; scratch pointers into old trees must be reset or rebound before use.

```cpp
#include "nestopt/reference_optimizer/forest.hpp"
#include "nestopt/reference_optimizer/local.hpp"

nestopt::LocalOptimizer local;
local.size = 6;
local.stop.max_steps = 100;
local.callbacks.output = [](const auto& progress, const auto& agent, const auto& id) {
    // id.empty(): standalone; otherwise id.back() gives generation and tree.
};
nestopt::ForestOptimizer forest(local);
forest.options.num_trees = 8;
forest.options.keep_fraction = 0.5;
forest.stop = {{}, 60.};
agent.optimize(window, forest, window.window_cost(), rand);
const auto& result = forest.result;
```

Forest checks its own stop condition between child calls. It **does not divide time or modify the child's stop condition**. An in-flight child finishes normally and its result is retained; the time limit is therefore soft. A partial final generation contributes completed children to best selection without starting more children just to finish the generation. `result.batches` counts child calls, while `result.generations` counts full generations only. An exhausted limit starts no children and consumes no candidate seeds.

The first generation copies the input tree. Later generations stably rank returned window-root costs, retain `max(1, floor(num_trees * keep_fraction))` parents and cycle through their copies. Every candidate runs through its own Agent. Forest compares the input and all returned states without changing within-batch acceptance or best-state policy: raw fixed-temperature SA still returns its final chain state rather than its internal minimum. Children must preserve the root, node pool, frontier, boundary and opaque subtrees. The best path is written back into the original window's node pool. Candidate failures propagate without exporting a partial result.

Forest has its own callbacks. Batch events supply the actual candidate Agent and identifier; start/final events supply the input Agent and forest's own identifier. Its save callback runs only for returned candidates matching the current best, plus start/final events; worse candidates never overwrite best checkpoints. The final callback runs after best writeback. An optional `configure(Optimizer&, RNG&, const OptimizerIdentifier&)` configures each child before it starts and does not manage time.

`ForestProgress` reports generation/tree/parent rank, batch count and costs. `ForestResult` includes initial/best costs, `best_batch` (1-based, zero for the input) and `stopped`. Every normal exit preserves best.

### Forest Program

`source/run_forest.cpp` constructs an ordinary `LocalOptimizer` and passes it to `ForestOptimizer`. Every candidate uses uniform random roots, random expansion and fixed `randomness=0.01`. There is no window cache, root exclusion or reactivation, and no per-candidate strategy switching. Window-size eligibility and acceptance follow Local directly.

`forest_subtree_size` sets Local's target window size and `forest_subtree_maxiter` sets the window-update limit for each child call. `time_limit_s` limits the forest without changing child stopping conditions. The former search/weight/power lists have been removed. Output reports steps and solved windows rather than cache statistics; best and time-to-best refer to returned candidate states.

### Cotengra-Rule Comparison Optimizers

Only the new comparison implementations are in `nestopt/comparison_optimizer/`; existing `reference_optimizer/` classes retain their locations and search policies. The port follows Cotengra **0.8.3**, specifically `core.py`, `pathfinders/path_simulated_annealing.py` and `scoring.py`. See the upstream [forest API](https://cotengra.readthedocs.io/en/latest/autoapi/cotengra/core/index.html#cotengra.core.ContractionTree.subtree_reconfigure_forest) and [SA API](https://cotengra.readthedocs.io/en/latest/autoapi/cotengra/pathfinders/path_simulated_annealing/index.html). The native exact solver, RNG, tie breaking and instrumentation differ; these are not official Cotengra executions or bitwise reproductions.

- `cotengra_subtree.hpp`: `CotengraSubtreeOptimizer` considers all internal roots, including two-leaf windows; a complete input window of at most two leaves needs no search. Root selection supports `random`, `maximum`, `minimum` and `descend`; weighted scores use local FLOPs or output size raised to `1/weight_power`. Expansion supports random/BFS/DFS and follows Cotengra's queue rules. Deterministic exact solves use `randomness=0`. Cache keys are sets of logical SSA frontier IDs. Rebuilt intermediates get fresh IDs even when their tensor sets are unchanged; the selected subtree root retains its ID. Equal-extent child ordering uses IDs, and equal-weight roots retain insertion order. A cache hit removes that root from the current candidate list; an actual solve restores all candidates. `stop.max_steps` counts solves, not hits. Forest copies inherit IDs, counters and caches. Metadata is rebound to copied nodes by postorder position after checking the network, frontier and full tree topology. A changed network, frontier or externally changed tree resets the context; `clear_cache()` removes only cache entries.
- `cotengra_forest.hpp`: `CotengraForestOptimizer` defaults to 8 trees, 10 generations (`num_restarts`), keep fraction 0.5, window size 10 and 100 solves per candidate. Each candidate independently samples search, selection, weight and power from the configured lists. Parents cycle through the retained best fraction; each generation ranks its own new candidates. The returned tree is the best-ranked tree in the final generation, not a historical-best override. `secondary_weight=0.001` matches Cotengra's FLOPs plus secondary size/write ranking; use zero for pure FLOPs. `result.best_cost` means the best-ranked returned candidate's cost, not necessarily the lowest historical FLOP value.
- `cotengra_annealing.hpp`: `CotengraAnnealingOptimizer` uses `schedule={tstart,tfinal,tsteps,numiter}`. Each temperature performs `numiter` BFS sweeps, not a fixed number of randomly selected roots. The energy difference is `log2(new_local_flops)-log2(old_local_flops)` for the two affected contractions; uphill moves use `exp(-delta/T)`. The schedule defaults to 2 through 0.05, 50 temperatures and 50 sweeps per temperature. A one-temperature schedule uses the geometric midpoint. Outer products are allowed, so the Agent must use `require_connected_output=false`. The optimizer returns the last chain state; `result.best_cost` separately records the historical best.

All three have their own stop configuration and output/save callbacks. Forest callbacks carry candidate identifiers, and subtree callbacks see the actual candidate Agent. Optional time caps are an extension: subtree stops between selections, SA between rotations, and Forest between complete candidate calls. A partially completed final Forest generation retains its completed candidates. A configured count remains a stop condition even when a time cap is set.

This port targets unsliced FLOP comparisons on ordinary tensor networks, without joint slicing or parallel dispatch. Subtree/Forest require a true window tag; pass individual connected component windows for disconnected networks. The command-line comparison driver does not substitute whole-component exact solves on small networks. Use the official package for unsupported modes and for measurements of official implementation speed.

`source/run_cotengra.cpp` exposes `cotengra.out` with `algorithm=forest|sa`; runnable inputs are in `examples/cotengra_{forest,sa}.option`. `forest_num_restarts` is the generation count, whereas common `restarts` repeats the entire search from the same input tree. `time_limit_s=0` disables the optional time cap. The driver supports the common new/load/resume modes. `.comparison.tsv` records initial/final/best log10 cost, time-to-best, elapsed search time and work (SA rotation attempts or Forest exact solves). These times exclude initialization. `.csv` reports current and historical-best costs; `.tree`/`.snapshot` preserve the algorithm's returned state, and `.best.tree` separately preserves the lowest-FLOP state observed, including the input. With multiple full-search restarts, the returned file is the best of their returned states. Recording history does not change acceptance or candidate selection.

#### Rule Audit (2026-11-04)

The post-alignment audit used installed Cotengra 0.8.3 and the official cotengrust 0.2.1 source distribution (SHA-256 `ec605f1427e57d788ea2858afb237a1c0cfb6b360612c931c73ff2af4f9646e4`). Local results are in `bench_tmp/cotengra_rule_alignment_20261104/results/audit.json`; pre-alignment results remain separately in `bench_tmp/cotengra_rule_audit_20261104/`. These ignored benchmark artifacts are not shipped with the library.

- 24 ordinary zero-temperature greedy cases produced the same trees and costs in native, Python and Rust implementations. The parallel-bond probability and dimension-one cost checks above cover the previously identified counterexamples.
- 48 subtree cost comparisons matched the Python/Rust exact backends. This checks selected connected windows, not equivalence of the entire window-selection trajectory.
- 132 native SA rotations were checked against the official move construction and local energy, with BFS order and temperatures checked separately. A 4096-trial three-tensor check agreed with the Metropolis probabilities. All five CLI entry points and native probes now use `example::make_random_engine(seed)`, with `std::seed_seq{0xc07eU, unsigned(seed)}`. This changes old same-seed trajectories; paired comparisons load an identical saved initial tree. SA's core moves, energy, schedule and final-state return were not changed. Equal-extent SA tie handling and RNG streams are not reproduced bitwise.
- Replaying native child results through the official Forest scheduler matched all 24 parent selections and final results across pure-FLOP and default secondary-score settings. This checks the population policy, not the child optimizer or its cache.
- SSA cache regression: after caching two-leaf windows and rebuilding the same four-tensor topology through a three-leaf update, both native and default Cotengra re-solved the parent once. Optional upstream `frozenset[int]` identity skipped it. A copied native tree retained the same one solve and five cache hits. This checks rebuilt-node identity and cache inheritance, not bitwise equality of complete random searches. Native full-tree context invalidation remains an added safety policy.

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
