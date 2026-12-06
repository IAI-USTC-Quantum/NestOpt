# NestOpt API 参考：对象与操作

[English](reference.md) | [简体中文](reference.zh-CN.md)

算法原理、更新规则及数学证明见[算法说明](algorithms.zh-CN.md)；本页侧重对象和操作。

## 对象（内容）

- **TensorNetwork（输入 TN）**：
  - `type`：`Scale::linear` 或 `Scale::log`，对应文件头 `linear scale` / `log scale`。
  - `bond_dimensions`：linear scale 使用的 int 数组，保存实际 bond dimension。
  - `log_bond_dimensions`：log scale 使用的 double 数组，保存 bond dimension 的 log10。两个维度数组只使用一个，另一个为空。
  - `node_indices`：每个 node 的 bond ID 数组。node 和 bond 都用数组下标编号；空 indices 表示 scalar node。
  - `node_count()` / `bond_count()`：从数组长度取得数量。Tree 根据这些 indices 和维度计算初始 tensor 大小。TN 至少包含一个 tensor；没有 indices 的单个 scalar tensor 有效，空 TN 无效。

- **Tree（整个缩并问题）**：
  - **`built`**：完整缩并树是否已经建好。构造时为 false，build_tree 或 load_tree 成功后为 true，clear 后回到 false；optimize 和 slice 要求它为 true。
  - **缩并树**：记录当前缩并顺序。每个节点保存：
    - `tensor_id`：原始 tensor 的编号；内部节点为 -1。
    - `flat_inds`：该子树缩并后仍保留的边，即输出 tensor 的 indices。
    - `this_weight`：该节点输出 tensor 的大小，按当前数值域存储。
    - `this_cost`：将该节点的两个孩子缩并成该节点的单次 cost；原始 tensor 叶子不发生缩并。
    - `contraction_cost`：该节点及其全部后代的缩并 cost 之和，不在窗口 leaves 处停止。
    - `hist_max_weight`：该节点及其全部后代中最大的 this_weight，包括原始 tensor 叶子。
    - `children_num`：该子树包含的原始 tensor 数量，与当前窗口层级无关。
    - `leaf_num`：该子树包含的当前计数层的 leaf 数量。普通 optimizer 以自己的窗口 leaves 计数；ExactOptimizer 和 OrderedOptimizer 沿用调用者的计数层，不把小窗口 leaves 改成 1。
  - **`working_lat`**：预处理后的 TN；每个 node 指向对应的缩并树节点，这些节点组成 preprocessed_window 的 leaves。preprocess 会修改它。
  - **`leaves`**：全部原始 tensor 对应的缩并树节点，作为 global_window 的 leaves。preprocess 不替换这些指针。
  - **`flat_edges`**：全局边权；树节点通过 flat_inds 中的边 ID 取得权重。
  - **`slices`**：已经切掉的边。每条记录保存 edge ID 和原 bond dimension 的 log10（log_dimension），用于计算总切片数。

- **FlatEdges（全局边权）**：保存每条边的权重。节点的 indices 只记录边 ID，通过这张表取得权重。

- **CompactTree（缩并树的紧凑表示）**：
  - `contractions`：`std::vector<std::pair<int, int>>`。每个 `(a,b)` 表示 a 吸收 b，结果保留编号 a，b 退出；编号是输入 TN 的原始 node 下标，不会随缩并重新编号。各 pair 按可执行顺序排列，包含 preprocess 固定的底层缩并。有 N 个原始 tensors 时有 N−1 个 pair；单 tensor 的列表为空，空 TN 不允许构造 Tree。
  - `slices`：`std::vector<Slice>`，每条包含被切 bond 的输入 ID（edge）及原维度的 log10（log_dimension）；未切边时为空。
  - `os << compact_tree` / `is >> compact_tree`：写入或读取 pair 数量、每行一个 pair、切边数量、每行一条 `bond_id log10_dimension`。读完 pairs 后若文件结束，可省略 slice 部分；若声明了切边数量，记录必须完整。维度使用 double 的完整输出精度，输出后恢复流的数字格式和精度。
  - 和 Tree 表示同一棵缩并树，但以 tensor 编号和 pair 列表代替节点指针。保存调用时的完整树结构和切边记录，不含优化历史或 cost。切边后，contractions 表示每个切片共用的缩并树。

- **TreeWindow（缩并树中的一个窗口）**：
  - 窗口 root：缩并树中的一个节点，作为窗口顶点。
  - 窗口 leaves：缩并树中的一组节点，满足以下约束：
    - leaves 中的节点都在 root 的子树内，允许等于 root。
    - 这些节点各自子树中的原始叶节点，互不重叠，合起来恰好覆盖 root 下的全部原始叶节点。
  - 窗口 internal nodes：从窗口 root 向下到窗口 leaves 为止的全部节点，不包含窗口 leaves；非单节点窗口包含 root。列表不保证遍历顺序。
  - 所属 Tree 和边权：所属 Tree 及其全局边表的引用。
  - 可选 roots：窗口内满足当前目标 size 下限的节点列表。chooser 可通过 sub_window_size() 读取这份列表对应的目标 size；列表未建立或已清除时为 0。

- **Backup（窗口的旧状态）**：保存窗口原来的缩并关系和数值，供拒绝更新后恢复；不保存窗口 leaves 内部。

- **Agent（执行树和窗口操作）**：
  - `state()`：idle、build、optimize 或 slice。首次 build_tree 和 slice 只允许从 idle 开始；optimize 允许从 idle 或 optimize 开始。加载归 Tree，不再由 Agent 加载并绑定。正常返回或抛异常时恢复进入前的状态。
  - 所属 Tree：通过 `work_on(tree)` 绑定整树进行建树；`work_on(tree, component_root)` 把搜索限制在完整的单分量子树内。四个程序开启连通筛选时复用 Agent 分别优化各分量。同一棵 Tree 同时只能有一个 Agent。
  - `has_tree()`：是否仍绑定一棵存活的 Tree。Tree 销毁时自动清空绑定，之后返回 false；Agent 的析构不会再访问该 Tree。Agent 先销毁时也解除绑定，不要求固定的销毁顺序。
  - 首次建树：`build_tree(preprocessor, builder, rand, build_trials=1)` 先预处理 working_lat，再连接预处理后的 leaves；多次构建时保留 cost 最低的树。Tree 本身只保存数据，不提供 preprocess/build 操作。
  - `view()`：正在优化的窗口指针；最外层 optimize 之外为 nullptr。由 optimize 管理，用户不手动切换。
  - `component_root()`：本次搜索的边界，嵌套切换 window 不改变它。显式绑定分量时，优化窗口不能进入其他分量或分量上方的合并节点。`component_scoped()` 区分分量绑定和一般整树绑定。slice 会使显式分量绑定失效，继续优化前需要重新绑定。
  - 窗口操作：直接实现选子窗口、build、optimize、备份、恢复、数值修复、计数维护和可选 roots 维护，不再转发给 TreeWindow 的操作函数。TreeWindow 只保存窗口数据并提供只读查询；各窗口的可选 roots 仍分别保存在各自窗口中。普通操作针对当前 view，optimize 临时进入子窗口后返回。
  - cost 和 memory 查询：tree_cost()、tree_memory() 读取完整树的累计缓存；component_cost() 读取当前分量的完整累计 cost，包括冻结的 frontier 子树；window_cost() 仅累加当前窗口内部的缩并。查询不修复缓存，也不切换 view。

- **WindowExpansion（展开结果）**：窗口 leaves、internal nodes 和展开时累加的 cost。cost 随选择结果单独返回，不存入 TreeWindow。

- **Preprocessor（预处理策略）**：决定哪些 tensors 可以提前吸收。`nestopt::Preprocess<NodeKey>` 接受 `PreprocessMode::none`、`bounded` 或 `unbounded`，并可用 `avoids` 排除节点。`bounded` 对单邻居和双邻居使用 $q o \le p$ 判据，没有第二个邻居时取 $q=1$，因此可以吸收初态张量。在 dense-FLOP 模型下把最优 cost 的可能劣化限制在固定 contraction cost 内，但不保持无约束全局最优。`NonPreprocess` 是保留的 no-op 兼容策略。

- **GreedyBuilder（初始建树或窗口重建）**：位于 `nestopt/builders/greedy.hpp`。公开参数 `costmod=1`、`temperature=0` 必须有限，且 `costmod>0`、`temperature>=0`。`run(lat, absorb, contract, rand)` 连接全部输入节点并返回最终节点值。使用 [Cotengra 的 size-score 约定](https://cotengra.readthedocs.io/en/latest/autoapi/cotengra/pathfinders/path_basic/index.html)：`s = S_AB/costmod - costmod*(S_A+S_B)`。`S` 是实际元素数，不是 LINEAR 域内部的平方根 weight；用符号和 log magnitude 比较分数，避免把很大的 LOG 域 size 取指数。零温度直接最小化 `s`，不消耗随机数；正温度最小化 `sign(s)*ln(abs(s)) - temperature*Gumbel`，`s=0` 的 signed-log 项取 0。候选优先级缓存到任一端点改变，严格同分时按插入顺序选择。按 cotengrust 0.2.1 的规则，每条非单位维度的平行 bond 分别加入带独立扰动的初始候选；合并后，每个不同邻居只加入一个候选。选中一对张量后缩并它们之间的全部平行 bond，自由脚计入大小。通过惰性失效的堆，只更新新张量涉及的候选。完成各有效连通分量后，按输出大小从小到大合并，不再消耗随机数。维度为 1 的 bond 不连接搜索分量，但保留在源网络和 cost 计算中。参数在单次调用中固定，不保存树、种群、预处理策略或跨调用的 RNG/cache；重复构建并按 FLOP cost 取最好使用 `Agent::build_tree(..., build_trials)`，窗口重建使用 `Agent::rebuild_window`。与 `TensorNetwork` 一样不支持自环和超边。这是规则层面的本地实现，不复刻 Rust 的哈希遍历次序、float32 精度或随机数流。

- **Chooser（选 root 的策略）**：决定选哪个 root。RandomRootChooser 在可选 roots 中均匀选择；BalanceRootChooser 按 `4*L*R/(L+R)^2 + weight_floor` 加权选择，左右规模越接近，权重越大。

- **BalanceRootChooser（按左右平衡程度选 root）**：位于 `nestopt/window/root_choosers/balance.hpp`。默认 `local_counts=true`、`weight_floor=0`，对应旧版 local_balance：L、R 分别为左右孩子向下 `floor(目标 size/2)` 层内的可见节点数，孩子本身算第一层，遇到当前窗口 leaf 就停止。目标 size=100 时就是 local N50。设 `local_counts=false` 时，对应旧版 balance，L、R 改为左右子树的当前窗口 leaf 数量。weight_floor 必须非负；设为 0.1 即在每个候选权重上加 0.1。每次选择重新计算权重，只复用临时容器的容量，不保存跨更新的权重结果；不修改计数、树或候选顺序，也不向父节点移动。窗口如何展开仍由 expander 决定。

- **FlopsRootChooser / SizeRootChooser（加权随机选择 root）**：分别位于 `nestopt/window/root_choosers/flops.hpp` 和 `size.hpp`。score 是节点局部 contraction FLOPs（`this_cost`），或从当前 cost domain 转换得到的中间张量物理大小（`this_weight`），不是累计 cost 或历史 peak size。概率正比于 `score^(1 / weight_power)`；默认 `weight_power=2`，必须为有限正数。通过 log score 归一化避免溢出。每次调用重算权重，不修改节点或候选顺序。支持从已准备的窗口 `run(window,rand)`，也支持程序直接提供非空的 `std::vector<TreeNode*>` 候选列表 `run(roots,rand)`；节点的局部 score 必须有效。共用实现通过具名枚举 `RootWeight::{flops,size}` 区分策略。

- **Expander（选窗口形状的策略）**：决定从 root 怎样展开出窗口。`RandomExpander`、`BFSExpander` 和 `DFSExpander` 分别位于 `nestopt/window/expanders/random.hpp`、`bfs.hpp` 和 `dfs.hpp`。Random 随机拆开可展开节点；BFS 优先访问浅层节点，将当前窗口 leaf 数较少的 child 先入队；DFS 优先深入 leaf 数较多的 child。两种确定性策略以具名枚举 `TraversalOrder::{bfs,dfs}` 选择共用实现，不消耗随机数。三者均在达到目标 size 或 root 的完整 effective frontier 后停止，将当前窗口 leaves 视为不可展开的 opaque tensors，并返回完整的 `WindowExpansion`。仅复用未共享的缓冲区，不覆盖仍被窗口或 expander 副本持有的列表。

- **Optimizer（窗口求解策略）**：提供 `init(agent)`、`run(agent, cost, rand)` 和 `finish(agent, parent)`。run 通过 agent.view() 取得待优化的窗口，返回 bool；cost 由调用者显式传入，Agent 不保存它。init 和 finish 负责计数层的建立与恢复。可以继续选择并优化子窗口，也可以直接求解当前窗口。现有 ExactOptimizer 可配置 randomness 和是否要求连通缩并，其 init 和 finish 不做任何事。

- **OrderedOptimizer（固定顺序求最优括号结构）**：位于 `nestopt/optimizers/ordered.hpp`。默认 `connected=true`，只允许有公共边的两个结果缩并。每次调用先在当前树上随机选择左右孩子的遍历顺序，再用区间 DP 求这个 leaf 顺序下最优的缩并树；不是任意打乱 leaves，也不保证所有顺序中的全局最优。内部保存可复用的临时容器，不保存另一棵树；时间 O(n^3)、空间 O(n^2)。init 和 finish 为空，不切换计数层。一次调用只做一次排序求解，多次迭代由外层 optimizer 组织。

- **CountedOptimizer（普通 optimizer 的计数基类）**：用户编写的普通 optimizer 继承它，只需实现 run。基类的 init 调用 Agent 建立当前窗口计数；finish 调用 Agent 在存在父窗口时恢复父层计数，不修复 cost 或 memory。没有虚函数，也不保存一份计数表。ExactOptimizer 和 OrderedOptimizer 不继承它。

- **AnnealingOptimizer（一个温度段）**：位于 `nestopt/reference_optimizer/annealing.hpp`，继承 CountedOptimizer。`schedule` 配置初末温、逐步降温倍率、连通性和能量，`stop`、`best_policy` 及独立输出/保存回调控制执行。初末温相等就是恒温运行，内部直接调用 rotation 函数。

- **Reference optimizers**：`nestopt/reference_optimizer/` 提供 `LocalOptimizer`、`NestedOptimizer`、`AnnealingOptimizer` 及 `ForestOptimizer<Optimizer>`。每个对象自行持有停止配置、输出/保存回调及调用标识，均通过 `Agent::optimize` 使用；程序层只解析参数、配置算法及文件输出。

Greedy 的评分相减在 `abs(ln(added) - ln(removed)) <= 1e-12` 时按零处理。这个很小的相对消去容差用于避免把真实零点的浮点残差经 signed-log 放大；其余优先级按计算得到的浮点值排序，数学上的同分不保证跨 cost domain 或编译器逐 bit 相同。

2026-11-04 对齐目标为 Rust 后端，不另加 Python 兼容模式。重复三张量等分数测试后，具有两条平行 bond 的张量对被选中次数为本地 2003/4096、Python 2014/4096、Rust 2025/4096，均符合 1/2 的概率。维度为 1 的 bond 测试中，三者的总 cost 均为 20200。通用预处理仍交给调用者，官方基线应设 `simplify=False`。同分处理和数值表示仍有影响：PEPS 24x24 在 `costmod=1`、`temperature=0`、官方 `simplify=False` 下，单次返回的 log10 cost 分别为本地 27.7290、Python 25.6388、Rust 30.7135，第一次选择分歧来自同分候选。这些是未调参的一致性检查，不是性能排名，也不保证同 seed 路径一致。

## 数据约定

- **所有权**：Tree 拥有节点，Agent 不拥有 Tree。两者任一先销毁都会解除绑定；Tree 已销毁时 Agent 可查询 has_tree 或重新绑定，但不能继续操作旧树。操作执行期间 Tree 必须存活，window 和 Backup 不能在所属 Tree 销毁后使用。Agent 不能复制或移动；当前 view 以及嵌套调用中待返回的窗口必须保持存活、地址不变。复制 window 仍共享节点，不等于备份树。

- **窗口范围**：从 root 向下走，到 leaves 停止。leaves 互不包含，并完整覆盖该子树；有 k 个 leaves 就有 k-1 个 internal nodes。

- **边和单位**：flat_inds 升序、无重复，并对应同一 Tree 的 flat_edges；edge ID 等于输入 TensorNetwork 的 bond ID。输入由文件头选择实际整数维度或 log10 维度，与编译单位独立。内部 LOG 模式的 weight/cost 都存 log10，LINEAR 模式的 weight 存平方根、cost 存普通线性值。

- **切边后的数据**：被切边从所有节点的 flat_inds 和 working_lat 中消失。flat_edges 的原槽位改为单位元，其他 ID 不变。tree_cost 是单片 cost；所有切片的总 cost 的 log10 为 `cost_domain::to_log(tree_cost()) + sum(slices 中的 log_dimension)`。slice 不改变窗口的节点集合，但之前的 cost 输入和 Backup 已经过期，不能用旧 Backup 恢复切边前的节点数值。

- **cost 范围**：this_cost 是一次缩并；节点 contraction_cost 包含整个子树；窗口内部 cost 是 internal nodes 的 this_cost 之和，不含 leaves 及其后代的 cost。TreeWindow 不保存 cost。choose_sub_window 返回选中时的窗口内部 cost，调用者将它传给 optimize；exact 用这个输入设置 cap。不能把节点累计 cost 直接当作窗口内部 cost。

- **cost 有效性**：exact 和 ordered 保证 this_cost、this_weight 和 indices 正确，但不更新累计 cost/max weight。用户在需要读取 tree_cost()、tree_memory() 前安排 fix。独立的 cost 数值不会随树更新；需要新的窗口内部 cost 时，可直接调用 window.window_cost()、在当前 view 中调用 agent.window_cost()、重新展开，或取得 fix_cost() 的返回值。

- **计数层级**：leaf_num 由各窗口共享，计数维护由 optimizer 的 init 和 finish 负责，Agent 只按顺序调用。继承 CountedOptimizer 的普通 optimizer 在 run 前建立本窗口计数，正常返回后恢复父层计数。exact 和 ordered 不切换计数层，写回时直接累加孩子原有的 leaf_num，因此父窗口计数始终保持正确。选择子窗口、建立或更新候选表、fix_cost 都要求对应窗口计数已经正确，不自行切换计数层。

- **备份范围**：只恢复窗口内部，不恢复 leaves 内部、祖先、TN 或随机数状态。备份保存的是当时的数值，不会顺便修复它们。

- **共享数据**：通过同一个 Agent 组织嵌套操作；optimizer 的 finish 返回时应保证调用者计数正确，随后 Agent 更新调用者的可选 roots。最外层结束后不再有当前 view。下一次 optimize 进入窗口时清除其旧候选表，并由 optimizer.init 决定是否建立计数。不要绕过 Agent 在非当前窗口执行依赖计数的操作。

## 操作

“维护了什么”说明操作负责建立、更新或恢复哪些数据；“没有维护什么”说明哪些数据不会被修复，不能因为操作完成就认为它们已经正确。

### 最外层：建立 Tree，取得并优化窗口

- **`Tree(lat)`**
  - 目的：准备缩并问题。
  - 维护了什么：建立原始 tensor 节点及其 indices、weight 和初始 cost，建立 working_lat、flat_edges 和全局 leaves 的对应关系；built=false，slices 为空。
  - 没有维护什么：尚未生成完整缩并树，也未建立窗口层级的 leaf_num 和可选 roots。
  - 约定：输入至少有一个 tensor，不修改输入 TensorNetwork；按 type 转换维度到内部数值域，tensor_id 和 flat edge ID 保留输入数组下标。每条边只能有一端连接一个 tensor（开放指标），或有两端分别连接两个不同的 tensors（待缩并的内部边）。不支持一条边连接三个及以上 tensors 的超边；两端连接同一个 tensor 的自环需在输入前完成求迹。

- **`agent.work_on(tree, component_root)` / `agent.work_on(tree)`**
  - 目的：绑定整棵 Tree 进行建树和搜索，或显式把优化限制在某个分量。
  - 维护了什么：记录 Tree 和搜索边界，检查独占绑定；显式分量根必须属于 `tree.component_roots()`。同一 Tree 上重复调用可以切换分量。Tree 或 Agent 任一析构时解除绑定。
  - 没有维护什么：不生成树，不改变 working_lat、leaves、计数或数值，也不设置 view。
  - 约定：只有 idle 时允许 work_on。显式分量形式要求 Tree 已建好，且各分量都是完整子树；若输入树交叉合并了尚未完成的分量，则报错而不改写输入。Tree 加载与 Agent 绑定是分开的操作。默认使用 TensorNetwork；旧 net::Network 输入对应 `Agent<LegacyLat>`。

- **`agent.build_tree(preprocessor, builder, rand, build_trials=1)`**
  - 目的：先预处理，再首次生成完整缩并树。
  - 维护了什么：操作期间 state=build。preprocessor 在 working_lat 上提前吸收 tensors，只执行一次；builder 随后进行 build_trials 次构建，每次在 working_lat 的副本上连接相同的预处理后节点，保留 contraction_cost 最低的树，相同时保留较早的候选。释放其他候选新建的内部节点，修复共享 leaves 指向获胜树的 parent。Tree.leaves 仍保存原始 tensor 节点。新节点的 indices、this_weight、this_cost、contraction_cost、hist_max_weight、children_num 由缩并函数计算；成功后 built=true，state 回到 idle。
  - 没有维护什么：不修复已有输入节点的数值，不建立窗口层级的计数和可选 roots，也不设置 view。
  - 约定：Agent 已绑定且 idle，Tree 尚未建树且 working TN 非空，build_trials 必须为正数。不预处理时传 `NonPreprocess{}`；需要预处理时传 `Preprocess<NodeKey>` 或自定义吸收策略。原始 tensors 保留在预处理节点的子树中，flat edge 的 ID 和权重不变。builder 不修改预处理后的 working_lat 和原始 leaves；只剩一个预处理节点时直接作为树顶。任意 trial 抛异常或未连接全部 leaves 时，释放所有候选的新内部节点，不安装半成品树，built 仍为 false，state 回到 idle，保留已完成的预处理；可以再次调用 build_tree 重试。

- **`auto sliced = agent.slice()`**
  - 目的：选一条边，将它固定为某个 index 值；按所有 index 值重复缩并时，总工作量尽可能小。
  - 维护了什么：state 临时变为 slice。对所有仍存在且维数大于 1 的边，比较 `原 bond dimension × 切片后整棵树 cost`，选最小者；从每个节点的 flat_inds 和 working_lat 删除这条边，flat_edges 对应槽位设为单位元，更新所有受影响的 this_weight、this_cost，再从下往上重算整棵树的 contraction_cost 和 hist_max_weight。记录并返回 Slice{edge, log_dimension}，最后 state 回到 idle。
  - 没有维护什么：不改变树的连接、节点地址、全局 leaves、children_num 或 leaf_num，不优化新的缩并顺序，不恢复或重写以前的 Backup。
  - 约定：Agent 已绑定且 idle，Tree 已 built；this_cost、this_weight 和 indices 正确，累计缓存允许尚未修复。候选包含内部边、开放指标和 preprocess 子树里的边。没有可切的边时抛异常，不修改树。切边后重新取得 cost 和分量根，显式分量绑定必须重新建立，旧 Backup 不可再用。分量被切开后，当前树不一定仍具有逐分量完成的结构，可能需要显式重建后才能继续分量优化。

- **`tree.compact_tree()` / `agent.compact_tree()`**
  - 目的：取得整棵当前缩并树的结构，返回独立的 CompactTree。
  - 维护了什么：按原始 tensor 编号导出完整缩并关系，并复制全部切边的 bond ID 和原维度的 log10；即使 Agent 正在优化一个子窗口，返回的仍是整棵树。
  - 没有维护什么：不修改树、Agent 状态或窗口，不读取或修复 cost、memory 和计数；树后续变化不会修改已返回的列表。
  - 约定：Tree 已 build；通过 Agent 调用时还要求已绑定。切边后返回每个切片共用的树结构，切边记录包含在返回对象的 slices 中。

- **`auto saved = agent.duplicate_tree()`**
  - 目的：取得整棵 Tree 的独立副本，供之后恢复或另行优化。
  - 维护了什么：调用 `tree.duplicate()`，复制全部节点、节点数值、全局 leaves、working_lat、flat_edges 和切边记录，并重建副本内部的指针对应关系。返回 `std::unique_ptr<Tree<LatType>>`，副本仍然是 Tree，不是另一种快照对象。
  - 没有维护什么：不修改原树，不修复缓存，不复制 Agent、窗口、优化器或随机数状态。
  - 约定：Agent 已绑定且 Tree 已 build，允许在 optimizer 内调用。副本独立存活，可绑定另一个 Agent；移动 unique_ptr 不移动 Tree 对象。

- **`agent.save_tree(os)` / `tree.write(os)`**
  - 目的：将完整 Tree 写入文本流。
  - 维护了什么：保存节点连接、数值、全局 leaves、working_lat、flat_edges 和切边记录，不需要原始 TN 才能读回。
  - 没有维护什么：不先复制树，不修复缓存，不改变树或 Agent 状态，不记录随机数或优化器状态。
  - 约定：Tree 已 build，使用默认 TensorNetwork 类型；通过 Agent 调用时还要求已绑定。文件版本为 2，分别保存原始 leaves 和预处理后的 working TN；保留 LINEAR/LOG 标记，不能跨数值域读取。

- **`auto saved = Tree<>::read(is)`**
  - 目的：从文件读出一棵独立的 Tree。
  - 维护了什么：校验文件结构，建立节点、全局 leaves、working_lat、flat_edges 和切边记录的对应关系；返回独立拥有数据的 unique_ptr，built=true。
  - 没有维护什么：不修改任何已有 Tree，不绑定 Agent，不修复文件中的累计 cost 或 memory。
  - 约定：包含 `tree/io.hpp`；损坏、截断或空树文件会报错。支持版本 1，读取时从完整树恢复原始 leaves，保留原文件的预处理分组。

- **`tree.fix_cost()`**
  - 目的：读取或复制 Tree 后，修复累计 cost 和最大张量大小。
  - 维护了什么：遍历完整树，重算 contraction_cost 和 hist_max_weight，包括冻结的预处理子树；不依赖临时 leaf_num 计数。
  - 没有维护什么：不重算 this_cost、this_weight、indices 或计数，不绑定 Agent，不恢复优化器或 RNG 状态。
  - 约定：Tree 已 built，局部数值正确；包含 `tree/io.hpp`。原来的 Agent load 改为 `Tree<>::read(input)` 或 `source.duplicate()`，再调用 `tree->fix_cost()` 和显式 `agent.work_on(*tree, root)`。

- **`tree.load_tree(compact_tree)`**
  - 目的：按给定缩并顺序建立尚未建好的 Tree，不依赖 Agent。
  - 维护了什么：连接原始 tensor 节点，按输入 bond ID 恢复切边，计算 indices、this_weight、this_cost、contraction_cost、hist_max_weight 和叶节点计数。成功后 built=true。
  - 没有维护什么：不执行 preprocess 或随机 builder，不恢复原来的 preprocess 分组、随机数或优化器状态，不建立窗口的可选 roots。
  - 约定：包含 `tree/io.hpp`；Tree 由原始 TN 构造且未 build。输入 pair 使用原始 tensor ID，结果继承左侧 ID。全局 leaves 保持为原始 tensors。文件省略 slice 部分时视为未切边。

- **`tree.component_roots()` / `tree.component_window(root)` / `tree.component_windows()`**
  - 目的：识别 working TN 的连通分量，取得各分量的优化窗口。
  - 维护了什么：按 working network 的双端边计算连通性，将预处理子树视为不可展开的 tensor；dangling legs 不连接分量。各分量 frontier 保持原 working frontier 的顺序。分量必须在树中对应完整子树，上方保留显式的跨分量合并。
  - 没有维护什么：不重排加载的树，不改变上方合并，不修复 cost，不绑定 Agent。
  - 约定：Tree 已 built；交叉合并未完成分量的输入树会被拒绝。切边等改变连通性后重新查询；返回的指针和窗口不能超过节点的生命周期。

- **`tree.is_component_separated()`**
  - 判断每个连通分量是否对应完整子树，且内部只有连通缩并，跨分量外积只出现在顶部。先外积、之后再由其他 tensor 接回的分量内部结构不满足该条件。
  - 检查包含冻结的预处理子树，dangling indices 不连接分量。未建树或结构不符合时返回 false；不修改树、缓存或 Agent 绑定。这个结构性质不规定顶部合并的大小顺序。

- **`tree.global_window()`**
  - 目的：取得覆盖全部原始 tensors 的窗口，以完整树的顶点为 root、Tree.leaves 为窗口 leaves。
  - 维护了什么：建立全局窗口的 root、leaves 和 internal nodes。
  - 没有维护什么：不修复树节点的数值，不建立本层 leaf_num 和可选 roots，也不改变 Agent 的 view。
  - 约定：树已 build。这个窗口包括 preprocess 固定的底层缩并，不是示例默认的优化入口。

- **`tree.preprocessed_window()`**
  - 目的：取得通常需要优化的窗口，保留 preprocess 已固定的底层缩并。
  - 维护了什么：以完整树的顶点为 root、working_lat 中各 node 对应的树节点为 leaves，建立 internal nodes。
  - 没有维护什么：不修复树节点数值，不建立本层 leaf_num 和可选 roots，不改变 Agent 的 view。
  - 约定：树已 build，预处理分组的子树仍完整。不做 preprocess 时与 global_window 的范围相同。首次 optimize 尚无当前 view，用 `window.window_cost()` 取得窗口内部 cost；不能直接使用包含预处理代价的 tree_cost。

- **`tree.preprocessing_summary()`**
  - 目的：报告 working-network frontier 以下被固定的预处理 contractions 数量及其总 contraction cost。
  - 维护了什么：使用当前 LINEAR/LOG cost domain 的求和操作，累加各个互不重叠 frontier 子树缓存的 `contraction_cost`，返回 `PreprocessingSummary{contractions, total_cost}`。
  - 没有维护什么：不计入 preprocessing frontier 以上的 builder 或 optimizer contractions，不修复缓存，也不修改树。
  - 约定：树已 build，预处理子树的累计 cost 是当前值。contractions 为 0 表示预处理 cost 为 0；调用方输出 log10 时应写 `-inf`，不能直接转换内部 additive-zero sentinel。

- **`TreeWindow(tree, root, leaves)`**
  - 目的：如果不取全局窗口，也可以按指定 root 和 leaves 创建窗口。
  - 维护了什么：建立指定窗口的 root、leaves 和 internal nodes。
  - 没有维护什么：不修复树节点的数值，不建立本层 leaf_num 和可选 roots，也不改变 Agent 的 view。
  - 约定：树已 build，窗口 leaves 非空且满足窗口范围约束；构造窗口不计算 cost。

- **`agent.optimize(window, optimizer, cost, rand)`**
  - 目的：在当前绑定范围内，对整树或局部窗口运行 optimizer。
  - 维护了什么：设置当前 view、清除旧候选表，依次调用 optimizer.init(agent)、optimizer.run(agent, cost, rand)、optimizer.finish(agent, nullptr)，返回 run 的 bool；最外层结束时 view 变回 nullptr。计数由 optimizer 维护，cost 原样传递，不保存、不重新计算。
  - 没有维护什么：不额外修复累计数值，不自动接受或恢复树。
  - 约定：Tree 已 built，Agent 当前为 idle 或 optimize；window 属于同一 Tree，位于绑定分量和当前父窗口之内。release 构建也检查根节点边界。操作期间 state=optimize，结束或抛异常后恢复原状态。嵌套逻辑和最底层 exact 使用同一个接口。

- **`agent.component_cost()`**
  - 读取显式绑定分量根的累计 contraction_cost，包含冻结的 frontier 子树；整树绑定时返回整树 cost，不修复缓存。局部更新或恢复后，读取整树 cost 前需刷新祖先缓存。

- **`agent.set_require_connected_output(value)` / `agent.require_connected_output()`**
  - 默认 true，只能在 idle 时修改。要求最外层 `optimize` 返回时窗口连通，不要求中间每一步都连通。不连通网络逐分量优化，分量之间不可避免的顶部外积留在这些窗口之外。false 只取消最终输出要求，并不禁止使用连通优化器。
  - `window.connected` 表示不透明 frontier 之上的每次缩并都连通。直接构造窗口时建立初始标签；搜索中选出的子窗口直接继承标签，不重新扫描。不同的子窗口进入优化时保守继承父标签，返回时只对直接父窗口执行 `parent.connected &= child.connected`。同一个窗口的嵌套调用共享标签，不提前传播。`window.parent` 在调用期间指向直接父窗口，返回时恢复。
  - `agent.validate_connected(true)` 拒绝 false 标签，Debug 构建另行断言实际结构。Exact、Ordered、Local、SA 均按自身的 `connected` 参数检查。允许外积的更新保守留下 false，即使实际结果恰好没有外积也不升级；true 子窗口和恢复快照都不会把 false 父窗口升级。
  - `agent.reorder_connected()` 只修复当前窗口，保持 root、节点池和不透明 frontier，只有这项修复能把当前窗口已有的 false 标签变为 true。窗口本身包含多个独立分量时会报错。`agent.finish_connected_output()` 只在最外层且需要连通输出时执行修复，并在最终回调前刷新 cost；Agent 正常返回时也会兜底执行。同窗口 SA→LO 串联在后续 LO 要求连通输入时先修复。
  - 已删除逐节点连通性缓存、失效维护和选根筛选。`agent.is_connected(root)` 仅保留为无缓存的诱导张量网络连通性查询，与 window 标签含义不同。有效连通性忽略维度为 1 的 bond，但保留其 indices 和 cost。开启输出要求时，可以调用 `agent.validate_connected_tree()` 显式检查整树是否分量分离。

- **`prepare_connected_search(agent, window, rand)`**
  - 包含 `nestopt/component_search.hpp`。沿原树向上推迟不连通部分的合并，直到能通过真实 bond 缩并；多个连通候选可选时取局部缩并 cost 最小者。各分量完整形成后，顶部每次按元素数取当前最小的两个输出合并，结果重新加入排序。不消耗随机数。
  - 要求 Agent 为 idle、绑定整树，且整树窗口暴露待调整的缩并。复用原内部节点池和全局 root，重算 cost、最大张量大小，并刷新传入窗口的节点和候选缓存。已经分量分离的树，其分量内部保持不变。冻结 frontier 子树不展开，内部藏有外积时报错。返回树是否改变；关闭筛选时直接返回 false。
  - LO、NLO、SA、Forest 程序在保存初始 restart 快照、记录初始 cost 之前调用，零步运行和 resume 也执行。Cotengra 对比程序开启筛选时同样调用，其不受限 SA 模式不变。随后各分量搜索保持顶部不变。整理不声称保证全局 FLOP 最优。

- NLO 使用所在父窗口根的累计 cost 判断接受；逐分量调度保证其他分量不进入这个窗口。程序日志和最终最优结果仍使用整树 cost。

- **`agent.tree_cost()`**
  - 目的：读取整棵树的累计缩并 cost。
  - 维护了什么：无，只读取树顶已有的 contraction_cost。
  - 没有维护什么：不修复任何数值。
  - 约定：树已 build，累计 cost 已由用户安排修复。

- **`agent.tree_memory()`**
  - 目的：读取当前缩并树中最大的 tensor 大小。
  - 维护了什么：读取树顶已有的 hist_max_weight，换算为实际 tensor 元素数，包括原始 tensor leaves。
  - 没有维护什么：不修复任何数值，不计算多个 tensors 同时存活时的总内存。
  - 约定：树已 build，hist_max_weight 已由用户安排修复。无论内部是 LINEAR 还是 LOG，返回值都是实际元素数，不是字节数；是否取对数由调用者决定。

- **`window.window_cost()` / `agent.window_cost()`**
  - 目的：取得窗口内部 cost。窗口可以直接查询；Agent 接口调用当前 view 的同名函数。
  - 维护了什么：每次现场累加 internal nodes 的 this_cost，返回总和，不含窗口 leaves 及其后代的 cost；单节点窗口返回当前数值域的加法零元。
  - 没有维护什么：不修复节点累计 cost/max weight，不修改计数、候选表或 view，也不保存查询结果。
  - 约定：窗口 internal nodes 列表有效，this_cost 正确；不依赖 leaf_num 或节点累计值是否正确。窗口接口在 optimize 前后都可使用；Agent 接口要求正在执行 optimizer，进入子窗口时查询子窗口，返回父窗口后查询父窗口。

### 嵌套逻辑：把窗口优化转化为子窗口优化

以下是用户编写 `optimizer.run(agent, cost, rand)` 时可组织的操作。当前窗口为 `*agent.view()`。选出 sub_window 后交给下一层 optimizer；下一层使用同一个 Agent。循环次数、是否重新 build、是否接受结果，由用户决定。

- **`agent.rebuild_window(builder, rand)`**
  - 目的：用 builder 重新生成当前窗口内部的缩并树；也可以不调用，沿用当前树。
  - 维护了什么：复用 internal nodes 建立窗口内连接，计算内部节点的 indices、this_weight、this_cost、contraction_cost、hist_max_weight、children_num；按 leaves 当前的 leaf_num 计算新内部节点的计数，清除本窗口旧的可选 roots。
  - 没有维护什么：不修复 leaves 内部或祖先累计值，不额外累加窗口内部 cost；不替父窗口更新可选 roots。
  - 约定：这是 optimizer 内部重建当前窗口的步骤，属于 optimize 状态，不是 idle 时的首次 build_tree。root 地址、节点池、leaves 子树内部、Tree.working_lat 和边权保持原样。builder 将全部窗口 leaves 缩并到一起；leaves 的数值应正确。需要失败恢复时，用户先备份。

- **`auto [sub_window, cost] = agent.choose_sub_window(chooser, expander, size, rand)`**
  - 目的：从当前窗口中选择一个子窗口，先由 chooser 选 root，再由 expander 展开。
  - 维护了什么：必要时按现有 leaf_num 建立可选 roots；生成子窗口的 root、leaves、internal_nodes，以 std::pair<TreeWindow, double> 返回窗口及展开时累加的内部 cost，不做额外遍历。
  - 没有维护什么：不初始化或修复 leaf_num，不修复节点的 indices 或 cost/weight；leaf_num 仍属于父窗口层。
  - 约定：size 至少为 2。候选 root 至少覆盖 `max(floor(0.8*size),3)` 个父层 leaves，size=2 时至少覆盖 2 个，不再按连通性筛选。优化器将请求大小限制在当前分量的 frontier 大小以内。无候选时报错，程序会提前检查并正常结束。实际子窗口 leaf 数为目标 size 与所选 root 父层 leaf 总数的较小值。chooser 实现 `run(window,rand)`，从 window.available_nodes() 返回节点；expander 实现 `run(window,root,size,rand)`，返回完整 WindowExpansion。

- **`agent.back_up(sub_window)`**
  - 目的：保存子窗口，供拒绝更新后恢复。
  - 维护了什么：只保存 internal_nodes 中各节点的原地址和节点副本，副本包含连接和节点数值；不要求节点按父子顺序排列。
  - 没有维护什么：不修复当前树，也不保存 leaves 子树内部和祖先的状态；过期数值会原样进入备份。独立的 cost 输入由调用者保留，不属于 Backup。
  - 约定：不修改当前树或 view；窗口结构有效，后续更新保留原 frontier 和节点池。`agent.back_up()` 备份当前 view。

- **`agent.optimize(sub_window, sub_optimizer, cost, rand)`**
  - 目的：执行子窗口优化，并使父窗口能继续选择。
  - 维护了什么：临时将 view 切到 sub_window，依次调用 sub_optimizer.init(agent)、run(agent, cost, rand)、finish(agent, parent)。finish 执行时 view 仍是子窗口，parent 是调用者窗口；随后 Agent 更新父窗口已有的可选 roots，再恢复原 view。run 返回 true 或 false 都调用 finish；没有候选表也一样。若传入的就是当前 view，不重复调用 init 或 finish。子窗口数值由 sub_optimizer 负责。
  - 没有维护什么：不重新计算或保存 cost 输入，不额外修复节点累计 cost、hist_max_weight 或祖先累计值。
  - 约定：在当前 optimizer.run 内调用，sub_window 在当前 view 内，优化保留 frontier 和节点池；备份、接受判定和回滚由用户组织。false 不意味着回滚。若 init 或 run 抛异常，不再调用 finish；Agent 返回调用者 view、清除候选表，但树可能只改了一部分，不自动恢复，也不保证计数有效，应先 restore 后继续。普通 optimizer 可继承 CountedOptimizer 获得计数钩子；自行实现钩子时，必须在正常返回前保持或恢复父层计数。

- **`agent.restore(sub_window, saved)`**
  - 目的：恢复子窗口，并使父窗口能继续选择。
  - 维护了什么：把副本写回原节点，恢复子窗口的连接和节点数值，并修复孩子的 parent；有当前 view 时恢复父层 leaf_num 并更新可选 roots。子窗口以后重新选择时再准备自己的选择状态。
  - 没有维护什么：不修改 leaves 和 internal_nodes 列表及其顺序，不修复 leaves 内部或祖先累计值，不重新计算窗口内部 cost；节点数值恢复为备份值，不保证备份时的数值本来就正确。
  - 约定：有当前 view 时，它应是包含 sub_window 的父窗口或 sub_window 本身；最外层调用结束后也可以用带 sub_window 的接口恢复，此时没有活动计数层需要维护。saved 属于 sub_window，frontier 和节点池未被替换；root 地址和外部 parent 保持原样，备份可重复使用。`agent.restore(saved)` 恢复当前 view。若候选结果此前已传播到祖先，恢复后还需 `agent.fix_ancestors(sub_window)`。

- **`agent.update_available_nodes(sub_window)`**
  - 目的：直接修改子窗口后，更新父窗口已有的可选 roots。
  - 维护了什么：根据当前 leaf_num，更新受影响节点是否属于可选 roots；尚未建立候选表时不做处理。
  - 没有维护什么：不准备、切换或恢复 leaf_num，不修复节点的 indices 或 cost/weight。
  - 约定：leaf_num 已经属于当前 view 且正确，sub_window 的 frontier 和节点池不变；通过 agent.optimize 或 agent.restore 更新时已处理，不需重复调用。

- **`double cost = agent.fix_cost()`**
  - 目的：一批子窗口优化结束后，修复当前窗口的累计数值。
  - 维护了什么：重算窗口内部节点的 contraction_cost、hist_max_weight、leaf_num，并返回窗口内部 this_cost 的总和，不含 leaves 内部的 cost。
  - 没有维护什么：不修复 flat_inds、this_cost、this_weight、children_num、leaves 内部或祖先累计值；返回的 cost 不存入窗口。
  - 约定：this 值和 leaves 的累计值正确。直接按当前 view 的 leaf_num=1 停止，不重新设置计数边界。需要向上交付正确累计值时，在本层 run 返回前调用；`agent.fix_cost(true)` 可随后继续修复祖先。

- **`agent.fix_ancestors(sub_window)`**
  - 目的：子窗口累计值已正确后，将变化向上传播。
  - 维护了什么：从 sub_window.root 的 parent 到整棵树顶点，重算节点 contraction_cost 和 hist_max_weight。
  - 没有维护什么：不进入子窗口，不修复 leaf_num，不切换 view，也不重新计算窗口内部 cost。
  - 约定：子窗口 root 和沿途其他孩子的累计值已正确；`agent.fix_ancestors()` 从当前 view 的 root 向上修复。

- **`agent.set_leaves(new_leaves)`**
  - 目的：需要在不同粗化层级继续优化时，改变当前窗口的停止边界。
  - 维护了什么：更新当前 view 的 leaves 和 internal_nodes，清除旧候选表，并建立新 frontier 的 leaf_num。
  - 没有维护什么：不修复节点数值，不重新计算 cost，不同步 Tree.leaves 或其他窗口的列表。
  - 约定：新 leaves 是有效 frontier；它只改变窗口范围，不修改树结构，也不执行 coarse 算法。窗口范围改变后，旧 cost 不代表新范围的内部 cost。嵌套 optimize 返回前要保留传入窗口的 frontier；不同 frontier 的独立优化可以创建另一个窗口，交给下一次最外层 optimize。

### 模拟退火

`AnnealingOptimizer` 按一个可配置温度段执行 NNI 尝试，自行检查 `stop.max_steps` 和 `stop.time_limit_s`。每次从窗口中除 root 外的 internal nodes 均匀选一个，再均匀选一个 child 与 sibling 交换。同一条 edge 和同一 child 方向可以逆转此变换。`schedule.connected=true` 要求 true 窗口标签并保持连通缩并，不连通 proposal 计为拒绝、不重抽；false 允许外积并留下 false 标签，不逐次维护连通性缓存或筛选 root。当 SA 是最外层调用且要求连通输出时，它在最终报告前修复返回的树及导出的 best 快照；嵌套 SA 将修复交给调用者。

接受能量为 $E=\log_{10}F$。默认 `RotationEnergy::global` 使用固定窗口的累计 cost，包含固定 frontier 子树、不含窗口外分量；`RotationEnergy::local` 只取改变的两个节点各自的缩并 cost（`this_cost`）之和，不包括其子树的累计 cost。两种规则的升降方向相同，相对变化量不同。Metropolis 接受下降及相等的 cost，上坡接受概率为 $\exp[-(E'-E)/T]$；温度为 0 时只接受不增大的 proposal。LINEAR 和 LOG 构建均采用此定义。统一接口中的 `cost` 参数未使用；SA 在开始时修复当前窗口的累计缓存，frontier 子树的值需事先正确。Observer 的 cost、`result.final_cost` 和最优树选择仍针对完整的当前窗口。

`nestopt/kernels/rotation3.hpp` 中的 rotation 是直接调用的内联函数，不是 Optimizer。`propose_three_subtree_rotation` 使用可复用的 `ThreeSubtreeRotation` 临时对象计算候选，不改树；`rotation_cost` 沿受影响的祖先路径算到指定 root；`apply_three_subtree_rotation` 接受候选并修复这段路径的 cost/max-size 缓存，随后该 proposal 失效。每次 proposal 不构造小窗口、不遍历整个窗口，也不备份树。选中的 lower 必须是 internal node，且其 internal parent 也在窗口内；提案与写回之间树不能改变。root/frontier 地址、总 boundary 和 internal-node pool 保持不变。直接调用 kernel 时，由调用者维护可选 root 列表。

在回调或返回边界清除可选 root 列表，不逐次旋转清除。局域能量且 `best_policy=none` 时，累计 cost/max-size 缓存延迟到回调或返回前修复；接受判断不需要这些累计值。全局能量或 best 跟踪模式逐次维护缓存。连通性标签在优化器调用边界处理，不在每次旋转中维护。`result.stats` 记录尝试数、合法 proposal 数、接受数和上坡接受数。独立的 `callbacks.output`、`callbacks.save` 接收进度、真实 Agent 及可选 forest 标识；时间间隔放在 `callbacks` 中，`output_interval_steps`、`save_interval_steps` 可再限制步数频率，0 表示不限制。开始和结束总会通知已安装的回调。回调不能修改树。无回调、无时间限制时，循环内不读时钟，启用 best 跟踪并发现更好结果时的计时除外。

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

第 $i+1$ 次尝试使用 $T_i=\max(T_{\rm final},T_{\rm initial}q^i)$，其中 `schedule.cooling_factor` 是倍率 $q\in(0,1]$；非法和拒绝的尝试也推进降温。到达末温后继续恒温运行，直到达到停止条件。初末温相等表示恒温，两者同时为 0 表示只接受 cost 不增大的更新；其他情况要求 `0 < final <= initial`。至少设置正的步数上限或时间上限之一；可以只按时间停止，时间限制不会改变降温速度。

`AnnealingBestPolicy::none`（默认）不跟踪或备份 best，返回末态；`track` 保留最好树的备份，但仍返回当前末态；`restore` 在最终回调之前恢复 best。`best_tree()` 提供已跟踪的备份，关闭跟踪时调用会报错。`result.initial_cost`、`final_cost`、`best_cost`、`best_step` 和 `time_to_best_s` 每次调用重新统计，未跟踪的 `best_cost` 为 NaN。`AnnealingProgress` 包含事件、尝试步号、温度、当前 cost 和最好 cost。`run` 返回是否接受过 proposal。Forest 将整个调用视为原子操作。

程序层用同一种 SA 拼接高温预热、降温和末温保持，各段沿用当前树及随机数流。高温和降温段使用 `none`；选择 `sa_return_state=best` 时，仅末温段使用 `track`，从入口状态开始跟踪，在保存当前末态后恢复该段 best。`terminal` 则全程关闭跟踪。`sa_total_steps` 包含 `sa_warmup_steps` 和 `sa_hold_steps`，其余步数用于降温；两个保持段默认均为 0，没有运行末温段时返回状态标为 `terminal`。默认各阶段每 10 万次尝试输出一次，并记录端点；默认保存降温前后及已完成阶段的树，周期保存仍可单独配置。通用 SA 内部不包含专门的预热或末温保持循环。

`sa_save_times_s dv 1 2 4 ...` 按每次运行的累计秒数分别保存当前树，时间须为递增正数；即使时间上限中断某个阶段，也另存最终树。该功能不依赖进度输出；`.time_checkpoints.tsv` 记录目标和实际时间、尝试数、分量、cost、weight 及文件名。检查间隔不大于 0.1 秒，实际时间还受优化器时钟轮询和 I/O 影响。按时间输出二进制轨迹时，设置 `log_interval_steps=0`、`log_interval_s=0.1`。

完整搜索的 restart 属于应用层策略，由 `source/run_common.hpp` 中共用的普通函数 `example::run_restarts` 实现，不属于 `AnnealingSchedule` 或某个 Optimizer。LO、NLO、SA 和 Forest 都调用这个外层函数。它在每次额外搜索前恢复原始树，最后恢复各次返回结果中 cost 最低的一棵。搜索回调自行管理 optimizer 和随机数流，返回时须保持 cost 缓存正确、窗口 root/node pool/frontier 不变。程序参数 `restarts` 表示额外搜索次数（默认 0），步数和时间上限均按单次搜索配置；`.restarts.tsv` 记录各次 cost、选中的最好结果编号及累计用时。

### Reference Optimizers

程序选项 `sa_warmup_temperatures dv 5 4 3 2 1` 将总预热步数 `sa_warmup_steps` 平均分到这些恒温阶段，余数分给前面的阶段。温度须非递增，最后一档等于 `sa_initial_temperature`；空列表保持原来的单温度预热。中间阶段保存为 `warm1.tree`、`warm2.tree` 等，`warm.tree` 仍表示全部预热结束。所有预热阶段沿用同一棵当前树和随机数流，不跟踪 best。

`annealing_local.hpp` 提供 `AnnealingLocalOptimizer<LatType>`：默认先用局域能量在固定温度 1 做 100 万次 SA 尝试，再做 1000 次 LO(12)，LO 沿用 randomness=0.01。需要在 LO 前加一段降温时，通过 `cooling.emplace()` 配置第二个 `AnnealingOptimizer`。各段分别保存参数、统计和停止条件。SA 默认没有输出/保存回调，也不跟踪或备份 best。各段沿用同一窗口的当前树和随机数流，最后返回 LO 末态，不额外挑选 best。组合层将 `identifier` 传给每一段，也可作为 `NestedOptimizer<AnnealingLocalOptimizer<>>` 的内层优化器。只有下一段要求连通输入时，组合层才会先修复 false 连通标签。最外层返回时执行 Agent 的输出要求。Local 同样使用窗口标签协议，不临时切换 Agent 的全局设置。

`nestopt/reference_optimizer/local.hpp` 中的 `LocalOptimizer<LatType, Chooser, Expander>` 重复选择窗口并调用 ExactOptimizer。Chooser 和 Expander 默认分别为 `RandomRootChooser` 和 `RandomExpander`；可在构造时指定，例如 `LocalOptimizer local(FlopsRootChooser{}, BFSExpander{});`，策略类型自动推导。两者作为 `chooser` 和 `expander` 成员保存，整个调用使用这一组策略。`nested.hpp` 中的 `NestedOptimizer<InnerOptimizer, Builder, LatType>` 选择较大窗口，使用 builder 和 inner optimizer 构造候选，再按原来的随机阈值接受或恢复；窗口选择、trial 和接受逻辑不变。小于等于 16 的连通分量执行一次 exact，仍由程序层决定，不嵌入这些通用 optimizer。

每个 optimizer **自己拥有** `StopCondition stop`。`max_steps` 和 `time_limit_s` 都可选，只设一种或同时设置均可，先达到者停止；`0` 表示不做更新，`std::nullopt` 才表示不限制。运行时的计步和 timer 是每次调用新建的局部状态，不随候选继承。Local 的步数是局部求解尝试次数，Nested 是候选尝试次数，Forest 是完整子调用次数，均不要求本次尝试改善树。Nested 的 `steps_run`、`attempts` 和 `NestedProgress::step` 都按候选尝试计数；`windows_run`、`NestedProgress::window` 另外记录外层窗口数，`trial` 表示当前窗口内的第几次尝试。每次候选开始前都检查步数和时间上限，步数用尽时不再补完当前窗口剩余的 trials。NLO 的 inner 自己持有停止条件，已经开始的 inner 调用不会被打断。

`callbacks.output` 和 `callbacks.save` 独立可选，签名为 `void(const Progress&, const Agent<LatType>&, const OptimizerIdentifier&)`。各自的 `output_interval_s`、`save_interval_s` 默认为 0，即每次进度通知；开始和结束强制通知。进度中的 `OptimizerEvent::{start,update,finish}` 区分阶段。调用前修复 cost，保存回调可以直接使用传入 Agent 的 `save_tree`，不要捕获原始输入树或修改正在运行的树。关闭回调不影响接受、备份、恢复及最终 cost 修复。回调只在同步调用期间借用 Agent，不应保留其引用到候选销毁以后。

`OptimizerIdentifier` 是 `ForestPosition{generation, tree}` 的路径，独立调用默认空。Forest 给每个候选设置从 0 开始的代数和树编号；嵌套 Forest 再追加一层。它是一次 forest 运行内部的调用标识，不是跨 restart 或进程的全局 ID；程序可在回调中补上 run/component 或输出目录。标识不参与采样、接受或排序。

### 通用串行 Forest

`nestopt/reference_optimizer/forest.hpp` 提供完整的 `ForestOptimizer<Optimizer, LatType>`。Forest 是同一 optimizer 类型的串行种群，每个候选独立拥有完整 Tree、Agent、窗口、optimizer 状态和 RNG。新候选复制父候选的树和 optimizer 状态，但从外层 RNG 取新 seed。子 optimizer 必须支持值复制，使用前清空或重绑定指向旧树的 scratch 指针。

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

Forest 在子调用之间检查自己的停止条件，**不分配子时间片、不改写子停止条件**。一旦开始子调用就完整执行，返回后计入结果；因此时间上限是软上限。最后一代可以不完整，其已完成候选仍参与 best 比较，不再为补齐一代启动更多调用。`result.batches` 计完整子调用，`result.generations` 只计完整代。预算已耗尽时不启动子调用，也不消耗用于候选的随机数。

第一代复制输入树；之后按窗口 root 的累计 cost 稳定排序，保留最好的 `max(1, floor(num_trees * keep_fraction))` 棵，循环复制为下一代。每个候选通过自己的 Agent 运行。Forest 比较初始树与所有返回状态，不改变子算法的接受或 best 策略；原始单温度 SA 仍返回最后链状态，不自动变成其内部最低值。Optimizer 必须保留 root、node pool、frontier、边界及固定子树。最终 best 路径写回原窗口，不替换原节点池；候选异常时不写回半成品。

Forest 有自己的 `callbacks`；候选批次通知使用候选 Agent 和相应标识，开始/最终通知使用原始 Agent 和 forest 本身的标识。Forest 的 save 只对达到当前 best 的已完成候选及开始/最终状态触发，不会用较差候选覆盖 best；最终通知发生在 best 写回以后。可选 `configure(Optimizer&, RNG&, const OptimizerIdentifier&)` 在每个候选开始前配置子算法，不负责计时。

`ForestProgress` 含代数、树编号、父排名、批次数和 cost；`ForestResult` 含初始/最好 cost、`best_batch`（从 1 编号，初始树为 0）及 `stopped`。所有正常返回路径都保留 best。

### Forest 程序

`source/run_forest.cpp` 构造普通的 `LocalOptimizer`，再传给 `ForestOptimizer`。所有候选使用均匀随机选根、随机展开和固定的 `randomness=0.01`，不使用窗口缓存、root 排除或重新激活，也不再按候选切换策略。窗口大小和接受规则直接使用 Local 的实现。

`forest_subtree_size` 设置 Local 的目标窗口大小，`forest_subtree_maxiter` 设置每次子调用的窗口更新次数上限。`time_limit_s` 限制 forest 整体，不改写子调用停止条件。原来的 search/weight/power 列表选项已删除。输出记录更新次数及成功求解窗口数，不再输出缓存相关统计；best 和 time-to-best 对应 forest 收到的候选返回状态。

### Cotengra 原规则对照优化器

只有新增对照实现放在 `nestopt/comparison_optimizer/`；已有 `reference_optimizer/` 类的位置和搜索策略不变。移植依据为 Cotengra **0.8.3** 的 `core.py`、`pathfinders/path_simulated_annealing.py` 和 `scoring.py`，参见官方 [Forest API](https://cotengra.readthedocs.io/en/latest/autoapi/cotengra/core/index.html#cotengra.core.ContractionTree.subtree_reconfigure_forest) 和 [SA API](https://cotengra.readthedocs.io/en/latest/autoapi/cotengra/pathfinders/path_simulated_annealing/index.html)。本地 exact solver、RNG、等分数处理和日志开销不同，不能称为运行了官方 Cotengra，也不保证逐步路径一致。

- `cotengra_subtree.hpp`：`CotengraSubtreeOptimizer` 考虑全部内部根，包括只有两个有效叶的窗口；整个输入窗口不超过两个叶时不搜索。选根支持 `random`、`maximum`、`minimum`、`descend`；加权分数使用局部 FLOPs 或输出大小的 `1/weight_power` 次方。展开支持 random/BFS/DFS，遵循 Cotengra 的队列规则。Exact 使用 `randomness=0`。缓存键是窗口叶的逻辑 SSA 节点 ID 集合。重建的中间节点获得新 ID，即使其 tensor 集合不变；选中窗口的根保留 ID。同大小子树按 ID 排序，同权重根按中间节点插入顺序排序。命中后从当前候选表移除该根，实际求解后恢复全部候选。`stop.max_steps` 只计实际求解，不计缓存命中。父候选的 ID、计数器和缓存随复制继承；核对网络、frontier 和整树拓扑后，按后序遍历位置将元数据重新绑定到副本节点。网络、frontier 或树被外部改变后重置上下文；`clear_cache()` 仅清空缓存条目。
- `cotengra_forest.hpp`：`CotengraForestOptimizer` 默认 8 棵树、10 代（`num_restarts`）、保留一半、窗口大小 10、每个候选最多 100 次求解。每个候选从配置列表分别抽取 search、selection、weight、power，保留的父候选循环复制到下一代；每代只对当代新候选排序。返回最后一代排名最好的树，不用历史最好树替换。`secondary_weight=0.001` 对应 Cotengra 的 FLOPs 加 size/write 次要评分；纯 FLOP 对比设为零。`result.best_cost` 是最后选中候选的 cost，不一定是全程最低 FLOPs。
- `cotengra_annealing.hpp`：`CotengraAnnealingOptimizer` 使用 `schedule={tstart,tfinal,tsteps,numiter}`。每个温度进行 `numiter` 次 BFS sweep，而不是随机选根的固定步数。能量差为受影响的两次 contraction 的 `log2(new_local_flops)-log2(old_local_flops)`，上坡接受率为 `exp(-delta/T)`。默认从 2 降到 0.05，50 个温度，每个温度 50 次 sweep；单温度取几何中点。允许外积，Agent 必须设 `require_connected_output=false`。返回最后链状态，`result.best_cost` 单独记录历史最好值。

三者都自带停止条件和输出/保存回调。Forest 回调带候选标识，subtree 回调收到实际候选 Agent。可选时间上限是附加控制：subtree 在选根之间检查，SA 在 rotation 之间检查，Forest 在完整候选调用之间检查；最后一代未完成时保留其已完成候选。设置时间上限不会取消原有次数上限。

当前移植针对普通张量网络、不切片的 FLOP 对比，不包括联合 slicing 或并行调度。Subtree/Forest 要求 true 窗口标签；不连通网络应传入各连通分量的窗口。对照程序不会因为网络小而自动替换成整分量 exact。未覆盖的模式及官方实现的速度测量仍使用官方包。

`source/run_cotengra.cpp` 提供 `cotengra.out`，使用 `algorithm=forest|sa`；示例为 `examples/cotengra_{forest,sa}.option`。`forest_num_restarts` 是种群代数，共用的 `restarts` 才是从同一初始树重复完整搜索。`time_limit_s=0` 关闭可选时间限制，支持共用的 new/load/resume 模式。`.comparison.tsv` 记录初始、返回和历史最好 log10 cost、time-to-best、搜索时间及工作量（SA 的 rotation 尝试数或 Forest 的 exact 求解数），计时不包含初始化。`.csv` 记录当前值和历史最好值；`.tree`/`.snapshot` 保存算法返回状态，`.best.tree` 另存包含初始树在内的全程最低 FLOP 树。多次完整 restart 时，返回文件选各次返回状态中最低的一棵。历史记录不参与接受或候选筛选。

#### 规则核验（2026-11-04）

修改后重新核验，使用已安装的 Cotengra 0.8.3 和官方 cotengrust 0.2.1 源码包（SHA-256：`ec605f1427e57d788ea2858afb237a1c0cfb6b360612c931c73ff2af4f9646e4`）。本地结果为 `bench_tmp/cotengra_rule_alignment_20261104/results/audit.json`；修改前的结果单独保留在 `bench_tmp/cotengra_rule_audit_20261104/`。这些 benchmark 产物按仓库规则不跟踪，不随库发布。

- 24 组普通零温 greedy 案例，本地、Python、Rust 得到的树和 cost 相同；上述平行 bond 概率和维度为 1 的 cost 检查覆盖了之前发现的反例。
- 48 组子窗口 cost 与 Python/Rust exact 后端一致；这验证了所选连通窗口的求解，不代表整段选窗轨迹一致。
- 132 次本地 SA rotation 与官方 move 构造及局部能量逐步核对，另检查 BFS 次序和温度；三张量测试的 4096 次抽样符合 Metropolis 概率。五个 CLI 入口和本地核验程序均使用 `example::make_random_engine(seed)`，内部为 `std::seed_seq{0xc07eU, unsigned(seed)}`。旧 seed 对应的轨迹会改变，配对比较须加载相同的已保存初始树。SA 的核心 move、能量、降温和返回最终状态的规则未改；等大小子树的 SA 排序和随机数流不保证逐步相同。
- 将本地子调用返回树送入官方 Forest 调度器回放，在纯 FLOP 和默认次要评分下，共 24 次父候选选择及最终返回结果一致；这里只验证种群规则，不验证子优化器或缓存。
- SSA 缓存回归：先缓存两个叶的窗口，再通过三个叶的更新重建同一棵四张量树，本地和官方默认 SSA 均重新求解父窗口一次；官方可选的 `frozenset[int]` 则跳过它。本地树副本同样保留一次求解、五次命中的行为，验证了重建节点身份和缓存继承。这不等于完整随机搜索逐步一致；外部改变树上下文时清空本地缓存仍是额外保护策略。

### 停止逻辑：直接求解窗口

最底层仍使用同一个 optimize 接口，只把 sub_optimizer 换成 ExactOptimizer 或 OrderedOptimizer。它们直接求解传入的 sub_window，不再从中选择更小的窗口。

- **`agent.optimize(sub_window, exact, cost, rand)`**
  - 目的：直接求解并更新子窗口的缩并树，不再调用下一层优化器。
  - 维护了什么：exact 在子窗口 view 中维护树连接、flat_inds、this_weight、this_cost、children_num，并按孩子原有的计数更新 internal nodes 的 leaf_num。init 和 finish 为空，整个过程保留父层计数，不做进入或退出时的计数遍历；Agent 返回时更新父窗口可选 roots。
  - 没有维护什么：不修复节点累计 contraction_cost、hist_max_weight 或祖先累计值，不回写调用者的 cost。
  - 约定：子窗口 root 地址、节点池和 leaves 子树内部保持原样，输入 leaf_num 已属于调用者层且正确。exact 的 view 只用于读取窗口和写回，不在其中使用依赖小窗口计数的 choose_sub_window 或 fix_cost。传入的 cost 用作 exact kernel 的 cap 输入；需要当前窗口内部 cost 时，用选择时返回的值，或显式重新计算。false 表示无解且未改树；true 不保证严格下降。上层可完成一批 exact 更新后统一 fix_cost，不必每次修复祖先。

- **`agent.optimize(sub_window, ordered, cost, rand)`**
  - 目的：随机得到一个兼容当前树的 leaf 顺序，再求该顺序下最优的括号结构。
  - 维护了什么：复用全部 internal nodes，维护连接、flat_inds、this_weight、this_cost、children_num 和调用者层的 leaf_num；不重排 window.leaves 或 internal_nodes。Agent 返回时更新父窗口可选 roots。
  - 没有维护什么：不修复累计 contraction_cost、hist_max_weight 或祖先累计值，不回写 cost。接口中的 cost 为统一调用形式保留，ordered 不使用它作为 cap，也不读取 leaves 的累计 cost。
  - 约定：root 地址、根的 indices buffer 和 leaves 子树内部保持原样。输入 leaf_num 已属于调用者层且正确；与 exact 一样，不在这个求解器内调用依赖小窗口计数的操作。false 表示这个顺序下没有合法的连通缩并树，未改树；connected=false 允许外积。若原树满足连通要求，它也在本次搜索范围内，因此理论上结果不会比原树差，浮点近似可能带来微小差别。上层完成一批更新后显式 fix_cost。
