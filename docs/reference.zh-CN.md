# NestOpt API 参考：对象与操作

[English](reference.md) | [简体中文](reference.zh-CN.md)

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
  - `state()`：当前是 idle、build、load、optimize 还是 slice。首次 build_tree、load_tree 和 slice 只允许从 idle 开始；optimize 允许从 idle 或 optimize 开始。duplicate_tree 和 save_tree 只要求已绑定且 Tree 已 build，不切换状态。正常返回或抛异常时恢复进入前的状态。
  - 所属 Tree：通过 `work_on(tree)` 绑定，或在尚未绑定时通过 `load_tree(is)` 生成并绑定。同一时刻只操作一棵 Tree，同一棵 Tree 同时只能有一个 Agent；空闲时可以换到另一棵同类型的 Tree。
  - `has_tree()`：是否仍绑定一棵存活的 Tree。Tree 销毁时自动清空绑定，之后返回 false；Agent 的析构不会再访问该 Tree。Agent 先销毁时也解除绑定，不要求固定的销毁顺序。
  - 首次建树：`build_tree(preprocessor, builder, rand, build_trials=1)` 先预处理 working_lat，再连接预处理后的 leaves；多次构建时保留 cost 最低的树。Tree 本身只保存数据，不提供 preprocess/build 操作。
  - `view()`：正在优化的窗口指针；最外层 optimize 之外为 nullptr。由 optimize 管理，用户不手动切换。
  - 窗口操作：直接实现选子窗口、build、optimize、备份、恢复、数值修复、计数维护和可选 roots 维护，不再转发给 TreeWindow 的操作函数。TreeWindow 只保存窗口数据并提供只读查询；各窗口的可选 roots 仍分别保存在各自窗口中。普通操作针对当前 view，optimize 临时进入子窗口后返回。
  - cost 和 memory 查询：tree_cost()、tree_memory() 读取树顶的累计缓存，其中 tree_memory() 返回最大 tensor 的实际元素数；window_cost() 现场计算当前 view 的内部 cost。三个接口都不需要参数。查询不修复缓存，也不切换 view。

- **WindowExpansion（展开结果）**：窗口 leaves、internal nodes 和展开时累加的 cost。cost 随选择结果单独返回，不存入 TreeWindow。

- **Preprocessor（预处理策略）**：决定哪些 tensors 可以提前吸收。`nestopt::Preprocess<NodeKey>` 接受 `PreprocessMode::none`、`bounded` 或 `aggressive`，并可用 `avoids` 排除节点。`bounded` 使用双邻居 $q o \le p$ 判据，在 dense-FLOP 模型下把最优 cost 的可能劣化限制在固定 contraction cost 内，但不保持无约束全局最优。`NonPreprocess` 是保留的 no-op 兼容策略。

- **Chooser（选 root 的策略）**：决定选哪个 root。RandomRootChooser 在可选 roots 中均匀选择；BalanceRootChooser 按 `4*L*R/(L+R)^2 + weight_floor` 加权选择，左右规模越接近，权重越大。

- **BalanceRootChooser（按左右平衡程度选 root）**：位于 `nestopt/window/root_choosers/balance.hpp`。默认 `local_counts=true`、`weight_floor=0`，对应旧版 local_balance：L、R 分别为左右孩子向下 `floor(目标 size/2)` 层内的可见节点数，孩子本身算第一层，遇到当前窗口 leaf 就停止。目标 size=100 时就是 local N50。设 `local_counts=false` 时，对应旧版 balance，L、R 改为左右子树的当前窗口 leaf 数量。weight_floor 必须非负；设为 0.1 即在每个候选权重上加 0.1。每次选择重新计算权重，只复用临时容器的容量，不保存跨更新的权重结果；不修改计数、树或候选顺序，也不向父节点移动。窗口如何展开仍由 expander 决定。

- **Expander（选窗口形状的策略）**：决定从 root 怎样展开出窗口。现有 RandomExpander 随机拆开可展开节点，直到达到目标 size 或不能再拆。

- **Optimizer（窗口求解策略）**：提供 `init(agent)`、`run(agent, cost, rand)` 和 `finish(agent, parent)`。run 通过 agent.view() 取得待优化的窗口，返回 bool；cost 由调用者显式传入，Agent 不保存它。init 和 finish 负责计数层的建立与恢复。可以继续选择并优化子窗口，也可以直接求解当前窗口。现有 ExactOptimizer 可配置 randomness 和是否要求连通缩并，其 init 和 finish 不做任何事。

- **OrderedOptimizer（固定顺序求最优括号结构）**：位于 `nestopt/optimizers/ordered.hpp`。默认 `connected=true`，只允许有公共边的两个结果缩并。每次调用先在当前树上随机选择左右孩子的遍历顺序，再用区间 DP 求这个 leaf 顺序下最优的缩并树；不是任意打乱 leaves，也不保证所有顺序中的全局最优。内部保存可复用的临时容器，不保存另一棵树；时间 O(n^3)、空间 O(n^2)。init 和 finish 为空，不切换计数层。一次调用只做一次排序求解，多次迭代由外层 optimizer 组织。

- **CountedOptimizer（普通 optimizer 的计数基类）**：用户编写的普通 optimizer 继承它，只需实现 run。基类的 init 调用 Agent 建立当前窗口计数；finish 调用 Agent 在存在父窗口时恢复父层计数，不修复 cost 或 memory。没有虚函数，也不保存一份计数表。ExactOptimizer 和 OrderedOptimizer 不继承它。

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

- **`Agent agent; agent.work_on(tree)`**
  - 目的：指定后续操作的 Tree。
  - 维护了什么：记录 Tree，检查它未被其他 Agent 使用。空闲时换到另一棵 Tree，会解除之前的绑定；重复绑定当前 Tree 不做额外处理。Tree 或 Agent 任一析构时解除绑定。
  - 没有维护什么：不生成树，不改变 working_lat、leaves、计数或数值，也不设置 view。
  - 约定：对已有 Tree 操作前先绑定；从完整文件 load 则不需要这一步。Tree 销毁后 has_tree 为 false，访问 tree 或执行依赖树的操作会报错，不会解引用旧指针。只有 idle 时允许 work_on。默认使用 TensorNetwork；保留的旧 net::Network 输入对应 `Agent<LegacyLat>`。

- **`agent.build_tree(preprocessor, builder, rand, build_trials=1)`**
  - 目的：先预处理，再首次生成完整缩并树。
  - 维护了什么：操作期间 state=build。preprocessor 在 working_lat 上提前吸收 tensors，只执行一次；builder 随后进行 build_trials 次构建，每次在 working_lat 的副本上连接相同的预处理后节点，保留 contraction_cost 最低的树，相同时保留较早的候选。释放其他候选新建的内部节点，修复共享 leaves 指向获胜树的 parent。Tree.leaves 仍保存原始 tensor 节点。新节点的 indices、this_weight、this_cost、contraction_cost、hist_max_weight、children_num 由缩并函数计算；成功后 built=true，state 回到 idle。
  - 没有维护什么：不修复已有输入节点的数值，不建立窗口层级的计数和可选 roots，也不设置 view。
  - 约定：Agent 已绑定且 idle，Tree 尚未建树且 working TN 非空，build_trials 必须为正数。不预处理时传 `NonPreprocess{}`；需要预处理时传 `Preprocess<NodeKey>` 或自定义吸收策略。原始 tensors 保留在预处理节点的子树中，flat edge 的 ID 和权重不变。builder 不修改预处理后的 working_lat 和原始 leaves；只剩一个预处理节点时直接作为树顶。任意 trial 抛异常或未连接全部 leaves 时，释放所有候选的新内部节点，不安装半成品树，built 仍为 false，state 回到 idle，保留已完成的预处理；可以再次调用 build_tree 重试。

- **`auto sliced = agent.slice()`**
  - 目的：选一条边，将它固定为某个 index 值；按所有 index 值重复缩并时，总工作量尽可能小。
  - 维护了什么：state 临时变为 slice。对所有仍存在且维数大于 1 的边，比较 `原 bond dimension × 切片后整棵树 cost`，选最小者；从每个节点的 flat_inds 和 working_lat 删除这条边，flat_edges 对应槽位设为单位元，更新所有受影响的 this_weight、this_cost，再从下往上重算整棵树的 contraction_cost 和 hist_max_weight。记录并返回 Slice{edge, log_dimension}，最后 state 回到 idle。
  - 没有维护什么：不改变树的连接、节点地址、全局 leaves、children_num 或 leaf_num，不优化新的缩并顺序，不恢复或重写以前的 Backup。
  - 约定：Agent 已绑定且 idle，Tree 已 built；this_cost、this_weight 和 indices 正确，累计缓存允许尚未修复。和旧 slice 一样，候选包含内部边和开放指标，也包含 preprocess 子树里的边。没有可切的边时抛异常，不修改树。切边后可继续优化现有窗口，但要重新取得 cost，不能再使用切边前的 Backup。

- **`agent.compact_tree()`**
  - 目的：取得整棵当前缩并树的结构，返回独立的 CompactTree。
  - 维护了什么：按原始 tensor 编号导出完整缩并关系，并复制全部切边的 bond ID 和原维度的 log10；即使 Agent 正在优化一个子窗口，返回的仍是整棵树。
  - 没有维护什么：不修改树、Agent 状态或窗口，不读取或修复 cost、memory 和计数；树后续变化不会修改已返回的列表。
  - 约定：Agent 已绑定且 Tree 已 build。切边后返回每个切片共用的树结构，切边记录包含在返回对象的 slices 中。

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

- **`tree = agent.load_tree(*saved)` / `tree = agent.load_tree(is)`**
  - 目的：从另一棵 Tree 或输入流生成并绑定一棵新树。
  - 维护了什么：state 临时变为 load。从 Tree 加载时先 duplicate，不消耗或修改源 Tree；从流加载时直接读取，不额外复制。保留原始 leaves、预处理后的 working_lat、flat_edges 和切边记录，重算整棵树的 contraction_cost 和 hist_max_weight，包括预处理后的 leaves 以下的子树。返回独立拥有数据的 unique_ptr，built=true，并绑定 Agent，结束后回到 idle。
  - 没有维护什么：不修改任何已有 Tree，不重算 this_cost、this_weight、indices 或计数，不恢复随机数或优化器状态。
  - 约定：Agent idle 且未绑定 Tree，源 Tree 要求已 build。输入的 this_cost 和 this_weight 应正确，累计缓存允许过期；修复不依赖 leaf_num。返回的树销毁后自动解除 Agent 绑定。读取失败后 Agent 仍未绑定。

- **`agent.load_tree(compact_tree)`**
  - 目的：按给定缩并顺序建立当前 Tree。
  - 维护了什么：连接原始 tensor 节点，按输入 bond ID 恢复切边，计算 indices、this_weight、this_cost、contraction_cost、hist_max_weight 和叶节点计数。成功后 built=true；Tree 对象和 Agent 绑定不变。
  - 没有维护什么：不执行 preprocess 或随机 builder，不恢复原来的 preprocess 分组、随机数或优化器状态，不建立窗口的可选 roots。
  - 约定：Agent 已绑定且 idle，Tree 由原始 TN 构造且未 build；输入 pair 使用原始 tensor ID，结果继承左侧 ID。全局 leaves 保持为原始 tensors。文件省略 slice 部分时视为未切边。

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

- **`agent.optimize(global, optimizer, cost, rand)`**
  - 目的：将全局优化交给 optimizer，直接开始整个过程。
  - 维护了什么：设置当前 view、清除旧候选表，依次调用 optimizer.init(agent)、optimizer.run(agent, cost, rand)、optimizer.finish(agent, nullptr)，返回 run 的 bool；最外层结束时 view 变回 nullptr。计数由 optimizer 维护，cost 原样传递，不保存、不重新计算。
  - 没有维护什么：不额外修复累计数值，不自动接受或恢复树。
  - 约定：Tree 已 built，Agent 当前为 idle 或 optimize；global 属于同一 Tree，范围有效。操作期间 state=optimize，结束或抛异常后恢复原状态。optimizer 对当前 view 工作。下面的嵌套逻辑和最底层 exact 使用同一个接口，不需要额外的进入或退出调用。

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
  - 约定：size 至少为 2。候选 root 至少覆盖 `max(floor(0.8*size),3)` 个父层 leaves，size=2 时至少覆盖 2 个；无候选时报错。实际子窗口 leaf 数为目标 size 与所选 root 父层 leaf 总数的较小值。chooser 实现 `run(window,rand)`，从 window.available_nodes() 返回一个节点；expander 实现 `run(window,root,size,rand)`，返回完整 WindowExpansion。两种策略可独立组合。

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
