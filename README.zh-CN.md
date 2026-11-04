# NestOpt

[English](README.md) | [简体中文](README.zh-CN.md)

**张量网络缩并树的嵌套优化器。**

NestOpt 是用于寻找和优化张量网络缩并顺序的 C++23 库。输入网络的连接关系和 bond 维度，构造缩并树，再搜索缩并代价更低的顺序。

本库负责规划缩并顺序，不保存张量元素，也不执行实际的张量数值缩并。

## 主要功能

- 随机、Greedy/Random-Greedy、路径、精确、随机聚类粗粒化和递归划分等初始树 builder。
- 小窗口的精确优化，以及给定叶子顺序的排序优化。
- 直接调用三子树 rotation（NNI）的模拟退火。
- 带加权局部搜索和候选筛选的 Forest reconfiguration。
- 可自由组合的窗口选择、重建、备份和恢复，用于局部优化和嵌套优化。
- 预处理、bond slicing、缩并代价与张量大小估计。
- 导出缩并顺序，保存和加载完整树以继续优化。

仓库提供可直接运行的单层、两层、模拟退火及 Forest 程序，以及 PEPS、Sycamore 和祖冲之网络样例。

## 快速开始

需要 CMake 3.22 或更新版本、支持 C++23 的编译器，以及预设构建所用的 Make。依赖头文件已经随库附带，不需要另行下载依赖仓库。

在仓库根目录运行：

```sh
cmake --preset profile
cmake --build --preset profile -j2
ctest --preset profile

./build-profile/one_level.out examples/one_level.option
```

这个例子优化随库提供的 12×12 PEPS 网络，结果写入 `output/one_level` 前缀的文件。

内部计算默认使用 `LINEAR`。需要对数计算时，将配置、构建和测试的 preset 换成 `profile-log`，可执行文件位于 `build-profile-log/`。无论内部采用哪种方式，都可以读取两种 scale 的输入文件。

GCC 和 Clang 默认使用 `-Ofast -march=native`。要禁用 fast-math 和本机专用指令，在配置命令中加入 `-DNESTOPT_ENABLE_NATIVE_FAST_MATH=OFF`。特别是准备把二进制程序放到其他 CPU 上运行时，应关闭这个选项。

## 运行优化程序

### 单层优化

`one_level.out` 反复选择一个小窗口，用精确求解器优化。新建任务使用选定的初始树 builder，构建 build_trials 次并保留 cost 最低的一棵。

随附配置使用 LO(16)：目标窗口大小为 16，优化 10000 步。

```sh
./build-profile/one_level.out examples/one_level.option
```

### 两层优化

`two_level.out` 选择较大的外层窗口，通过多次小窗口优化来优化它。每次外层 trial 都先随机重建这个窗口，再决定接受结果还是恢复旧树。

随附配置使用 NLO(100,6)：目标外层窗口大小为 100，跑 1000 个外层步骤；每次 trial 做 25000 步内层 LO(6)，每个外层窗口最多尝试 5 次。

```sh
./build-profile/two_level.out examples/two_level.option
```

两个程序新建任务时默认使用 aggressive 预处理，并优化预处理后的窗口，保留已经固定的缩并。load 和 resume 配置采用相同的优化参数；加载缩并顺序不恢复预处理分组，完整快照续算则保留分组。这些配置用于实际优化，不是短流程检查。只想快速检查时，可以减少步数或设置 `time_limit_s`。

### 模拟退火

`simulated_annealing.out` 均匀选择树上的 internal edge，再均匀选择一个 child 与 sibling 交换，构成三子树 NNI proposal，并使用 Metropolis 接受规则。完整 rotation window 的 root 是父节点 `upper`，按下文的统一规则筛选。`sa_connected=1` 时，重排前后的两个局部缩并都必须有公共 index；不合法的尝试直接计为拒绝，不重新抽样。树中其他位置可以保留不参与优化的外积。

```sh
./build-profile/simulated_annealing.out examples/simulated_annealing.option
```

单次 rotation 是直接调用的局部函数；`optimizers/rotation3.hpp` 的 `Rotation3Optimizer` 负责固定温度的一批旋转更新，`reference_optimizer/annealing.hpp` 的 `AnnealingOptimizer` 负责完整降温过程、两种运行模式及整轮 best 恢复。程序 `source/run_simulated_annealing.cpp` 直接配置并调用完整 optimizer。

原来的 `forest_subtree_search`、`forest_subtree_weight` 和 `forest_subtree_weight_pwr` 选项已删除，策略由构造 Local 时指定。

新建任务默认 `preprocess=none`，支持 `new`、`load`、`resume` 及共用的 `restarts`。Forest 在子调用之间检查自己的时间上限；每个候选按 `forest_subtree_maxiter` 独立运行。时间到后不再启动下一棵候选，不必凑满最后一代，已完成候选仍参与 best 比较。正在进行的子调用不被中断，因此实际用时可能超过设定上限。CLI 不接受 `forest_generations` 参数。

| 参数 | 含义 | 默认值 |
| --- | --- | --- |
| `sa_mode` | `fixed_temperature_count`：固定温度点数并均分时间；`fixed_steps_per_temperature`：固定每温度尝试数，持续降温直到总预算耗尽 | `fixed_temperature_count` |
| `sa_initial_temperature` | 初始温度，以 log10 cost 的能量差为单位 | 0.1 |
| `sa_final_temperature` | `fixed_temperature_count` 模式的最后温度，必须为正且不大于初始温度 | 0.0001 |
| `sa_temperature_steps` | `fixed_temperature_count` 模式的温度点数；设为 1 时只用初始温度 | 100 |
| `sa_updates_per_temperature` | `fixed_steps_per_temperature` 模式每个温度的尝试数，须为正；包括被拒绝的尝试 | 1000 |
| `sa_cooling_factor` | `fixed_steps_per_temperature` 模式完成一批尝试后的温度乘数，须严格介于 0 和 1 之间 | 0.95 |
| `time_limit_s` | 每次运行的搜索时间预算，单位秒，必须为正 | 必填 |
| `sa_connected` | 新形成的两个局部缩并是否都要求有公共 index | 1 |

`fixed_temperature_count` 模式将该分量的剩余时间预算按 `sa_temperature_steps` 均分，在初始和最终温度之间降温；每个温度用完自己的时间份额，不限制尝试数。`fixed_steps_per_temperature` 模式每个温度做 `sa_updates_per_temperature` 次尝试，然后将温度乘以 `sa_cooling_factor`。该模式不限制温度点数，也不设最终温度截止值，`sa_temperature_steps` 和 `sa_final_temperature` 不生效；总预算到期时可以打断最后一批尝试。两种模式都从上一温度的最后状态继续，最后恢复全过程找到的最优树。

从 snapshot 续算时，从保存的树和配置的 seed 开始新的退火过程。CSV 记录每个温度的 `start`、`temperature_end` 和 `log_interval_s` 控制的周期采样，每次运行最后的 `best` 行对应该次返回的树。额外的 `.annealing.tsv` 按运行编号记录初始及最优 cost、尝试数、合法 proposal 数、接受数、上坡接受数、最优步数、搜索用时和 time-to-best。按时间停止时，同一 seed 也可能执行不同数量的更新。默认参数只是运行示例，尚未作为正式 benchmark 参数调优。

### 不连通网络

开启 `connected_nodes_only l 1`（默认）时，四个程序复用同一个 Agent，分别优化各连通分量。输入须为 **component-separated contraction tree（分量分离的缩并树）**：每个分量对应完整子树，内部全为连通缩并，外积仅位于顶部。不符合时在搜索前报错。窗口大小不超过当前分量的 working-frontier tensor 数。

`connected_nodes_only l 0` 保留整树搜索，不按分量分配，也不强制整理顶部。LO/NLO 须设置 `exact_connected l 0`，SA 须设置 `sa_connected l 0`，forest 须设置 `forest_connected l 0`；冲突配置直接报错。

初始搜索快照之前，先按输出张量元素数（含 dangling indices）从小到大整理顶部，分量内部不动；搜索期间顶部固定。size 为 3 到 16 的分量直接做一次覆盖整个分量、randomness 为 0 的 exact 更新，不进入 LO、NLO、SA 或 Forest 迭代；更大的分量保留所选算法。exact 之后先修复分量及祖先的 cost 缓存，再记录结果。`TIMER::BudgetTimer` 按 `rho/K + (1-rho)*size_i^2/sum(size_j^2)` 分配 `time_limit_s`，其中 `rho=component_floor_fraction` 默认为 0.1。这里 size 是分量的 working-frontier tensor 数，不是输出元素数；size 为 1 或 2 时无需搜索、不分预算。各 timer 在对应分量开始时计时。原有步数上限仍生效，步数为 0 或预算已耗尽时不做更新，时间到期不打断正在进行的 exact solve。`.components.tsv` 记录所选方法、分配时间和实际耗时；CSV 增加 `component`，cost 仍为整树 cost，elapsed 从本次 run 开始累计。

开启 root 筛选时，NLO 的接受判断和 SA 的 `log10(cost)` 能量采用所选 root 在当前窗口内最大的连通祖先的累计 cost；在整树 view 中，这就是该分量的 cost，包含冻结预处理。关闭筛选时采用当前整树窗口的 cost。日志、最终结果和 restart 比较始终采用整树 cost；NLO 的 `before_acceptance_cost_log10`、`proposed_acceptance_cost_log10` 另记录局部 trial 的接受目标。加载本身保留输入顺序，交叉合并分量的树可以在关闭筛选后优化。Slicing 会使连通性缓存失效，继续筛选搜索前可能需要重新建立分量分离的树。保持 optimizer 默认的 `connected=true` 可维持分量内部连通缩并；若使用不受限的 optimizer 引入内部外积，下一次结构检查会拒绝该树。

### 共用 Restart 策略

四个程序都支持 `restarts`，它不属于某个 optimizer。它表示**额外的完整搜索次数**：`restarts i 0` 跑一次，`restarts i 2` 跑三次。只初始化一次，每次 restart 恢复同一棵输入树，保留预处理和 slicing，并继续使用同一 seeded RNG 的后续随机数，不重新设种子。不重新运行 builder，也不从上次结果继续。最终导出各次完整搜索返回结果中 cost 最低的一棵，相等时保留先得到的结果。

每次 restart 都从同一棵已整理顶部的树开始，重复所有分量搜索。步数上限和 SA 降温配置对各分量独立生效；`time_limit_s` 是每次 restart 的总分配时间。LO 和 NLO 中 0 表示不限制时间，SA 和 Forest 则要求正的时间预算。`.restarts.tsv` 记录整树初始、最终及最优 cost 和单次、累计用时，不含初始化。最终导出最好的完整 run，不一定是最后一次。

### Forest Reconfiguration

`nestopt/reference_optimizer/` 提供 `LocalOptimizer`、`NestedOptimizer`、`AnnealingOptimizer` 和 `ForestOptimizer<Optimizer>`。每个 optimizer 自带 `stop.max_steps`、`stop.time_limit_s`，每次调用重新计步、计时；两者均设置时先到者停止。Forest 将每次子 optimizer 调用视为原子操作，不分配子时间片，也不改写子停止条件。

```cpp
#include "nestopt/reference_optimizer/forest.hpp"
#include "nestopt/reference_optimizer/local.hpp"

nestopt::LocalOptimizer local;
local.size = 6;
local.stop.max_steps = 100;
nestopt::ForestOptimizer forest(local);
forest.options.num_trees = 8;
forest.stop = {{}, 60.};
agent.optimize(window, forest, window.window_cost(), rand);
const auto& result = forest.result;
```

每个候选独立拥有 Tree、Agent、optimizer 状态和随机数流。Forest 按返回的树筛选，最后将 best 写回原窗口；`stop.max_steps` 计子调用次数，完整代数另行统计。子 optimizer 和 forest 都有独立的 `callbacks.output`、`callbacks.save` 及各自的 `*_interval_s`。回调收到进度、真实 Agent 和 `OptimizerIdentifier`：独立调用为空，forest 中为从 0 编号的 `{generation, tree}` 路径，嵌套 forest 追加一层。回调不应捕获固定的输入树指针，也不应修改树。详见[接口参考](docs/reference.zh-CN.md#通用串行-forest)。

```sh
./build-profile/forest.out examples/forest.option
```

`forest.out` 在 `source/run_forest.cpp` 中构造普通 `LocalOptimizer`，再传给 `ForestOptimizer`。所有候选统一使用 `RandomRootChooser`、`RandomExpander` 和固定的 `randomness=0.01`。不使用窗口缓存或 root 重新激活，也不按候选切换策略。库中的 Local 仍支持在构造时传入其他 chooser/expander，例如 `LocalOptimizer local(FlopsRootChooser{}, BFSExpander{});`。按时间停止时，固定 seed 不保证最终步数相同。

| 参数 | 含义 | 默认值 |
| --- | --- | --- |
| `forest_num_trees` | 每代搜索的候选树数 | 8 |
| `forest_keep_fraction` | 保留 `max(1, floor(num_trees * fraction))` 个父候选 | 0.5 |
| `forest_subtree_size` | 目标 effective-leaf 数 | 10 |
| `forest_subtree_maxiter` | 每个候选、每代最多执行的局部窗口更新次数 | 100 |
| `forest_connected` | 局部求解是否限制为连通缩并 | 1 |

新建任务默认 `preprocess=none`，支持 `new`、`load`、`resume` 及共用的 `restarts`。Forest 在子调用之间检查自己的时间上限；每个候选按 `forest_subtree_maxiter` 独立运行，也可因缓存耗尽提前返回。时间到后不再启动下一棵候选，不必凑满最后一代，已完成候选仍参与 best 比较。正在进行的子调用不被中断，因此实际用时可能超过设定上限。CLI 不接受 `forest_generations` 参数。

`.forest.tsv` 记录窗口更新次数、成功求解窗口数、完成的候选批次/代数、最优步数和 time-to-best。只有完整代计入完成代数；最后不完整代已完成的候选仍计入批次数。CSV 的 `step` 是本候选批次的更新次数，`total_steps` 是本次搜索的累计值。Best 和 time-to-best 按 forest 收到的候选返回状态统计。`run`、`generation`、`tree` 和 `parent_rank` 均从 0 编号。

种群组织参照 [Cotengra 的 Forest reconfiguration](https://cotengra.readthedocs.io/en/latest/trees.html#subtree-reconfiguration)，已核对本地固定的 0.8.3 源码。这是自己的 C++ 实现，不是调用 Cotengra。现在按时间停止，不预设种群代数；种群代数与程序共用的 `restarts` 是不同概念。候选内部现在直接使用随机 LO，与 Cotengra 的 subtree reconfiguration 不同；还包括 C++ exact kernel、RNG 和串行执行等实现差异。优化目标是 FLOPs。默认参数仅为可运行示例；调优及与官方实现的性能、算法一致性对照另行进行。

### Cotengra 原规则对照

已有 LO、NLO、SA 和 Forest-LO 仍在 `reference_optimizer/`。只有新增的 Cotengra 对照实现放在 `comparison_optimizer/`：`CotengraSubtreeOptimizer`、`CotengraForestOptimizer` 和 `CotengraAnnealingOptimizer`。它们按 Cotengra 0.8.3 的 FLOP 搜索规则移植为 C++，不是调用官方 Python/Rust 程序。

```sh
./build-profile/cotengra.out examples/cotengra_forest.option
./build-profile/cotengra.out examples/cotengra_sa.option
```

使用 `algorithm a forest` 或 `algorithm a sa`。Forest 恢复加权选根、窗口缓存、命中后排除该根、实际 exact 求解后恢复全部候选、每棵候选随机抽取策略，以及固定代数。SA 使用 BFS sweep、局部两次 contraction 的 log2-FLOP 能量和几何降温，返回最后状态。已有 Forest-LO 和 SA 的搜索策略不变。

两个示例都不预处理，按指定次数结束（`time_limit_s=0`）。配对对比时使用 `mode a load`，读取同一份 `tree_input`。`.comparison.tsv` 分别记录初始、返回及历史最好 cost、time-to-best、搜索时间和工作量；`.tree` 保存算法返回状态，`.best.tree` 另存历史最好树。Forest 示例设 `secondary_weight=0`，只比较 FLOPs；默认值 `0.001` 对应 Cotengra 的 size/write 次要评分。支持范围和具体差异见[库文档](docs/reference.zh-CN.md#cotengra-原规则对照优化器)。

2026-11-04 已修正核验发现的 SSA 缓存和 greedy 候选差异。Subtree 缓存改用逻辑 SSA 节点 ID：复制树继承 ID，重建中间节点分配新 ID。Greedy 按 cotengrust 0.2.1 的规则建立初始逐 bond 候选，后续只为不同邻居添加候选，并在搜索中忽略维度为 1 的 bond。重新核验涵盖缓存失效、greedy 抽样、SA 的 move/能量/降温和 Forest 种群选择。这是按官方规则移植的本地实现，不保证相同 seed 的路径一致，也不能代替官方包的速度测量；具体范围见参考文档。

五个 CLI 入口统一通过 `run_common.hpp` 的 `seed_seq` 初始化 RNG，避免连续用户 seed 导致第一次抽样相关。Seed 编号和 optimizer 接口不变，但旧 seed 对应的轨迹会改变；历史实验结果保留不覆盖。配对比较应加载同一份保存的初始树，不能仅依靠相同 seed 编号。

### 参数配置

每行格式为 `name type value`。类型 `a` 表示字符串，`i` 表示整数，`d` 表示 double，`l` 表示布尔值（`0` 或 `1`）。注释以 `#` 开头。路径相对于运行程序时的目录。

例如：

```text
mode                 a new
tensor_file          a tn/peps12_12.txt
output_prefix        a output/my_run
seed                 i 4
size_0               i 16
step_0               i 10000
randomness           d 0.01
exact_connected      l 1
preprocess           a aggressive
```

通用参数：

| 参数 | 含义 | 默认值 |
| --- | --- | --- |
| `mode` | `new`：新建树；`load`：读取缩并顺序；`resume`：从完整树快照继续 | `new` |
| `tensor_file` | `new` 和 `load` 使用的网络文件 | `tn/peps12_12.txt` |
| `tree_input` | `load` 使用的缩并顺序文件 | `result.tree` |
| `snapshot_input` | `resume` 使用的完整树文件 | `result.snapshot` |
| `output_prefix` | 输出文件共用的前缀 | `result` |
| `seed` | 随机种子 | 4 |
| `restarts` | 从同一初始树重新开始的额外完整搜索次数 | 0 |
| `builder` | 初始树使用 `random`、`greedy` 或 `rcc` builder | `random` |
| `build_trials` | 初始树构建次数，保留 cost 最低的一棵 | 1 |
| `greedy_costmod` | Greedy 对被移除张量大小的相对权重，必须为有限正数 | 1 |
| `greedy_temperature` | Greedy 的 Gumbel 扰动强度，0 表示确定性构建 | 0 |
| `max_cluster_size` | RCC 的 cluster 生长上限，后续合并单节点可能超过它 | 4 |
| `cluster_beta` | RCC 扩展 cluster 时偏向强连接的程度 | 6 |
| `seed_beta` | RCC 起点选择偏向强连接的程度，0 表示均匀采样 | 0.5 |
| `singleton_merge_beta` | RCC 合并单节点 cluster 时偏向强连接的程度 | 100 |
| `size_0` | 精确优化的窗口大小，至少为 3 | 单层为 16；两层为 6 |
| `step_0` | 单层优化步数，或两层优化每次 trial 的内层步数 | 单层为 10000；两层为 25000 |
| `randomness` | 精确求解器使用的随机量 | 0.01 |
| `exact_connected` | 精确求解器是否要求连通缩并 | 1 |
| `connected_nodes_only` | 要求分量分离的树，先整理顶部，再分别优化分量；0 使用不受限的整树搜索 | 1 |
| `preprocess` | 新建任务使用的预处理模式：`none`、`bounded` 或 `aggressive` | LO/NLO 为 `aggressive`；SA/Forest 为 `none` |
| `time_limit_s` | 每次 restart 的总优化时间分配，单位秒；SA 和 Forest 要求正值，LO/NLO 中 0 表示不限制时间 | 0 |
| `component_floor_fraction` | 在待优化分量间均分的保底时间比例，其余按 size 平方分配 | 0.1 |

`none` 保持输入网络不变。`aggressive` 是原有的 tensor-size reduction heuristic。`bounded` 只处理恰有两个不同 tensor 邻居的 tensor。设它到目标方向和另一方向的 bond dimension 乘积分别为 $p$ 和 $q$，dangling legs 的维度乘积为 $o$，则只在 $q o \le p$ 时执行该步，数值判断保留很小的浮点容差。在 dense-FLOP 模型下，每个固定 contraction 对全局最优总 cost 造成的可能劣化不超过该步本身的 cost；它不保证保留无约束的全局最优树。

例如，设置 `builder a rcc`、`build_trials i 8`，会先预处理一次，再从相同的预处理结果生成 8 棵初始树，保留 cost 最低的一棵。四个 RCC 参数只在 `builder=rcc` 时使用。这些选项只控制 `mode=new` 的初始建树，不影响 `load`、`resume`，也不改变两层程序内部的随机重建和 `optimizer_trial`。五个程序共用的参数读取、校验、建树和加载、restart 策略、结果文件输出集中在 [run_common.hpp](source/run_common.hpp)；专有参数、优化循环和曲线格式仍留在各自的 `.cpp` 中。`size_0`、`step_0`、`randomness` 和 `exact_connected` 只适用于 LO/NLO；SA 使用上面所选的降温模式，Forest 使用自己的局部求解配置。

`builder a greedy` 使用 [Cotengra Greedy 的评分约定](https://cotengra.readthedocs.io/en/latest/autoapi/cotengra/pathfinders/path_basic/index.html)：`s = S_AB / greedy_costmod - greedy_costmod * (S_A + S_B)`，其中 `S` 是包含自由脚在内的张量元素数。温度为 0 时选评分最低的相邻张量对；正温度时使用 `sign(s) * ln(abs(s)) - greedy_temperature * Gumbel`，其中 `s=0` 的确定性项定义为 0。每个候选保留自己的扰动，直到任一端点被合并，不是在每一步对所有候选重新做 softmax 采样。按 cotengrust 0.2.1 的规则，平行 bond 分别产生初始候选；新张量产生后，每个不同邻居只加入一个候选。维度为 1 的 bond 不连接搜索分量，但源网络和 cost 计算保留原状。各分量的输出按大小从小到大合并。builder 内部不进行通用预处理，官方基线应设 `simplify=False`。

两个 Greedy 参数在各次 `build_trials` 中保持固定，不自动调参。正温度会生成不同候选树；零温度重复构建会得到相同的树。这是评分规则的本地实现，不保证与 Cotengra 相同 seed 得到相同路径。只建树、保存结果而不继续优化：

```sh
./build-profile/one_level.out examples/greedy.option
```

使用 random-greedy 时，可设置 `greedy_temperature d 0.5`，例如配合 `build_trials i 8`。这里只是用法示例，不是调优后的推荐参数。

额外参数：

| 参数 | 适用程序 | 含义 | 默认值 |
| --- | --- | --- | --- |
| `log_interval_s` | 单层、SA 及 Forest | 曲线周期采样的间隔，单位秒 | 0.1 |
| `size_1` | 两层 | 外层窗口大小，不小于 `size_0` | 100 |
| `step_1` | 两层 | 外层步数 | 1000 |
| `optimizer_trial` | 两层 | 每个外层窗口最多尝试几次 | 5 |
| `accept_randomness` | 两层 | 外层 linear accept 使用的随机量 | 0.01 |

单层程序先记录初始状态，之后在每个 `log_interval_s` 周期内第一次完成优化步骤时输出，最后一步始终输出，错过的周期不补发。单层程序在每步结束后检查时间上限，两层程序在完整的外层步骤结束后检查，因此最多要等当前更新完成才会停止。精确求解的计算量随窗口大小迅速增长，增大 `size_0` 可能显著增加用时。

### 输出和续算

每次运行输出以下文件，SA 另有 `.annealing.tsv`，Forest 另有 `.forest.tsv`，内容见上文：

| 文件 | 内容 |
| --- | --- |
| `<output_prefix>.tree` | 最终缩并顺序及被 slice 的 bond |
| `<output_prefix>.snapshot` | 完整树和网络状态，包括预处理分组和 slicing 记录 |
| `<output_prefix>.csv` | 优化曲线和用时；cost 和张量大小均以 log10 输出 |
| `<output_prefix>.option` | 实际使用的参数，包括补上的默认值 |
| `<output_prefix>.preprocess.tsv` | 预处理 contraction 数、预处理总 cost、最终 cost 及二者比值的 log10 |
| `<output_prefix>.restarts.tsv` | 每次完整搜索的 cost、用时及选中的最好结果编号 |

需要保留之前的结果时，请使用不同的输出前缀。

从快照继续优化，设置 `mode a resume` 和 `snapshot_input`，不需要再提供网络文件。从缩并顺序文件加载，设置 `mode a load`、`tensor_file` 和 `tree_input`。缩并顺序文件不保存预处理分组。

完成对应的新建任务后，可以直接运行续算示例：

```sh
./build-profile/one_level.out examples/one_level_resume.option
./build-profile/two_level.out examples/two_level_resume.option
```

加载缩并顺序的示例见 [one_level_load.option](examples/one_level_load.option) 和 [two_level_load.option](examples/two_level_load.option)。

续算时，步数表示额外执行的步数，CSV 从第 0 步重新记录，随机数生成器从配置的 seed 开始。快照不保存随机数生成器状态，加载时必须使用与保存时相同的内部 cost domain。

## 在 C++ 中使用

将仓库作为 CMake 子目录加入，并链接 header-only target：

```cmake
set(NESTOPT_BUILD_EXAMPLES OFF CACHE BOOL "")
set(NESTOPT_BUILD_TESTS OFF CACHE BOOL "")
add_subdirectory(path/to/nestopt nestopt-build)

add_executable(my_app main.cpp)
target_link_libraries(my_app PRIVATE nestopt::core)
```

主要对象：

- `TensorNetwork`：bond 维度和各张量包含的 bond ID。
- `Tree`：网络、缩并树和 slicing 记录。
- `TreeWindow`：一个 root、作为窗口 leaves 的一组后代节点，以及窗口内部节点。
- `Agent`：构建和修改 Tree，在窗口上执行优化器。

下面是构造并导出初始缩并树的最小示例：

```cpp
#include "nestopt/agent.hpp"
#include "nestopt/builders/random.hpp"
#include "nestopt/preprocess/preprocess.hpp"
#include <iostream>
#include <random>

namespace ct = nestopt;

int main() {
    ct::TensorNetwork network;
    network.bond_dimensions = {2, 3, 4};
    network.node_indices = {{0}, {0, 1}, {1, 2}, {2}};

    ct::Tree tree(network);
    ct::Agent agent;
    std::default_random_engine rand(4);
    agent.work_on(tree);
    agent.build_tree(ct::NonPreprocess{}, ct::RandomBuilder{}, rand);

    std::cout << tree.compact_tree();
}
```

`agent.build_tree(preprocessor, builder, rand, build_trials)` 的最后一个参数可省略，默认为 1。多次构建只执行一次预处理，共用原始及预处理后的子树，只保留获胜候选的新内部节点；cost 相同时保留较早的一棵。任意 trial 失败后，Tree 保持未建树状态，保留已经完成的预处理，可以重试。

完整的优化循环见 [run_one_level.cpp](source/run_one_level.cpp) 和 [run_two_level.cpp](source/run_two_level.cpp)。自定义优化器通过 `agent.optimize(window, optimizer, cost, rand)` 运行，也可以通过同一个 Agent 选择和优化子窗口。

在整树上筛选连通 window root 时使用：

```cpp
#include "nestopt/component_search.hpp"

agent.work_on(tree);
agent.set_connected_nodes_only(true);
auto window = tree.preprocessed_window();
ct::prepare_connected_search(agent, window, rand);
agent.optimize(window, optimizer, window.window_cost(), rand);
```

optimizer 通过 `Agent::choose_sub_window` 选 root，或在自己的 sampler 中检查 `agent.window_root_allowed(root)`；SA 检查 `upper`。程序通过 `tree.component_windows()` 和 `work_on(tree, component_root)` 分别搜索各分量，使用分配到的 timer。

加载使用 `Tree<>::read(input)` 或 `tree.load_tree(compact)`，之后通过 `work_on(tree)` 绑定；`Agent::load_tree` 已移除。Snapshot 读取保留原缓存，优化前调用 `tree.fix_cost()` 修复累计 cost 和最大张量大小。

底层操作有意把部分数据维护留给调用者。特别是，exact 和 ordered 的写回不会自动修复累计缩并代价、最大张量大小的缓存或祖先节点。读取或保存这些量之前，外层优化器需要修复相关缓存。`Agent` 不拥有 Tree，窗口和备份也不能在 Tree 销毁后继续使用。完整约定见 [API 参考](docs/reference.zh-CN.md)。

## 网络和树的格式

网络输入是 bond 维度和各张量包含的 bond ID，不是张量元素。节点与 bond 的 ID 都从 0 开始。每个 bond 可以只属于一个张量（悬空指标），或连接两个不同张量（缩并指标）；不支持连接三个及以上张量的超边。网络至少包含一个张量。

网络文件以 `linear scale` 或 `log scale` 开头，分别表示整数维度和 log10 维度，后面是维度及节点 indices。完整格式和数据样例见[张量网络](tn/README.zh-CN.md)。

导出的 `CompactTree` 包含一个有序的 pair 列表。`(a, b)` 表示把张量 b 缩并进 a，结果继续使用 ID a。N 个原始张量对应 N-1 个 pair。可选的 slicing 记录包含被 slice 的 bond 原始 ID 和 log10 维度。`.tree` 文件保存这个表示；`.snapshot` 保存可保留预处理分组并继续优化的完整状态。

`agent.tree_cost()` 读取所选 LINEAR/LOG domain 下的 cost 缓存。`agent.tree_memory()` 读取最大张量大小的缓存，返回实际元素数，不是字节数或同时存活张量的总内存。Slice 后，tree cost 指单个 slice 的代价，全部 slice 的总工作量还需要乘上被 slice 的 bond 维度乘积。

## 许可证

本库及随库附带的 `net`、`utilities` 源码使用 GNU General Public License 第 3 版或任何后续版本（`GPL-3.0-or-later`）。完整条款见 [LICENSE](LICENSE)。
