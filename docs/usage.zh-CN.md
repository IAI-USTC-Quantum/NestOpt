# NestOpt 使用手册

[English](usage.md) | [简体中文](usage.zh-CN.md) | [快速开始](../README.zh-CN.md)

以下命令从仓库根目录运行。`nestopt` 寻找缩并树；`nestopt-slice` 对已有树切边并重新优化；`nestopt-plan` 把选定的树转换成可执行的缩并计划。

## 构建与安装

以下命令构建并安装这三个工具，不需要构建实验程序：

```sh
cmake --preset profile
cmake --build --preset profile --target nestopt nestopt-slice nestopt-plan
cmake --install build-profile --prefix "$HOME/.local"
"$HOME/.local/bin/nestopt" --help
```

把 `$HOME/.local/bin` 加入 `PATH` 后，就可以在任意目录运行 `nestopt`。要运行本手册后面的各个优化程序及测试，在仓库中另行构建：

```sh
cmake --build --preset profile -j2
ctest --preset profile
```

## 输入和结果

命令格式为 `nestopt NETWORK SECONDS [SEED [OUTPUT.tree]]`，默认种子为 1。省略输出路径时，缩并顺序写到标准输出；统计信息始终写到标准错误。`solver.out` 是同一程序的旧名称，仍随示例构建。

```sh
./build-profile/nestopt examples/matrix_chain.txt 1 1 chain.tree
```

这个[网络](../examples/matrix_chain.txt)由形状为 2×3、3×4、4×5 的三个矩阵组成。先乘前两个矩阵，再乘第三个，需要 `2×3×4 + 2×4×5 = 64` 次标量乘法，因此终端会报告 `final_log10_F` 约为 1.80618。树文件以缩并次数开头，每一对 `(a,b)` 表示把当前张量 `a` 和 `b` 缩并，结果沿用编号 `a`；末尾的 `0` 表示没有切边。

## 切边与缩并计划

接着上例生成的 `chain.tree` 运行：

```sh
./build-profile/nestopt-slice examples/matrix_chain.txt chain.tree 2 cuts -refine 2
./build-profile/nestopt-plan examples/matrix_chain.txt cuts/chain_slice02.tree chain.plan.json
```

`nestopt-slice NETWORK INPUT.tree MAX_CUTS OUTPUT_DIR` 按总切边数各保存一棵树，输出目录须为新目录或空目录。上例生成 `chain_slice00.tree`、`chain_slice01.tree` 和 `chain_slice02.tree`。每次贪心选一条边，切边后用 NLO(100,6) 优化，保存搜到的最好树，再用它选下一条边。默认每个可搜索的连通分量做 600 次 NLO 候选尝试，每次候选内部做 25,000 步 LO(6)；可用 `--attempts` 和 `--inner-steps` 调整。

要从已切过边的树继续，传入**原始网络**和这棵树。起始切边数从树内的切边列表读取，不看文件名。例如，从三切的 `peps_slice03.tree` 出发，指定 `MAX_CUTS=5`，新目录会有 `peps_slice03.tree`、`peps_slice03_slice04.tree` 和 `peps_slice03_slice05.tree`。每个新档的编号都接在本次输入树的主文件名后。顺切时保留原有的三条切边；若开启 `-refine`，后续调整可以替换它们，但不改变每档的切边数。

加 `-refine` 时，**先做完整个顺切序列**，然后才调整。每一轮，各档先独立优化：固定切边数，依次撤销一条切边，按总缩并代价给替代边排序，取前十个用 LO(12) 初筛，再对优胜树做 NLO。只有改善才替换，直到一遍扫描没有改善。随后，各档用调整后的树增切或少切一条，再做 NLO，向相邻档提供候选。同一档只保留**总代价**（每个子任务的代价乘以子任务数）最低的树。这一轮得到的各档最好树成为下一轮的起点。默认两轮，`-refine 3` 做三轮。只有找到更好结果才替换对应文件，不另存顺切版或历轮副本。LO 初筛默认 10,000 步，可用 `--screen-steps` 修改；`--seed` 设置随机种子，默认为 1。

`nestopt-plan [--input-mode on_demand|resident] [--batch-layout outermost|strided] NETWORK INPUT.tree [OUTPUT.json]` 不改变缩并树和切边集合，只决定各步的指标排列、（批量）矩阵乘法的左右操作数，以及各次乘法和必要拷贝的执行顺序。它只生成一套调度，默认写入标准输出，也可指定一个新的 JSON 文件；规划时不生成张量数据，不执行缩并。普通二元边网络输出 `fixed-tree-gemm-v3`，含超边或开放输出超边的网络输出带 `b` 与 `--batch-layout`（默认 `outermost`，可选 `strided`）的 `fixed-tree-gemm-v4`。完整例子和逐字段说明见[执行计划格式](plan_format.zh-CN.md)。

- `raw_legs`、`raw_shapes` 和 `dimensions` 描述原始行主序输入。在输入张量上固定 `slice_bonds` 的一组取值，余下的指标按 `leaf_axes` 排列。全部 `sectors` 个子任务共用这一份计划。内部切边（`sum_slice_bonds`）的不同取值需要求和，开放切边（`output_slice_bonds`）的不同取值对应输出张量的不同块。
- 按需载入输入切片时用 `--input-mode on_demand`（默认）；全部原始输入常驻内存时用 `--input-mode resident`。文件头报告所选模式、总乘法次数、单个子任务的拷贝元素数和峰值元素数。峰值计入显式重排拷贝，不计后端额外工作区和合并子任务结果的缓冲区。
- 最后的 `steps` 按实际执行顺序排列。`load` 载入输入；`permute` 指定张量、轴排列以及是否需要拷贝；`contract` 用已经准备好的操作数按指定矩阵尺寸相乘，把结果写到新的张量编号。

## 求解器的时间分配

预算至少 1 秒，包含 bounded 预处理、一次随机 Greedy 建树和搜索。约化后不足 20 个张量时直接精确搜索；
如预算耗尽则返回已有树并标记 `exact=time_limit`。其余情况先在当前树上跑 1,000 次恒温 `T=1` 旋转测速，再从测速末态降温。
SA-fast 最多使用剩余时间的一半，降温步数不超过 `round(n^3/5)`，没有四分之一档下限；末尾在 `T=0.05` 最多跑 10,000 步并取 best。
剩余时间给 LO/NLO。整树 SA 结束后，含 240–359 个张量的约化连通分量直接用 200 窗口。含 360–479 或至少 480 个张量的分量先用 NLO(100,SA+6)，分别最多跑 5、10 秒；还有时间就从已找到的最好树继续，分别切换到 300、400 窗口。
在 NLO(100,SA+6) 中，每棵候选树先做 50,000 步 `T=1` 预热与 50,000 步 `1→0.05` 降温，再跑 2,000 步 LO(6) 并按每 2,000 步检查一次窗口 `log10(F)` 降幅，不足 `0.01` 即停（上限 48,000 步）。
对目标大小为 `N = 200/300/400` 的三档大窗口，每棵候选树先在 `T=1` 做 `5000*N` 次旋转尝试，再用同样的尝试数降温至 `T=0.05`；随后跑 8,000 步 LO(6) 并按每 2,000 步检查 `log10(F)` 降幅，不足 `0.01` 即停（上限 48,000 步）；若窗口当前 `log10(F)` 距外层接受上限在 `+1.0` 以内，再按每 1,000 步跑 LO(8) 至降幅不足 `0.01`（上限 24,000 步）。各档参数及 C++ 接口见 [solver.hpp](../include/nestopt/solver.hpp)。程序在 stderr 报告 SA 步数及每段优化的候选尝试数、耗时和最好 cost，不自动重启。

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

随附配置使用 NLO(100,6)：目标外层窗口大小为 100，总共尝试 1000 个候选；每次尝试做 25000 步内层 LO(6)，每个外层窗口最多尝试 5 次。候选无论接受还是拒绝都算一步，步数用尽时可以在一个窗口的重试过程中结束。

```sh
./build-profile/two_level.out examples/two_level.option
```

两个程序新建任务时默认使用 unbounded 预处理，并优化预处理后的窗口，保留已经固定的缩并。load 和 resume 配置采用相同的优化参数；加载缩并顺序不恢复预处理分组，完整快照续算则保留分组。这些配置用于实际优化，不是短流程检查。只想快速检查时，可以减少步数或设置 `time_limit_s`。

### 乘法数与读写量的联合优化试验

`transfer.out` 从给定的连通缩并树开始跑 LO 或 NLO。对每次缩并 `A,B -> C`，
分数为乘法数加 `alpha * (3*size(A) + 3*size(B) + size(C))`，其中大小按元素数计。
这是假定两个输入都复制一次的估计，并非 GPU 上的实测读写量。输出树按这个分数
取历史最好，包含起点；设 `alpha=0` 即为纯乘法数对照。随后两个参数是 seed 和秒数。

```sh
./build-profile/transfer.out network.txt start.tree lo.tree 152.78 1 100 lo 16
./build-profile/transfer.out network.txt start.tree nlo.tree 152.78 1 100 nlo 100 6 25000
./build-profile/transfer.out network.txt nlo.tree continued.tree 152.78 1 100 nlo-sa 200 10 1000000 4000
```

第三条命令在每个候选窗口内先做 100 万次恒温 `T=1` 的旋转，SA 按局部乘法数接受，再从其末态做 4000 步 LO(10)。LO 和外层 NLO 都使用联合目标。

### 模拟退火

`simulated_annealing.out` 均匀选择树上的 internal edge，再均匀选择一个 child 与 sibling 交换，构成三子树 NNI proposal，并使用 Metropolis 接受规则。完整 rotation window 的 root 是父节点 `upper`，按下文的统一规则筛选。`sa_connected=1` 时，重排前后的两个局部缩并都必须有公共 index；不合法的尝试直接计为拒绝，不重新抽样。树中其他位置可以保留不参与优化的外积。

```sh
./build-profile/simulated_annealing.out examples/simulated_annealing.option
```

单次 rotation 是直接调用的局部函数；`reference_optimizer/annealing.hpp` 的 `AnnealingOptimizer` 统一负责一个温度段，配置初温、末温及每次尝试的降温倍率 `cooling_factor`。初末温相等就是恒温运行。程序 `source/run_simulated_annealing.cpp` 用三次调用拼成高温预热、降温、末温保持，阶段之间沿用同一棵当前树和随机数流。

新建 SA 任务默认 `preprocess=none`，也可用 `mode=load` 或 `mode=resume` 从保存的树开始。

| 参数 | 含义 | 默认值 |
| --- | --- | --- |
| `sa_initial_temperature` | 第一次尝试的温度，单位与 log10 cost 的能量差相同 | 0.1 |
| `sa_final_temperature` | 末温下限，要求 `0 < final <= initial`，或初末温同时为 0 | 0.0001 |
| `sa_total_steps` | 一次 run 的总旋转尝试数，包括不合法和被拒绝的尝试 | 100000 |
| `sa_warmup_steps` | 在初温保持的尝试数，包含在总步数内 | 0 |
| `sa_hold_steps` | 降温后在末温继续运行的尝试数，包含在总步数内 | 0 |
| `sa_energy` | 接受概率按当前区域的总 FLOPs（`global`）或改变的两次缩并的 FLOPs 之和（`local`）计算，两者均取 log10 | global |
| `sa_return_state` | `best` 仅在末温保持阶段跟踪并恢复最好树；`terminal` 不跟踪或备份 best，返回末态 | best |
| `sa_output` | 是否输出进度 | 1 |
| `log_interval_steps` | 正值表示在各阶段内每 N 次尝试采样，另记录阶段端点 | 100000 |
| `sa_save_interval_s` | 按时间覆盖保存当前 `.checkpoint.tree`；0 关闭周期保存 | 0 |
| `sa_save_phase_trees` | 降温前后保存 `.warm.tree`、`.cool.tree`，末温段完成后保存 `.hold.tree`、`.terminal.tree`，均为恢复 best 前的当前树 | 1 |
| `time_limit_s` | 可选的时间上限，单位秒；0 表示按步数跑完 | 0 |
| `sa_connected` | 新形成的两个局部缩并是否都要求有公共 index | 1 |

降温步数为 `sa_total_steps - sa_warmup_steps - sa_hold_steps`。没有预热时，降温段包含初末温两个端点，只有一次尝试时用初温；有预热时，降温段从初温往下降一档开始。第三段保持末温继续运行，步数为 0 的阶段跳过。时间上限可提前终止任一阶段，但不改变温程。各阶段分别在需要 SA 的分量间按大小平方加权并保底；直接做 exact 或无需优化的分量不占旋转步数。高温和降温阶段不跟踪、不恢复 best。选择 `best` 时，仅从末温段入口开始跟踪 best，并在末温段结束后恢复；若末温段没有运行，返回当前树，结果标为 `terminal`。局域能量模式下，不跟踪 best 的阶段只在输出、保存或返回时修复累计 cost 缓存。阶段文件保存当前树；预热步数为 0 时，`.warm.tree` 保存降温前的输入树。

从 snapshot 续算会从保存的树开始新一轮退火。二进制 `.bin` 记录初态、周期采样、阶段端点及最终选取的 `best` 或 `terminal`，每条采样立即刷新。尝试数用 uint32，当前 log10 cost、weight、累计时间及温度用 float32，并保留阶段、事件及 proposal/acceptance 标记，不重复记录 best。读取器跨分量累加得到 `total_steps`，见[格式与读取工具](output_format.md)。`.annealing.tsv` 保留全精度初始、最优和最终 cost、旋转统计、最优步数、搜索用时、time-to-best 及返回策略；未跟踪的 best cost 写为 `nan`。输出和保存独立控制，关闭进度不关闭最终结果文件。默认参数是运行示例，不代表 benchmark 已调优。

### 不连通网络

开启 `require_connected_output l 1`（默认）时，四个程序先将输入整理成 **component-separated contraction tree（分量分离的缩并树）**，再复用同一个 Agent，分别优化各连通分量。整理会消除分量内部的外积，使每个分量对应完整的连通缩并子树；无法消除的跨分量外积只保留在顶部。过程确定、不消耗优化器随机数。窗口大小不超过当前分量的 working-frontier tensor 数。

`require_connected_output l 0` 保留整树搜索，不按分量分配，也不强制修复输出。各优化器的 `connected` 选项只与当前 window 标签核对，不再与这个输出开关绑定：连通优化器要求 true 标签，不受限优化器可以留下 false 标签。开启输出要求时，最外层调用返回前修复当前窗口；嵌套调用中途允许出现外积。

记录初始 cost 和搜索快照之前，按输出张量元素数（含 dangling indices）整理顶部：每次合并当前最小的两个，将结果重新放回排序。已经分量分离的树，其分量内部不动；搜索期间顶部固定。size 为 3 到 16 的分量直接做一次覆盖整个分量、randomness 为 0 的 exact 更新，不进入 LO、NLO、SA 或 Forest 迭代；更大的分量保留所选算法。exact 之后先修复分量及祖先的 cost 缓存，再记录结果。`TIMER::BudgetTimer` 按 `rho/K + (1-rho)*size_i^2/sum(size_j^2)` 分配 `time_limit_s`，其中 `rho=component_floor_fraction` 默认为 0.1。这里 size 是分量的 working-frontier tensor 数，不是输出元素数；size 为 1 或 2 时无需搜索、不分预算。各 timer 在对应分量开始时计时。原有步数上限仍生效，步数为 0 或预算已耗尽时不做更新，时间到期不打断正在进行的 exact solve。`.components.tsv` 记录所选方法、分配时间和实际耗时；CSV 增加 `component`，cost 仍为整树 cost，elapsed 从本次 run 开始累计。

开启 root 筛选时，NLO 的接受判断和 SA 的 `log10(cost)` 能量采用所选 root 在当前窗口内最大的连通祖先的累计 cost；在整树 view 中，这就是该分量的 cost，包含冻结预处理。关闭筛选时采用当前整树窗口的 cost。日志、最终结果和 restart 比较始终采用整树 cost；NLO 的 `before_acceptance_cost_log10`、`proposed_acceptance_cost_log10` 另记录局部 trial 的接受目标。库的加载操作本身保留输入顺序，程序随后调用 `prepare_connected_search`，从 snapshot 续算时也一样。库调用者在 slicing 改变分量后也应重新整理。冻结 frontier 子树不会被展开；若外积藏在其内部，会明确报错。保持 optimizer 默认的 `connected=true` 可维持搜索期间分量内部的连通缩并。

### 共用 Restart 策略

四个程序都支持 `restarts`，它不属于某个 optimizer。它表示**额外的完整搜索次数**：`restarts i 0` 跑一次，`restarts i 2` 跑三次。只初始化一次，每次 restart 恢复同一棵输入树，保留预处理和 slicing，并继续使用同一 seeded RNG 的后续随机数，不重新设种子。不重新运行 builder，也不从上次结果继续。最终导出各次完整搜索返回结果中 cost 最低的一棵，相等时保留先得到的结果。

每次 restart 都从同一棵已整理顶部的树开始，重复所有分量搜索。各次 restart 分别计步、计时；`time_limit_s` 是每次 restart 的总分配时间。LO、NLO 和 SA 中 0 表示不限制时间；Forest 要求正的时间预算。`.restarts.tsv` 记录整树初始、最终及最优 cost 和单次、累计用时，不含初始化。最终导出最好的完整 run，不一定是最后一次。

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

每个候选独立拥有 Tree、Agent、optimizer 状态和随机数流。Forest 按返回的树筛选，最后将 best 写回原窗口；`stop.max_steps` 计子调用次数，完整代数另行统计。子 optimizer 和 forest 都有独立的 `callbacks.output`、`callbacks.save` 及各自的 `*_interval_s`。回调收到进度、真实 Agent 和 `OptimizerIdentifier`：独立调用为空，forest 中为从 0 编号的 `{generation, tree}` 路径，嵌套 forest 追加一层。回调不应捕获固定的输入树指针，也不应修改树。详见[接口参考](reference.zh-CN.md#通用串行-forest)。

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

两个示例都不预处理，按指定次数结束（`time_limit_s=0`）。配对对比时使用 `mode a load`，读取同一份 `tree_input`。`.comparison.tsv` 分别记录初始、返回及历史最好 cost、time-to-best、搜索时间和工作量；`.tree` 保存算法返回状态，`.best.tree` 另存历史最好树。Forest 示例设 `secondary_weight=0`，只比较 FLOPs；默认值 `0.001` 对应 Cotengra 的 size/write 次要评分。支持范围和具体差异见[库文档](reference.zh-CN.md#cotengra-原规则对照优化器)。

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
preprocess           a unbounded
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
| `require_connected_output` | 要求分量分离的树，先整理顶部，再分别优化分量；0 使用不受限的整树搜索 | 1 |
| `preprocess` | 新建任务使用的预处理模式：`none`、`bounded` 或 `unbounded` | LO/NLO 为 `unbounded`；SA/Forest 为 `none` |
| `time_limit_s` | 每次 restart 的总优化时间分配，单位秒；Forest 要求正值；LO、NLO 和 SA 中 0 表示不限制时间 | 0 |
| `component_floor_fraction` | 在待优化分量间均分的保底时间比例，其余按 size 平方分配 | 0.1 |

`none` 保持输入网络不变。`unbounded` 是原有的 tensor-size reduction heuristic。`bounded` 处理有一个或两个不同 tensor 邻居的 tensor。设它到目标方向和另一方向的 bond dimension 乘积分别为 $p$ 和 $q$，dangling legs 的维度乘积为 $o$，则只在 $q o \le p$ 时执行该步，数值判断保留很小的浮点容差。只有一个邻居时取 $q=1$，条件为 $o\le p$，因此包含没有 dangling leg 的初态张量；只有维度为 1 的 bond 不算连通吸收。在 dense-FLOP 模型下，每个固定 contraction 对全局最优总 cost 造成的可能劣化不超过该步本身的 cost；它不保证保留无约束的全局最优树。

例如，设置 `builder a rcc`、`build_trials i 8`，会先预处理一次，再从相同的预处理结果生成 8 棵初始树，保留 cost 最低的一棵。四个 RCC 参数只在 `builder=rcc` 时使用。这些选项只控制 `mode=new` 的初始建树，不影响 `load`、`resume`，也不改变两层程序内部的随机重建和 `optimizer_trial`。五个程序共用的参数读取、校验、建树和加载、restart 策略、结果文件输出集中在 [run_common.hpp](../source/run_common.hpp)；专有参数、优化循环和曲线格式仍留在各自的 `.cpp` 中。`size_0`、`step_0`、`randomness` 和 `exact_connected` 只适用于 LO/NLO；SA 按上面给出的总旋转尝试数降温，Forest 使用自己的局部求解配置。

`builder a greedy` 使用 [Cotengra Greedy 的评分约定](https://cotengra.readthedocs.io/en/latest/autoapi/cotengra/pathfinders/path_basic/index.html)：`s = S_AB / greedy_costmod - greedy_costmod * (S_A + S_B)`，其中 `S` 是包含自由脚在内的张量元素数。温度为 0 时选评分最低的相邻张量对；正温度时使用 `sign(s) * ln(abs(s)) - greedy_temperature * Gumbel`，其中 `s=0` 的确定性项定义为 0。每个候选保留自己的扰动，直到任一端点被合并，不是在每一步对所有候选重新做 softmax 采样。按 cotengrust 0.2.1 的规则，平行 bond 分别产生初始候选；新张量产生后，每个不同邻居只加入一个候选。维度为 1 的 bond 不连接搜索分量，但源网络和 cost 计算保留原状。各分量的输出按大小从小到大合并。builder 内部不进行通用预处理，官方基线应设 `simplify=False`。

两个 Greedy 参数在各次 `build_trials` 中保持固定，不自动调参。正温度会生成不同候选树；零温度重复构建会得到相同的树。这是评分规则的本地实现，不保证与 Cotengra 相同 seed 得到相同路径。只建树、保存结果而不继续优化：

```sh
./build-profile/one_level.out examples/greedy.option
```

使用 random-greedy 时，可设置 `greedy_temperature d 0.5`，例如配合 `build_trials i 8`。这里只是用法示例，不是调优后的推荐参数。

额外参数：

| 参数 | 适用程序 | 含义 | 默认值 |
| --- | --- | --- | --- |
| `log_interval_s` | LO、NLO、SA 及 Forest | 曲线记录的最短时间间隔，单位秒 | LO/NLO 为 0，其余为 0.1 |
| `log_interval_steps` | LO 和 NLO | 每 N 次候选尝试采样；best 仍在每次更新时跟踪 | 1 |
| `size_1` | 两层 | 外层窗口大小，不小于 `size_0` | 100 |
| `step_1` | 两层 | 候选尝试总次数，包括被拒绝的候选 | 1000 |
| `optimizer_trial` | 两层 | 每个外层窗口最多尝试几次 | 5 |
| `accept_randomness` | 两层 | 外层 linear accept 使用的随机量 | 0.01 |

LO 和 NLO 默认记录每次候选尝试，包括拒绝的候选；开启间隔采样时也始终记录初始和最终状态。二进制记录显式保存尝试数、当前 cost、weight、累计时间及是否接受；NLO 额外保存窗口号，以及接受前的 cost（接受时）或候选 cost（拒绝时）。逐步记录不含 best 字段，独立的 `.best.tsv` 只保留最新的双精度 best 数值、遇到它的 `best_attempt` 和时间，不额外保存树。读取工具和采样设置见[二进制格式说明](output_format.md)。NLO 在每个候选开始前检查步数和时间上限，不中断已经开始的内层优化，因此时间上限最多超出一个正在计算的候选。精确求解的计算量随窗口大小迅速增长，增大 `size_0` 可能显著增加用时。

### 输出和续算

每次运行输出以下文件，SA 另有 `.annealing.tsv`，Forest 另有 `.forest.tsv`，内容见上文：

| 文件 | 内容 |
| --- | --- |
| `<output_prefix>.tree` | 最终缩并顺序及被 slice 的 bond |
| `<output_prefix>.snapshot` | 完整树和网络状态，包括预处理分组和 slicing 记录 |
| `<output_prefix>.bin` | LO/NLO/SA 二进制轨迹：显式尝试数，float32 的 log10 cost、weight 和时间；SA 另存温度和阶段 |
| `<output_prefix>.best.tsv` | LO/NLO 最新 best 数值及遇到它的尝试数、时间 |
| `<output_prefix>.csv` | 其余程序的优化曲线和用时；cost 和张量大小均以 log10 输出 |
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

加载缩并顺序的示例见 [one_level_load.option](../examples/one_level_load.option) 和 [two_level_load.option](../examples/two_level_load.option)。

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

完整的优化循环见 [run_one_level.cpp](../source/run_one_level.cpp) 和 [run_two_level.cpp](../source/run_two_level.cpp)。自定义优化器通过 `agent.optimize(window, optimizer, cost, rand)` 运行，也可以通过同一个 Agent 选择和优化子窗口。

在整树上筛选连通 window root 时使用：

```cpp
#include "nestopt/component_search.hpp"

agent.work_on(tree);
agent.set_require_connected_output(true);
auto window = tree.preprocessed_window();
ct::prepare_connected_search(agent, window, rand);
agent.optimize(window, optimizer, window.window_cost(), rand);
```

`window.connected` 表示其不透明 frontier 之上的每次缩并都连通。子窗口保守继承父标签，返回时只能劣化直接父窗口；修复只改善当前窗口。候选 root 按大小选取，不再逐节点缓存或筛选连通性。程序通过 `tree.component_windows()` 和 `work_on(tree, component_root)` 分别搜索各分量，使用分配到的 timer。

加载使用 `Tree<>::read(input)` 或 `tree.load_tree(compact)`，之后通过 `work_on(tree)` 绑定；`Agent::load_tree` 已移除。Snapshot 读取保留原缓存，优化前调用 `tree.fix_cost()` 修复累计 cost 和最大张量大小。

底层操作有意把部分数据维护留给调用者。特别是，exact 和 ordered 的写回不会自动修复累计缩并代价、最大张量大小的缓存或祖先节点。读取或保存这些量之前，外层优化器需要修复相关缓存。`Agent` 不拥有 Tree，窗口和备份也不能在 Tree 销毁后继续使用。完整约定见 [API 参考](reference.zh-CN.md)。

## 网络和树的格式

网络输入是 bond 维度和各张量包含的 bond ID，不是张量元素。节点与 bond 的 ID 都从 0 开始。每个 bond 可以只属于一个张量（悬空指标），或连接两个不同张量（缩并指标）；不支持连接三个及以上张量的超边。网络至少包含一个张量。

网络文件以 `linear scale` 或 `log scale` 开头，分别表示整数维度和 log10 维度，后面是维度及节点 indices。完整格式和数据样例见[张量网络](../tn/README.zh-CN.md)。

导出的 `.tree` 是纯文本文件，按执行顺序记录缩并步骤（`CompactTree`）。从上到下依次读取：

1. 首行是缩并次数。若原网络有 `N` 个输入张量，就有 `N-1` 次缩并。
2. 接下来 `N-1` 行，每行是两个仍在使用的张量编号 `a b`。原始张量按网络文件中的顺序从 0 编号。缩并 `a` 和 `b` 后，结果继续使用编号 `a`，编号 `b` 不再使用，其他编号也不变。
3. 随后一行是切边数，不切边时为 `0`。每条切边再占一行，依次给出它在原网络中的编号和其维数的常用对数。

以[三个矩阵相乘](../examples/matrix_chain.txt)为例，NestOpt 输出：

```text
2
1 0
2 1
0
```

第一对编号让张量 1 和 0 缩并，结果仍叫 1。因此第二对编号让张量 2 与上一步的结果缩并。最后的 `0` 表示没有切边。要保留预处理分组并继续优化，请使用完整的 `.snapshot` 存档，而非导出的 `.tree`。

`agent.tree_cost()` 读取所选 LINEAR/LOG domain 下的 cost 缓存。`agent.tree_memory()` 读取最大张量大小的缓存，返回实际元素数，不是字节数或同时存活张量的总内存。Slice 后，tree cost 指单个 slice 的代价，全部 slice 的总工作量还需要乘上被 slice 的 bond 维度乘积。
