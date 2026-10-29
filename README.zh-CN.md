# NestOpt

[English](README.md) | [简体中文](README.zh-CN.md)

**张量网络缩并树的嵌套优化器。**

NestOpt 是用于寻找和优化张量网络缩并顺序的 C++23 库。输入网络的连接关系和 bond 维度，构造缩并树，再搜索缩并代价更低的顺序。

本库负责规划缩并顺序，不保存张量元素，也不执行实际的张量数值缩并。

## 主要功能

- 随机、路径、精确、随机聚类粗粒化和递归划分等初始树 builder。
- 小窗口的精确优化，以及给定叶子顺序的排序优化。
- 可自由组合的窗口选择、重建、备份和恢复，用于局部优化和嵌套优化。
- 预处理、bond slicing、缩并代价与张量大小估计。
- 导出缩并顺序，保存和加载完整树以继续优化。

仓库提供可直接运行的单层、两层优化程序，以及 PEPS、Sycamore 和祖冲之网络样例。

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
| `builder` | 初始树使用 `random` 或 `rcc` builder | `random` |
| `build_trials` | 初始树构建次数，保留 cost 最低的一棵 | 1 |
| `max_cluster_size` | RCC 的 cluster 生长上限，后续合并单节点可能超过它 | 4 |
| `cluster_beta` | RCC 扩展 cluster 时偏向强连接的程度 | 6 |
| `seed_beta` | RCC 起点选择偏向强连接的程度，0 表示均匀采样 | 0.5 |
| `singleton_merge_beta` | RCC 合并单节点 cluster 时偏向强连接的程度 | 100 |
| `size_0` | 精确优化的窗口大小，至少为 3 | 单层为 16；两层为 6 |
| `step_0` | 单层优化步数，或两层优化每次 trial 的内层步数 | 单层为 10000；两层为 25000 |
| `randomness` | 精确求解器使用的随机量 | 0.01 |
| `exact_connected` | 精确求解器是否要求连通缩并 | 1 |
| `preprocess` | 新建任务使用的预处理模式：`none`、`bounded` 或 `aggressive` | `aggressive` |
| `time_limit_s` | 优化时间上限，单位秒；0 表示不限制时间 | 0 |

`none` 保持输入网络不变。`aggressive` 是原有的 tensor-size reduction heuristic。`bounded` 只处理恰有两个不同 tensor 邻居的 tensor。设它到目标方向和另一方向的 bond dimension 乘积分别为 $p$ 和 $q$，dangling legs 的维度乘积为 $o$，则只在 $q o \le p$ 时执行该步，数值判断保留很小的浮点容差。在 dense-FLOP 模型下，每个固定 contraction 对全局最优总 cost 造成的可能劣化不超过该步本身的 cost；它不保证保留无约束的全局最优树。

例如，设置 `builder a rcc`、`build_trials i 8`，会先预处理一次，再从相同的预处理结果生成 8 棵初始树，保留 cost 最低的一棵。四个 RCC 参数只在 `builder=rcc` 时使用。这些选项只控制 `mode=new` 的初始建树，不影响 `load`、`resume`，也不改变两层程序内部的随机重建和 `optimizer_trial`。两个程序共用的参数读取、校验、建树和加载、结果文件输出集中在 [run_common.hpp](source/run_common.hpp)；专有参数、优化循环和曲线格式仍留在各自的 `.cpp` 中。

额外参数：

| 参数 | 适用程序 | 含义 | 默认值 |
| --- | --- | --- | --- |
| `log_interval_s` | 单层 | 下降曲线的记录间隔，单位秒 | 0.1 |
| `size_1` | 两层 | 外层窗口大小，不小于 `size_0` | 100 |
| `step_1` | 两层 | 外层步数 | 1000 |
| `optimizer_trial` | 两层 | 每个外层窗口最多尝试几次 | 5 |
| `accept_randomness` | 两层 | 外层 linear accept 使用的随机量 | 0.01 |

单层程序先记录初始状态，之后在每个 `log_interval_s` 周期内第一次完成优化步骤时输出，最后一步始终输出，错过的周期不补发。单层程序在每步结束后检查时间上限，两层程序在完整的外层步骤结束后检查，因此最多要等当前更新完成才会停止。精确求解的计算量随窗口大小迅速增长，增大 `size_0` 可能显著增加用时。

### 输出和续算

每次运行输出五个文件：

| 文件 | 内容 |
| --- | --- |
| `<output_prefix>.tree` | 最终缩并顺序及被 slice 的 bond |
| `<output_prefix>.snapshot` | 完整树和网络状态，包括预处理分组和 slicing 记录 |
| `<output_prefix>.csv` | 优化曲线和用时；cost 和张量大小均以 log10 输出 |
| `<output_prefix>.option` | 实际使用的参数，包括补上的默认值 |
| `<output_prefix>.preprocess.tsv` | 预处理 contraction 数、预处理总 cost、最终 cost 及二者比值的 log10 |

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

    std::cout << agent.compact_tree();
}
```

`agent.build_tree(preprocessor, builder, rand, build_trials)` 的最后一个参数可省略，默认为 1。多次构建只执行一次预处理，共用原始及预处理后的子树，只保留获胜候选的新内部节点；cost 相同时保留较早的一棵。任意 trial 失败后，Tree 保持未建树状态，保留已经完成的预处理，可以重试。

完整的优化循环见 [run_one_level.cpp](source/run_one_level.cpp) 和 [run_two_level.cpp](source/run_two_level.cpp)。自定义优化器通过 `agent.optimize(window, optimizer, cost, rand)` 运行，也可以通过同一个 Agent 选择和优化子窗口。

主要优化窗口通常用 `tree.preprocessed_window()` 获取。`tree.global_window()` 则以原始 tensors 为 leaves。没有预处理时，两者范围相同。

底层操作有意把部分数据维护留给调用者。特别是，exact 和 ordered 的写回不会自动修复累计缩并代价、最大张量大小的缓存或祖先节点。读取或保存这些量之前，外层优化器需要修复相关缓存。`Agent` 不拥有 Tree，窗口和备份也不能在 Tree 销毁后继续使用。完整约定见 [API 参考](docs/reference.zh-CN.md)。

## 网络和树的格式

网络输入是 bond 维度和各张量包含的 bond ID，不是张量元素。节点与 bond 的 ID 都从 0 开始。每个 bond 可以只属于一个张量（悬空指标），或连接两个不同张量（缩并指标）；不支持连接三个及以上张量的超边。网络至少包含一个张量。

网络文件以 `linear scale` 或 `log scale` 开头，分别表示整数维度和 log10 维度，后面是维度及节点 indices。完整格式和数据样例见[张量网络](tn/README.zh-CN.md)。

导出的 `CompactTree` 包含一个有序的 pair 列表。`(a, b)` 表示把张量 b 缩并进 a，结果继续使用 ID a。N 个原始张量对应 N-1 个 pair。可选的 slicing 记录包含被 slice 的 bond 原始 ID 和 log10 维度。`.tree` 文件保存这个表示；`.snapshot` 保存可保留预处理分组并继续优化的完整状态。

`agent.tree_cost()` 读取所选 LINEAR/LOG domain 下的 cost 缓存。`agent.tree_memory()` 读取最大张量大小的缓存，返回实际元素数，不是字节数或同时存活张量的总内存。Slice 后，tree cost 指单个 slice 的代价，全部 slice 的总工作量还需要乘上被 slice 的 bond 维度乘积。

## 许可证

本库及随库附带的 `net`、`utilities` 源码使用 GNU General Public License 第 3 版或任何后续版本（`GPL-3.0-or-later`）。完整条款见 [LICENSE](LICENSE)。
