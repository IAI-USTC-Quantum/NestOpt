# NestOpt

[![版本 v1.3](docs/badges/version.svg)](https://github.com/IAI-USTC-Quantum/NestOpt/tree/v1.3) [![C++23](docs/badges/cpp.svg)](#快速开始) [![数据集：38 个张量网络](docs/badges/dataset.svg)](tn/README.zh-CN.md#数据列表) [![许可证：Apache-2.0](docs/badges/license.svg)](LICENSE)

[English](README.md) | [简体中文](README.zh-CN.md)

NestOpt 为张量网络寻找标量乘法次数更少的缩并顺序。其核心算法**嵌套局部优化（NLO）**从当前缩并树中随机选取一棵大子树，再按以下步骤优化它：

1. 为选中的子树随机重建缩并顺序。
2. 可选：对重建的子树做模拟退火（SA）。
3. 在较小的窗口内做局部优化（子树重构），改进这棵候选子树。

NLO 整体接受或拒绝候选树，因此一次更新就能替换一棵大子树，而不必精确求解整棵子树。

我们在四个张量网络上比较求解器的端到端表现。前两个是投影纠缠对态（PEPS）：24 × 24 的方格 PEPS，键维数为 4；10 × 10 × 10 的立方格 PEPS，键维数为 2。后两个来自量子线路：53 比特、16 个周期的 Sycamore 线路，以及 83 比特、32 个周期的祖冲之线路。

在每个网络上，我们给 NestOpt v1.0 和 v1.2、Cotengra HyperOptimizer（不加和加 SA）以及 TNCO 相同的单核搜索预算。每个点表示 96 次运行中，在预算内达到该面板目标代价的比例。20 组网络与预算组合中，NestOpt v1.2 有 19 组的命中次数高于 v1.0；仅在方格 PEPS 的 200 秒预算下两版持平，均为 95/96。

![四个网络上成功率随单核搜索预算的变化。绿色圆点为 NestOpt v1.0，蓝色加号为 NestOpt v1.2，另外四条曲线为 Cotengra 和 TNCO 的对照结果。](docs/figures/solver_success_rates.png)

## 快速开始

先克隆仓库并进入仓库根目录：

```sh
git clone https://github.com/IAI-USTC-Quantum/NestOpt.git
cd NestOpt
```

本节后续命令都在这个 `NestOpt/` 目录中运行。编译需要 CMake 3.22 或更新版本、Make 和支持 C++23 的编译器；C++ 依赖已随仓库提供。

```sh
cmake --preset profile
cmake --build --preset profile --target nestopt nestopt-slice nestopt-plan
./build-profile/nestopt tn/peps12_12.txt 5 > peps12.tree
```

这个例子给 NestOpt 5 秒，为随库提供的 12×12 方格 PEPS（键维数为 4）寻找缩并顺序。结果写入 `peps12.tree`（[树文件格式](docs/usage.zh-CN.md#网络和树的格式)）；终端中的 `final_log10_F` 是这个顺序所需标量乘法次数的常用对数。

要跑自己的网络，把 `tn/peps12_12.txt` 换成你的[网络文件](tn/README.zh-CN.md#文件格式)，把 `5` 换成时间预算（至少 1 秒）。要手算核对结果，可以用[三个矩阵相乘的例子](examples/matrix_chain.txt)。运行 `./build-profile/nestopt --help` 可查看如何指定随机种子和输出文件。

### 切边：`nestopt-slice`

当一次缩并需要的内存太大时，可以通过切边把它拆成较小的独立任务。以一条维数为 *d* 的内部边为例，把这个指标分别固定为它的 *d* 个取值，就得到 *d* 个可以并行计算的子任务。把它们的结果相加，就得到原来的缩并结果。

下面从 `peps12.tree` 出发，一次选一条边，切完一条就用 NLO 重新优化缩并树。切到两条时，`cuts/` 里会有切 0、1、2 条边各自的树。

```sh
./build-profile/nestopt-slice tn/peps12_12.txt peps12.tree 2 cuts --attempts 5 --inner-steps 100
```

### 生成缩并计划：`nestopt-plan`

缩并树指定哪些张量两两缩并。要实际计算，还要确定每一步如何排列指标、哪个张量放在矩阵乘法的左边或右边，以及按什么顺序做拷贝和乘法。这些操作及其执行顺序就是缩并计划。

`nestopt-plan` 读入原始网络和选好的树，写出一份 [JSON 执行计划](docs/plan_format.zh-CN.md)：先列网络信息与总代价，再按执行顺序列出 `load`、`permute`、`contract`。默认的 `--input-mode on_demand` 假设用到输入时才载入切片。下面假设所有原始输入都常驻内存，因此选 `resident`。所有子任务共用这一份计划；要为未切边的树生成计划，把树文件换成 `peps12.tree` 即可。

```sh
./build-profile/nestopt-plan --input-mode resident tn/peps12_12.txt cuts/peps12_slice02.tree peps12.plan.json
```

## NestOpt 如何选择搜索方法

NestOpt 先吸收满足约化条件的相邻张量，再根据剩余张量数选择搜索方法：

| 约化后的张量数 n | 搜索顺序 |
| --- | --- |
| n < 20 | 精确搜索缩并树 |
| 20 ≤ n < 60 | Greedy → SA-fast → LO(16) |
| 60 ≤ n < 120 | Greedy → SA-fast → NLO(50,6) |
| 120 ≤ n < 240 | Greedy → SA-fast → NLO(100,SA+6) |
| 240 ≤ n < 360 | Greedy → SA-fast → NLO(200,SA+6+8) |
| 360 ≤ n < 480 | Greedy → SA-fast → NLO(100,SA+6) → NLO(300,SA+6+8) |
| n ≥ 480 | Greedy → SA-fast → NLO(100,SA+6) → NLO(400,SA+6+8) |

Greedy 生成随机贪心初始树，SA-fast 是快速降温的模拟退火，LO 和 NLO 分别是局部优化和嵌套局部优化。例如，NLO(200,SA+6+8) 重建最多含 200 个张量的窗口，在窗口内先做 SA，再做收敛早停的 LO(6) 与按外层接受上限门控的 LO(8)。只有预算还有剩余时才会进入下一阶段。

## 文档

- [使用手册](docs/usage.zh-CN.md)：安装、单独运行各优化器、配置与续算。
- [切边与缩并计划](docs/usage.zh-CN.md#切边与缩并计划)：`nestopt-slice` 和 `nestopt-plan`。
- [算法说明](docs/algorithms.zh-CN.md)：建树、优化、预处理与切片。
- [C++ API](docs/reference.zh-CN.md) 和 [CMake 接入示例](docs/usage.zh-CN.md#在-c-中使用)。
- [网络文件格式与样例](tn/README.zh-CN.md)、[搜索轨迹格式](docs/output_format.md)。
