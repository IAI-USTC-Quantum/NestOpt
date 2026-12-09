# nestopt-plan 的 JSON 格式

[English](plan_format.md) | [简体中文](plan_format.zh-CN.md)

`nestopt-plan [--input-mode on_demand|resident] [--batch-layout outermost|strided] NETWORK INPUT.tree [OUTPUT.json]` 给出一棵缩并树的执行计划。**文件前半部分说明整个计划的输入、输出和代价，最后的 `steps` 是唯一的执行列表。** 从第一步读到最后一步即可，每条指令都写明自己的操作数和参数。切边时，对每组切边取值执行同一份 `steps`。

## 一个完整例子

[三个矩阵相乘的网络](../examples/matrix_chain.txt)有三个输入：张量 0 是矩阵 A（2×3），张量 1 是 B（3×4），张量 2 是 C（4×5）。下面这棵未切边的 `chain.tree` 先缩并 B 和 A，再与 C 缩并：

```text
2
1 0
2 1
0
```

从仓库根目录运行 `./build-profile/nestopt-plan examples/matrix_chain.txt chain.tree`，完整输出如下：

```json
{
  "schema": "fixed-tree-gemm-v3",
  "packing_policy": "free-copy-nodes",
  "input_mode": "on_demand",
  "dimensions": [2,3,4,5],
  "raw_legs": [[0,1],[1,2],[2,3]],
  "raw_shapes": [[2,3],[3,4],[4,5]],
  "leaf_axes": [[0,1],[1,2],[2,3]],
  "slice_bonds": [],
  "sum_slice_bonds": [],
  "output_slice_bonds": [],
  "sectors": 1,
  "output_axes": [3,0],
  "multiplications": 64,
  "copied_elements_per_slice": 0,
  "peak_elements": 38,
  "steps": [
    {"op":"load","tensor":1},
    {"op":"load","tensor":0},
    {"op":"permute","tensor":1,"order":[1,0],"copy":false},
    {"op":"permute","tensor":0,"order":[1,0],"copy":false},
    {"op":"contract","left":1,"right":0,"out":3,"m":4,"k":3,"n":2,"out_shape":[4,2]},
    {"op":"load","tensor":2},
    {"op":"permute","tensor":2,"order":[1,0],"copy":false},
    {"op":"contract","left":2,"right":3,"out":4,"m":5,"k":4,"n":2,"out_shape":[5,2]}
  ]
}
```

## 步骤之前的信息

| 字段 | 含义 |
| --- | --- |
| `schema`、`packing_policy` | 普通二元边网络为 `fixed-tree-gemm-v3`；含闭合超边或开放输出超边的网络为 `fixed-tree-gemm-v4`。`free-copy-nodes` 表示需要搬数据的重排与使用它的乘法独立调度。 |
| `input_mode` | `on_demand`（默认）表示用到时才载入所需的输入切片；`resident` 表示全部原始输入始终常驻内存。文件中只有所选模式的一套步骤。 |
| `batch_layout` | 仅在 `fixed-tree-gemm-v4` 中出现。`outermost`（默认）要求 batch 轴在最外层（`(B,F,K)` 或 `(B,K,F)`）才视作零拷贝视图；`strided` 额外允许跨 batch 交错视图（`(F,B,K)` 或 `(K,B,F)`），仅在 `m > 1` 且 `k > 1` 且 batch 轴位于最内层时拷贝。 |
| `dimensions[e]` | 网络指标 e 的维数，即使网络文件采用对数表示，这里也是实际的整数维数。 |
| `raw_legs[t]`、`raw_shapes[t]` | 原始行主序输入张量 t 的指标编号及对应的轴长度。例如 B 的指标是 `[1,2]`，形状是 `[3,4]`。计划不保存张量数值。 |
| `leaf_axes[t]`、`output_axes` | 固定切边取值后，输入 t 剩余的指标顺序，以及**一个子任务**的输出指标顺序。 |
| `slice_bonds`、`sectors` | 要固定的指标及其取值组合数。组合数等于这些指标维数的乘积；不切边时为 1。 |
| `sum_slice_bonds`、`output_slice_bonds` | 对被切的内部指标的取值求和；被切的开放指标的不同取值对应不同的输出块，不相加。 |
| `multiplications` | **所有子任务**的标量乘法总数：对各个 `contract` 的 `m×k×n`（`v4` 中为 `b×m×k×n`）求和，再乘以 `sectors`。 |
| `copied_elements_per_slice` | **一个子任务**中，所有 `copy: true` 的 `permute` 指令实际拷贝的元素总数。 |
| `peak_elements` | 所选模式下**一个子任务**同时存活的最大元素数，包括显式重排拷贝，不包括后端额外工作区和合并子任务结果的缓冲区。乘以每元素字节数才是内存字节数。 |

这些计数是精确的 JSON 整数；读取大网络的计划时，不要转换为浮点数。

## 从第一步到最后一步

| `op` | 参数 | 要做的事 |
| --- | --- | --- |
| `load` | `tensor` | 取这个输入张量，固定本子任务的切边取值，剩余指标按 `leaf_axes[tensor]` 排列。常驻模式直接从已有的原始输入取视图。 |
| `permute` | `tensor`、`order`、`copy` | 按 `order` 重排张量。里面的数是**该张量当前的轴位置**，不是网络指标编号；例如 `[2,0,1]` 表示依次取原来的第 2、0、1 轴。`copy: false` 只改变视图；`copy: true` 按此顺序拷贝成行主序连续存储。结果沿用原张量编号。 |
| `contract` | `left`、`right`、`out`、（`v4` 含 `b`）、`m`、`k`、`n`、`out_shape` | 用**已经准备好**的左、右张量分别作为 `m×k` 和 `k×n` 矩阵（`v4` 中为 `b×m×k` 和 `b×k×n` 批量矩阵）相乘，不再重排。乘积按行主序变形为 `out_shape`，记作新张量 `out`。空形状 `[]` 表示标量。 |

若有 N 个输入，输入编号为 0 到 N−1，乘法结果从 N 开始编号。`permute` 拷贝完成后，新副本替代该编号原来的工作张量；`contract` 完成后，两个操作数的工作内存都可以释放。常驻模式下原始输入仍然保留。最后只剩一个张量，就是结果；如果原本就只有一个输入，列表中也就只有一步 `load`。

完整例子里，前两步载入 B、A，接下来两步把它们都转置为视图。第一次乘法计算 (4×3) × (3×2)，得到张量 3，即 (AB) 的转置。最后载入 C、取转置，再与张量 3 相乘。结果形状是 5×2，网络指标顺序为 `[3,0]`；若需要通常的 2×5 矩阵 ABC，把这两轴换回来即可。文件头给出的乘法次数是 24 + 40 = 64，重排拷贝量为 0，峰值为 38 个元素。同一棵树改用 `--input-mode resident`，峰值为 56 个元素。

### 重排需要实际拷贝时

设两个输入的指标分别为 `[0,1,2]` 和 `[0,2,3]`，网络指标维数依次为 `[2,3,5,7]`。按需载入模式的 `steps` 如下：

```json
[
  {"op":"load","tensor":0},
  {"op":"permute","tensor":0,"order":[1,0,2],"copy":true},
  {"op":"load","tensor":1},
  {"op":"contract","left":0,"right":1,"out":2,"m":3,"k":10,"n":7,"out_shape":[3,7]}
]
```

第二步就按 `[1,0,2]` 拷贝张量 0 的 30 个元素，之后才载入张量 1。最后一步直接用准备好的张量做乘法。切片后的数据若不连续，即使轴顺序不变也可能需要拷贝，因此应以 `copy` 字段为准。

## 如何合并切边结果

仍用上面的三矩阵链，同时切内部指标 1（维数 3）和输出指标 0（维数 2），相关的文件头字段变为：

```json
{
  "slice_bonds": [1,0],
  "sum_slice_bonds": [1],
  "output_slice_bonds": [0],
  "sectors": 6,
  "output_axes": [3]
}
```

每个子任务返回沿指标 3 排列的 5 个数。对指标 0 的一个固定取值，把指标 1 的三份结果逐元素相加，就得到 ABC 的一行；指标 0 的另一个取值给出另一行。
