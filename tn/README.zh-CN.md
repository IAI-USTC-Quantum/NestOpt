# NestOpt 张量网络数据

[English](README.md) | [简体中文](README.zh-CN.md)

本目录提供 38 个用于测试缩并顺序优化的张量网络。文件只记录网络连接关系和 bond 维度，不包含张量元素。

## 数据列表

| 系列 | 文件名 | 格点边长 (L) 或线路周期数 (c) | 数量 |
| --- | --- | --- | --- |
| 3D PEPS（键维数 2） | `3dpeps<L>.txt` | L = 4、6、7、8、9、10、12、14、16、18、20、22、24、26、28、30 | 16 |
| 2D PEPS（键维数 4） | `peps<L>_<L>.txt` | L = 12、16、20、24、28、32、36、40、44、48 | 10 |
| Sycamore 53 | `sycamore53_<c>.txt` | c = 12、16、20、24、28、32 | 6 |
| Zuchongzhi 83 | `zuchongzhi83_<c>.txt` | c = 12、16、20、24、28、32 | 6 |

随附文件均使用 `log scale`，保存 bond 维度的 log10 值。库也支持下面介绍的 `linear scale` 格式；输入文件的 scale 不需要与编译时的内部 cost domain 相同。

六个 Sycamore 网络已去除 disabled qubit 对应的独立初态节点 `INIT_3` 及其指标。这项修正只去掉平凡因子 1，其余张量及 bond 维度不变。相比旧文件，每个网络的 tensor 和 bond 数量各减少一个；被删节点之后的 tensor ID 减一，其余 bond ID 不变。旧文件对应的缩并树需要重新映射或重新生成，不能直接用于修正后的网络。

## 运行一个网络

按[快速开始](../README.zh-CN.md#快速开始)编译后，直接把网络文件传给 NestOpt：

```sh
./build-profile/nestopt tn/peps12_12.txt 5 > peps12.tree
```

文件名可以替换成自己的网络，`5` 是搜索预算，单位为秒。[单独运行各优化器](../docs/usage.zh-CN.md)时，在配置文件中通过 `tensor_file` 指定相同格式的网络。

## 文件格式

文件按以下顺序记录数据：

1. Scale：`linear scale` 或 `log scale`。
2. Bond 数量，随后依次给出每个 bond 的维度。
3. Tensor 数量，随后依次给出每个 tensor 的 indices：先写数量，再写对应的 bond ID。
4. 可选的开放输出指标（用于将度数 $\ge 2$ 的超边保留在最终输出中）：`outputs <数量> <bond_id_0> ...`。出现一次的悬空指标始终自动保留为输出。

Bond 和 tensor 的 ID 分别由它们在文件中的顺序确定，均从 0 开始。建议每个 bond 的维度独占一行，每个 tensor 的 indices 独占一行；读取时以空白分隔，不要求固定换行位置。数据文件不支持行内注释。

| Scale | 存储的数值 | 要求 |
| --- | --- | --- |
| `linear scale` | 实际 bond 维度，例如 100 | 正整数，使用 `int` 读取 |
| `log scale` | Bond 维度的 log10，例如维度 100 存为 2 | 有限的非负数，使用 `double` 读取 |

下面是一个完整例子：

```text
linear scale
3
4
8
2
4
2 0 2
2 0 1
1 1
0
```

这个网络有 3 个 bond，维度分别为 4、8、2，以及 4 个 tensor：

- Tensor 0 包含 bond 0 和 bond 2。
- Tensor 1 包含 bond 0 和 bond 1。
- Tensor 2 只包含 bond 1。
- Tensor 3 没有 indices，是一个 scalar tensor。

因此，bond 0 连接 tensor 0 和 1，bond 1 连接 tensor 1 和 2，bond 2 是 tensor 0 的悬空指标。

## 输入约束

- 网络至少包含一个 tensor；允许没有 indices 的 scalar tensor。
- 每个 bond 必须出现在至少一个 tensor 上。出现一次表示悬空输出指标；出现两次及以上表示普通边或超边（默认在全部关联张量汇合时闭合求和；若列在 `outputs` 中则作为开放输出超边保留到最终输出）。
- 不允许同一个 tensor 重复包含同一个 bond，`outputs` 中也不允许重复 bond ID。
- 所有 bond ID 必须在声明的 bond 数量范围内，不允许声明后没有任何 tensor 使用的 bond。
- 不单独记录 tensor 大小；它由该 tensor 所有 indices 的维度乘积确定。

缩并顺序输出中的 tensor ID 和 slicing 记录中的 bond ID 都对应输入文件中的 ID。
