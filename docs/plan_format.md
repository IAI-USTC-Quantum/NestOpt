# nestopt-plan JSON format

[English](plan_format.md) | [简体中文](plan_format.zh-CN.md)

`nestopt-plan [--input-mode on_demand|resident] [--batch-layout outermost|strided] NETWORK INPUT.tree [OUTPUT.json]` describes how to execute a fixed contraction tree. **The file starts with information about the entire plan and ends with one ordered list, `steps`.** Execute those instructions from first to last. Each instruction names its tensor operands and supplies its own parameters. For a sliced tree, repeat the same instructions for each assignment of the sliced indices.

## A complete example

The [three-matrix network](../examples/matrix_chain.txt) has inputs 0, 1, and 2: matrices A (2×3), B (3×4), and C (4×5). This unsliced `chain.tree` contracts B with A first, then contracts the result with C:

```text
2
1 0
2 1
0
```

From the repository root, run `./build-profile/nestopt-plan examples/matrix_chain.txt chain.tree`. The complete output is:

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

## Before the steps

| Field | How to read it |
| --- | --- |
| `schema`, `packing_policy` | `fixed-tree-gemm-v3` for ordinary (non-hyperedge) networks, or `fixed-tree-gemm-v4` for networks containing closed hyperedges or open output hyperedges. `free-copy-nodes` means that a physical permutation copy is scheduled independently of the product that needs it. |
| `input_mode` | `on_demand` (default): load the required input slices when used. `resident`: keep all original inputs in memory throughout. There is only one instruction list, for the chosen mode. |
| `batch_layout` | Present in `fixed-tree-gemm-v4` only. `outermost` (default): require batch axes to be outermost for zero-copy views (`(B,F,K)` or `(B,K,F)`). `strided`: also allow strided-batch zero-copy views (`(F,B,K)` or `(K,B,F)`), copying only when batch axes are innermost with both `m > 1` and `k > 1`. |
| `dimensions[e]` | Integer dimension of network index e, even when the network file uses log scale. |
| `raw_legs[t]`, `raw_shapes[t]` | Network index IDs and corresponding axis lengths of original row-major input t. B has index IDs `[1,2]` and shape `[3,4]`. Tensor values are not stored in the plan. |
| `leaf_axes[t]`, `output_axes` | Network index order of input t after fixing the sliced indices, and of the result of **one assignment**, respectively. |
| `slice_bonds`, `sectors` | Indices to fix, and the number of distinct assignments: the product of their dimensions, or 1 for an unsliced tree. |
| `sum_slice_bonds`, `output_slice_bonds` | Sum over assignments of sliced internal indices. Different values of sliced open indices select different output blocks; do not sum those blocks. |
| `multiplications` | Scalar multiplications **across all assignments**: sum `m×k×n` (or `b×m×k×n` in `v4`) over the `contract` instructions and multiply by `sectors`. |
| `copied_elements_per_slice` | Elements physically copied by `permute` instructions with `copy: true` **in one assignment**. |
| `peak_elements` | Maximum simultaneously live elements **in one assignment** under the selected input mode, including explicit permutation copies. Multiply by bytes per element to obtain bytes. Backend workspace and buffers for combining results across assignments are not included. |

These counts are exact JSON integers. Use an integer-preserving parser for large plans.

## Executing the steps

| `op` | Parameters | What to do |
| --- | --- | --- |
| `load` | `tensor` | Access this input, fixing the current assignment's sliced indices. Its remaining axes are `leaf_axes[tensor]`. In resident mode take a view of the existing input. |
| `permute` | `tensor`, `order`, `copy` | Reorder the tensor's **current axis positions**, not its network index IDs. For example, `[2,0,1]` takes old axes 2, 0, and 1 in that order. With `copy: false`, take a view; with `copy: true`, materialize a contiguous row-major copy in this order. Use the same tensor ID for the result. |
| `contract` | `left`, `right`, `out`, (`b` in `v4`), `m`, `k`, `n`, `out_shape` | Use the **already prepared** left and right operands as `m×k` and `k×n` matrices (`b×m×k` and `b×k×n` batched matrices in `v4`). Multiply them and reshape the result in row-major order to `out_shape` under the new tensor ID `out`. Do not permute either input again. An empty output shape `[]` denotes a scalar. |

With N inputs the input IDs are 0 through N−1, and product IDs start at N. A physical copy replaces the previous working representation under the same ID; a product consumes both operands. Release their working storage when no longer used. The `resident` mode still retains the original inputs. The last remaining tensor is the result; for a single input the only instruction is `load`.

In the full example, the first two instructions load B and A; the next two transpose them as views. The first product computes (4×3) × (3×2), so tensor 3 holds the transpose of AB. Finally, C is loaded, transposed, and multiplied by tensor 3. The result has shape 5×2 and network index order `[3,0]`; transpose it to obtain ABC in the conventional 2×5 order. The header reports 24 + 40 = 64 multiplications, no permutation copies, and a peak of 38 elements. Running the same tree with `--input-mode resident` gives a peak of 56.

### When a permutation needs a copy

For two inputs with index IDs `[0,1,2]` and `[0,2,3]` and dimensions `[2,3,5,7]`, the on-demand `steps` list is:

```json
[
  {"op":"load","tensor":0},
  {"op":"permute","tensor":0,"order":[1,0,2],"copy":true},
  {"op":"load","tensor":1},
  {"op":"contract","left":0,"right":1,"out":2,"m":3,"k":10,"n":7,"out_shape":[3,7]}
]
```

The second instruction copies the 30 elements of tensor 0 into the order `[1,0,2]`, before tensor 1 is loaded. The final product uses that copy directly. A strided slice can also require a copy even if the axis order is unchanged; follow the `copy` flag.

## Combining sliced results

For the same three-matrix chain as in the full example, slice internal index 1 (dimension 3) and output index 0 (dimension 2). These header fields change to:

```json
{
  "slice_bonds": [1,0],
  "sum_slice_bonds": [1],
  "output_slice_bonds": [0],
  "sectors": 6,
  "output_axes": [3]
}
```

Each assignment returns five values along index 3. For a fixed value of index 0, add the three vectors from index 1 element by element to obtain one row of ABC. The other value of index 0 gives the other row.
