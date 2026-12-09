# NestOpt Tensor Network Data

[English](README.md) | [简体中文](README.zh-CN.md)

This directory contains 38 tensor networks for testing contraction-order optimization. The files describe network connectivity and bond dimensions, not tensor entries.

## Available Networks

| Family | Filename | Lattice size (L) or circuit cycles (c) | Count |
| --- | --- | --- | --- |
| 3D PEPS (bond dimension 2) | `3dpeps<L>.txt` | L = 4, 6, 7, 8, 9, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30 | 16 |
| 2D PEPS (bond dimension 4) | `peps<L>_<L>.txt` | L = 12, 16, 20, 24, 28, 32, 36, 40, 44, 48 | 10 |
| Sycamore 53 | `sycamore53_<c>.txt` | c = 12, 16, 20, 24, 28, 32 | 6 |
| Zuchongzhi 83 | `zuchongzhi83_<c>.txt` | c = 12, 16, 20, 24, 28, 32 | 6 |

All bundled files use `log scale`, storing the log10 of each bond dimension. The library also supports the `linear scale` format described below. The input scale does not need to match the compile-time internal cost domain.

The six Sycamore networks exclude the disconnected `INIT_3` initializer for the disabled qubit and its index. This correction removes only the trivial factor 1; all other tensors and bond dimensions are unchanged. Compared with the earlier files, each network has one fewer tensor and bond. Tensor IDs after the removed initializer shift down by one; the remaining bond IDs do not change. Contraction trees saved for the earlier files must be remapped or rebuilt before use with these corrected networks.

## Running a Network

After the [Quick Start](../README.md#quick-start) build, pass the network directly to NestOpt:

```sh
./build-profile/nestopt tn/peps12_12.txt 5 > peps12.tree
```

Replace the filename with another network and `5` with the search budget in seconds. The [individual optimizers](../docs/usage.md) read the same network format through their `tensor_file` option.

## File Format

The file contains the following data, in order:

1. Scale: `linear scale` or `log scale`.
2. The number of bonds, followed by the dimension of each bond.
3. The number of tensors, followed by each tensor's indices: an index count followed by that many bond IDs.
4. Optional open output indices (for keeping bonds with degree $\ge 2$ open as output hyperedges): `outputs <count> <bond_id_0> ... <bond_id_{count-1}>`. Degree-1 dangling legs are always open automatically.

Bond and tensor IDs are assigned by their respective order in the file, starting at 0. Use one line per bond dimension and one line per tensor's indices for readability. The reader uses whitespace as the separator and does not require particular line breaks. Inline comments are not supported in network files.

| Scale | Stored value | Requirements |
| --- | --- | --- |
| `linear scale` | The actual bond dimension, for example 100 | A positive integer, read as `int` |
| `log scale` | The log10 of the bond dimension, for example 2 for dimension 100 | A finite, nonnegative value, read as `double` |

A complete example:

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

This network has 3 bonds with dimensions 4, 8, and 2, and 4 tensors:

- Tensor 0 has bonds 0 and 2.
- Tensor 1 has bonds 0 and 1.
- Tensor 2 has only bond 1.
- Tensor 3 has no indices and is a scalar tensor.

Bond 0 therefore connects tensors 0 and 1, bond 1 connects tensors 1 and 2, and bond 2 is a dangling index of tensor 0.

## Input Constraints

- A network must contain at least one tensor. Scalar tensors with no indices are allowed.
- Each bond must appear on at least one tensor. One occurrence denotes a dangling output index; two or more occurrences denote a standard bond or hyperedge (closed by default, or kept open in the final output if listed under `outputs`).
- A tensor cannot contain the same bond more than once, and `outputs` cannot contain duplicate bond IDs.
- Every bond ID must be within the declared bond count. A declared bond must be used by at least one tensor.
- Tensor size is not stored separately; it is the product of the dimensions of all its indices.

Tensor IDs in exported contraction orders and bond IDs in slicing records refer to the IDs in the input file.
