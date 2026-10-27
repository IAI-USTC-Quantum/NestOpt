# Net — C++ Header-Only Hypergraph / Tensor Network Library

**Net** is a C++23 header-only library for dynamic **Networks of EveryThing**. It was originally designed as a tensor network library and later evolved into a generic hypergraph manipulation framework: nodes and hyper-edges can carry arbitrary user-defined types, and the library provides a rich set of operations including contraction, absorption, splitting, mapping, and GraphViz visualization.

> **Language note:** Inline code comments and Doxygen documentation in headers are written in Chinese. This README is written in English.

---

## Table of Contents

- [Features](#features)
- [Requirements](#requirements)
- [Build & Install](#build--install)
- [Quick Start](#quick-start)
- [Core Concepts](#core-concepts)
- [API Overview](#api-overview)
- [Examples](#examples)
- [Traits & Customization](#traits--customization)
- [Serialization](#serialization)
- [Visualization](#visualization)
- [Testing](#testing)
- [Project Structure](#project-structure)
- [License](#license)

---

## Features

- **Header-only** — include `net/net.hpp` and go
- **Fully generic** — node values, edge values, node keys, and edge keys are all template parameters
- **Half-edge data model** — edges are represented by two `Ind` objects (one per endpoint) sharing an `Edge` container
- **Rich operations** — add/remove nodes & edges, rename, map, visit, absorb, contract, split, subnet, doubles
- **C++20 concepts** — callback signatures are validated at compile time with zero runtime overhead
- **Text & binary serialization** — `operator<<`/`operator>>` for text, `operator<`/`operator>` for binary
- **GraphViz DOT export** — `Network::gviz()` generates visualization-ready output
- **Iterator stability** — relies on `std::map` and `std::list` iterator stability

---

## Requirements

| Requirement | Version | Notes |
|------------|---------|-------|
| C++ compiler | C++23 | GCC 14+, Clang 17+, or Apple Clang 17+ |
| CMake | 3.20+ | Optional — `makefile` also provided |
| Sibling `utilities` library | — | Required. Expected at `../utilities` relative to this repo |
| Graphviz | — | Optional — only for rendering DOT output |

**Supported platforms:** macOS (primary), Linux. Windows should work with a compatible compiler.

---

## Build & Install

### Using CMake (recommended)

```bash
cd net

# Configure (specify g++-14 if you have it; otherwise omit the flag)
cmake -B build -DCMAKE_CXX_COMPILER=g++-14

# Build everything (library + tests + examples)
cmake --build build --parallel

# Run tests
ctest --test-dir build

# Run an example
./build/basic_network
```

> **Note:** CMake's internal compiler search list (`c++ → g++ → clang++`) does **not** include versioned names like `g++-14`. On macOS, `/usr/bin/c++` is Apple Clang, so CMake stops there. Explicitly set `-DCMAKE_CXX_COMPILER=g++-14` to use Homebrew GCC.

### Using the handwritten `makefile`

```bash
cd net

# Build the original demo
make run.out
./run.out

# Build the atomic test suite
make test.out
./test.out

# Clean
make clean
```

### Install (CMake only)

```bash
cmake --install build --prefix $HOME/.local
```

After installation, another project can use:

```cmake
find_package(net REQUIRED)
target_link_libraries(my_app net::net)
```

---

## Quick Start

```cpp
#include <net/net.hpp>
#include <iostream>
#include <string>

int main() {
    // A network with int node values, double edge values,
    // std::string node keys, and char edge keys.
    using MyNet = net::Network<int, double, std::string, char>;

    MyNet net;

    net.add("A", 10);
    net.add("B", 20);
    net.add_edge("A", "B", 'x', 'y', 1.5);

    std::cout << net << std::endl;

    if (net.consistency(std::cout)) {
        std::cout << "Network is consistent!" << std::endl;
    }

    return 0;
}
```

Compile:
```bash
cmake -B build -DCMAKE_CXX_COMPILER=g++-14
cmake --build build --parallel
./build/run.out
```

---

## Core Concepts

### Network topology

```
        A ---x---y--- B
         \         /
          z       u
           \     /
            \   /
             \ /
              C
```

- **Node** — a vertex with a `val` (payload) and a map of `Ind`s (half-edges)
- **Ind** (index / half-edge) — one end of an edge. Contains `val`, iterators to its `Edge` and parent `Node`
- **Edge** — a collection of 1 or 2 `Ind` iterators representing a hyper-edge. Inherits from `std::vector<IndItrType>`
- **Edges** — a `std::list<Edge>` owning all edges in the network
- **GiantNode** — a contracted node view used during network contraction. Stores **const iterators** to the original `Ind`s
- **group** — helper for incrementally contracting a subset of nodes

### Template signature

```cpp
template <
    typename NodeVal,
    typename EdgeVal,
    typename NodeKey = std::string,
    typename EdgeKey = std::string,
    typename Trait = default_traits<NodeVal, EdgeVal, NodeKey, EdgeKey>
>
class Network;
```

- `NodeVal` / `EdgeVal` — payload types attached to nodes / edges
- `NodeKey` / `EdgeKey` — key types for identifying nodes / edges
- `Trait` — customization point for serialization, comparison, and brief naming

---

## API Overview

### Construction & mutation

| Method | Description |
|--------|-------------|
| `add(key)` / `add(key, val)` / `add(key, val, edges)` | Add a node |
| `add_edge(k1, k2, ek1, ek2, ev)` | Connect two nodes with an edge |
| `add_ind(node, ek, ev)` | Add a dangling half-edge |
| `del(key)` | Delete a node and all its edges |
| `del_edge(node, ek)` | Delete the edge connected to a given half-edge |
| `del_ind(node, ek)` | Remove a dangling half-edge |
| `connect_edge(n1, n2, ek1, ek2)` | Connect two existing dangling half-edges |
| `break_edge(node, ek)` | Break a connected edge into two dangling half-edges |
| `rename(old_key, new_key)` | Rename a node |
| `rename_edge(node, old_ek, new_ek)` | Rename a half-edge on a node |

### Functional transforms (return new network)

| Method | Description |
|--------|-------------|
| `fmap<NetType2>(node_fn, edge_fn)` | Map node/edge values to new types |
| `fmap<NetType2>(nfn, efn, nk_fn, ek_fn)` | Map values and keys |
| `gfmap<NetType2>(node_fn, edge_fn)` | "Generic" fmap — callbacks receive full Node/EdgeKey context |

### In-place transforms

| Method | Description |
|--------|-------------|
| `fope(node_fn, edge_fn)` | Update node/edge values in place |
| `gfope(node_fn, edge_fn)` | "Generic" fope — callbacks receive full Node/EdgeKey context |
| `visit(nv, pev, sev)` | Visit every node, pair-edge, and single-edge |
| `doubles(nfn, efn, nk_fn, ek_fn)` | Create a doubled (e.g. conjugate) copy and zip dangling legs |

### Contraction (tensor network style)

| Method | Description |
|--------|-------------|
| `absorb(n1, n2, absorb_fn, contract_fn)` | Merge n2 into n1, modifying the network |
| `absorb(part_set, absorb_fn, contract_fn)` | Absorb a set of nodes into one |
| `absorb_by_tree(tree, ...)` | Absorb following a contraction tree |
| `contract(absorb_fn, contract_fn)` | Reduce entire network to a scalar without modifying it |
| `contract(part_set, ...)` | Reduce a subset to a scalar |
| `contract_by_tree(tree, ...)` | Contract following a contraction tree |

### Splitting

| Method | Description |
|--------|-------------|
| `split(n1, n2, n3, inds_to3, ek2, ek3, fn)` | Decompose n1 into n2 and n3 |
| `split2(...)` | Variant with reversed inds ownership |

### Inspection

| Method | Description |
|--------|-------------|
| `subnet(scope_set)` | Extract a sub-network containing only given nodes |
| `consistency(os)` | Verify internal consistency; prints diagnostics to `os` |
| `ind_num(key)` | Count half-edges on a node |
| `show_info(os, nfn, efn)` | Pretty-print node/edge info |

### I/O

| Operator | Format |
|----------|--------|
| `os << net` | Text (human-readable, whitespace-separated) |
| `is >> net` | Text deserialization |
| `os < net` | Binary (compact) |
| `is > net` | Binary deserialization |

---

## Examples

Four standalone examples live in `examples/`:

| Example | Build target | What it demonstrates |
|---------|-------------|----------------------|
| `basic_network.cpp` | `basic_network` | Create, connect, visit, consistency check |
| `tensor_contract.cpp` | `tensor_contract` | `absorb()` and `contract()` operations |
| `serialization.cpp` | `serialization` | Text & binary round-trip + file I/O |
| `subnet_and_visualize.cpp` | `subnet_and_visualize` | `subnet()`, `doubles()`, `gviz()` DOT output |

Build and run:
```bash
cmake --build build --parallel
./build/basic_network
./build/tensor_contract
./build/serialization
./build/subnet_and_visualize
```

---

## Traits & Customization

The `Trait` template parameter controls serialization, comparison, and brief naming. The default `default_traits` uses `ref_io` for serialization and `std::less` for comparison.

Specialize for your key types if you need custom behavior:

```cpp
namespace net {
    template <>
    struct default_traits<MyNodeVal, MyEdgeVal, MyNodeKey, MyEdgeKey>
        : base_traits<MyNodeVal, MyEdgeVal, MyNodeKey, MyEdgeKey> {
        static std::string edgekey_brief(const MyEdgeKey& e) {
            return e.short_name();
        }
    };
}
```

---

## Serialization

### Text format (`<<` / `>>`)

Whitespace-separated stream:
```
<edge_count> <node_count>
for each node:
    <node_key> <ind_count>
    for each ind:
        <edge_key> <edge_order> <edge_val>
    <node_key> <node_val>
```

### Binary format (`<` / `>`)

Same structure as text, but all values are written via `ref_io::write_bin` / `read_bin`. Container sizes use `std::size_t`.

> **Security:** Do not deserialize untrusted streams without validation. Binary I/O reads sizes and allocates memory accordingly.

---

## Visualization

`Network::gviz(name)` returns a GraphViz DOT string:

```cpp
auto dot = net.gviz("my_network");
std::cout << dot;
```

If you have the `draw_gviz` utility from the `utilities` library configured, render it:

```cpp
draw_gviz::draw(net.gviz("my_network"));
```

`net` itself does not link against Graphviz C libraries. It only produces DOT text. Rendering is delegated to external tools (`neato`, `dot`, etc.).

---

## Testing

Two test mechanisms are provided:

### 1. Atomic test suite (`tests/`)

Custom macro-based harness with zero external dependencies. 34 tests across 7 files:

| File | Tests | Coverage |
|------|-------|----------|
| `test_node.cpp` | 6 | Node construction, fmap, visit, edge tag, consistency |
| `test_network.cpp` | 13 | Network construction, add/del, fmap, gfmap, visit, absorb, contract, split, subnet, rename |
| `test_io.cpp` | 3 | Text round-trip, binary round-trip, empty network I/O |
| `test_giant_node.cpp` | 4 | GiantNode construction, tag, visit, contract |
| `test_group.cpp` | 4 | group construction, absorb, clear |
| `test_gviz.cpp` | 3 | DOT output generation |

Run:
```bash
cmake --build build --parallel
ctest --test-dir build
```

### 2. Original demo (`source/test.cpp`)

Smoke-test exercising lattice construction, absorption, contraction, and group operations.

```bash
make run.out && ./run.out
```

---

## Project Structure

```
net/
├── include/net/           # Header-only library
│   ├── net.hpp            # Umbrella header
│   ├── network.hpp        # Network class
│   ├── node.hpp           # Node, Ind, Edge, Edges
│   ├── giant_node.hpp     # GiantNode and contraction helpers
│   ├── group.hpp          # Partial contraction helper
│   ├── gviz.hpp           # DOT export
│   ├── gviz_themes.hpp    # Color themes
│   ├── io.hpp             # Text/binary serialization
│   ├── traits.hpp         # Default traits
│   ├── concepts.hpp       # C++20 concepts for callbacks
│   └── option.hpp         # NET_CHECK_LEVEL
├── examples/              # Standalone example programs
├── tests/                 # Atomic test suite
├── source/
│   └── test.cpp           # Original demo / smoke test
├── CMakeLists.txt         # CMake build (recommended)
├── makefile               # Handwritten makefile (legacy)
├── cmake_explain.md       # Detailed CMake walkthrough
├── changelog.md           # Project changelog
└── README.md              # This file
```

### External dependency: `utilities`

The `utilities` sibling library (expected at `../utilities`) provides:

| Header | Purpose |
|--------|---------|
| `<hash/hash.hpp>` | `general_hash::hash` |
| `<tree/tree.hpp>` | Tree data structures |
| `<assert/assert.hpp>` | `UTIL_ASSERT`, `UTIL_ALWAYS_ASSERT` |
| `<draw_gviz/draw_gviz.hpp>` | Graphviz rendering helper |
| `<timer/timer.hpp>` | Benchmark timers |
| `<ref_io/ref_io.hpp>` | Generic text/binary serialization |

---

## Compile-time options

| Macro | Default | Description |
|-------|---------|-------------|
| `NET_CHECK_LEVEL` | `1` | Assertion verbosity. `0` = disabled, `1` = normal, `2` = extra strict (contraction tree validation) |
| `UTIL_EXT_HASH` | — | Required by `utilities/include/hash/hash.hpp`. Defined automatically in build systems. |

---

## License

*(To be determined by the project author)*
