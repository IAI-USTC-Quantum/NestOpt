# NestOpt algorithm guide

[English](algorithms.md) | [简体中文](algorithms.zh-CN.md)

Two contraction orders for the same tensor network can require very different amounts of work. Preprocessing can fix some contractions in advance; a builder and an optimizer then search for a low-cost tree. Even a low-cost tree can produce an intermediate tensor that does not fit in memory. Slicing divides that contraction into smaller tasks. The [README](../README.md) shows how to run the single-core tree solver, and the [API reference](reference.md) describes the objects used below.

We count the scalar multiplications in a dense contraction. For a binary contraction, this is the product of the dimensions of all distinct indices of the two inputs, counting each shared index once. It is not a runtime estimate and does not include an extra factor for complex arithmetic. An internal bond joins two distinct tensors; an open index belongs to just one tensor. Two tensors may share several bonds. This model does not use sparsity or other special tensor entries, and does not cover self-loops or hyperedges joining three or more tensors.

Let $D(S)$ be the number of elements left after contracting all bonds internal to a set of tensors $S$. Here and below, costs are in linear units unless a logarithm is shown. Suppose the outputs of disjoint sets $L$ and $R$ share bonds whose dimensions have product $b$. Their output size and the cost of merging them are

$$
D(L\cup R)=\frac{D(L)D(R)}{b^2},\qquad
c(L,R)=\frac{D(L)D(R)}b
       =\sqrt{D(L)D(R)D(L\cup R)}.
\tag{1}
$$

With no shared indices, $b=1$ and the merge is an outer product. Summing the merge costs over the internal nodes of a binary tree $T$ gives its total contraction cost:

$$
F(T)=\sum_{v\in\operatorname{internal}(T)}c(L_v,R_v).
\tag{2}
$$

## 1. Preprocessing

Absorbing a tensor into a neighbor leaves fewer tensors for the search. The tradeoff is that the search can no longer consider orders in which those tensors contract with other partners first. We can bound the arithmetic cost of that restriction without assuming that the original optimal tree already contained the proposed contraction.

### 1.1 Modes and fixed cost

- **`none`:** Start from the original network without fixing any contractions.
- **`bounded`:** Consider tensors with one or two distinct neighbors and apply the size test in Section 1.2. The additive cost bound below applies even when intermediate outer products are forbidden, subject to the connectivity condition in Section 1.4.
- **`unbounded`:** Apply the size test without limiting the number of neighbors. The same additive bound applies to unrestricted trees. It does not in general follow for a search that forbids outer products (Section 1.5).

Both reduction modes scan the eligible tensors repeatedly. Each accepted merge changes the network on which the next pair is tested. A full pass without a merge ends preprocessing. Tensors explicitly excluded from preprocessing are not absorbed.

If the $j$th fixed contraction costs $k_j$, the total fixed cost is

$$
K=\sum_{j=1}^{r}k_j.
\tag{3}
$$

Each $k_j$ uses the input shapes **at that step**. The subsequent search treats the output of each fixed subtree as one effective tensor. If $T_{\mathrm{red}}$ is a tree on these effective tensors, restoring the fixed subtrees gives an original-network cost of $K+F(T_{\mathrm{red}})$.

### 1.2 Which absorptions qualify?

Consider a tensor $A$ with neighbor $G$, the proposed absorption target, and at most one other neighbor $H$. The symbols below are products of dimensions, not numbers of bonds.

| Symbol | Product of dimensions |
|---|---|
| $p$ | All bonds between $A$ and $G$ |
| $q$ | All bonds between $A$ and $H$, or 1 if there is no $H$ |
| $o$ | All open indices on $A$, or 1 if there are none |

~~~text
G ---- p ---- A ---- q ---- H
              |
              o  (open indices)
~~~

Contracting $A$ into $G$ eliminates their shared indices. The output $G'$ inherits the bonds from $A$ to $H$ and the open indices of $A$. By Eq. (1), $D(G')/D(G)=qo/p$. The absorption is eligible when the result is no larger than $G$:

$$
qo\le p.
\tag{4}
$$

With a single neighbor this reduces to $o\le p$, and the implementation also requires a non-unit bond to the target. For example, an input-state vector with no open index can be absorbed into its gate. With two neighbors, the algorithm tests both directions. If both qualify, it takes the cheaper contraction, breaking cost ties by traversal order.

### 1.3 Cost bound for one absorption

Let $\mathcal N$ be the original network, $\mathcal N'$ the network after absorbing $A$ into $G$, and $k$ the cost of the absorption. Define the unrestricted optimum and the optimum subject to fixing that merge by

$$
F^\star(\mathcal N)=\min_T F_{\mathcal N}(T),\qquad
F^\star_{AG}(\mathcal N)=k+F^\star(\mathcal N').
\tag{5}
$$

If all index dimensions are at least one and Eq. (4) holds, then

$$
0\le F^\star_{AG}(\mathcal N)-F^\star(\mathcal N)\le k.
\tag{6}
$$

To see why, start from *any* tree $T$ on $\mathcal N$; $A$ and $G$ need not be siblings.

**Project the tree.** Delete leaf $A$, replace its parent by its surviving child, and relabel leaf $G$ as $G'$. The result is a binary tree $\pi(T)$ for the reduced network. A node that originally contained leaf set $S$ now represents

$$
\phi(S)=
\begin{cases}
S\setminus\{A\}, & G\notin S,\\
(S\setminus\{A,G\})\cup\{G'\}, & G\in S.
\end{cases}
\tag{7}
$$

Only the deleted leaf, $S=\{A\}$, has an empty image.

**Compare tensor sizes.** Only indices originally incident on $A$ can change their contribution to the size of a surviving tensor. After cancelling the unchanged factors, the ratio of projected to original sizes is as follows:

| $A$ in $S$? | $G$ in $S$? | $H$ in $S$? | Size ratio |
|:---:|:---:|:---:|---|
| No | No | No | $1$ |
| No | No | Yes | $1$ |
| No | Yes | No | $qo/p$ |
| No | Yes | Yes | $o/(pq)$ |
| Yes | No | No | $1/(pqo)$ |
| Yes | No | Yes | $q/(po)$ |
| Yes | Yes | No | $1$ |
| Yes | Yes | Yes | $1$ |

For example, a set containing $G$ but neither $A$ nor $H$ loses the $A$-$G$ bonds from its boundary (factor $p$) and gains the other indices of $A$ (factor $qo$). A set containing $A$ and $H$ but not $G$ loses the $A$-$G$ bonds and the open indices of $A$ (factor $po$); its former internal $A$-$H$ bonds now connect $H$ to the external $G'$, contributing $q$. The condition $qo\le p$ makes every ratio at most one. In particular, $o/(pq)\le1/q^2$ and $q/(po)\le1/o^2$. If $H$ does not exist, set $q=1$ and use only the rows in which $H$ is absent. Thus every nonempty image satisfies

$$
D_{\mathcal N'}(\phi(S))\le D_{\mathcal N}(S).
\tag{8}
$$

**Compare the surviving contractions.** At any original fork whose children $L,R$ both survive, Eq. (8) holds for both inputs and the output. The square-root expression in Eq. (1) then gives

$$
c_{\mathcal N'}(\phi(L),\phi(R))
\le c_{\mathcal N}(L,R).
\tag{9}
$$

The fork removed with $A$ contributes nothing to the projected cost. Summing over the remaining forks gives

$$
F_{\mathcal N'}(\pi(T))\le F_{\mathcal N}(T).
\tag{10}
$$

In particular, projecting an optimal original tree gives a feasible reduced tree with

$$
F^\star(\mathcal N')
\le F_{\mathcal N'}(\pi(T))
\le F^\star(\mathcal N).
\tag{11}
$$

**Restore the fixed merge.** Conversely, attach the contraction $(A,G)$ below leaf $G'$ of an optimal reduced tree. This is a legal original tree and costs $k+F^\star(\mathcal N')$. Hence $F^\star(\mathcal N)\le k+F^\star(\mathcal N')\le k+F^\star(\mathcal N)$, which proves Eq. (6).

### 1.4 Repeated absorptions and connected trees

Let $\mathcal N_j$ be the network after the first $j$ absorptions. Test Eq. (4) on the effective tensors in the current network at each step. Applying Eq. (11) successively gives

$$
F^\star(\mathcal N_r)\le F^\star(\mathcal N_{r-1})
\le\cdots\le F^\star(\mathcal N_0).
\tag{12}
$$

The optimum among original trees that retain all the fixed contractions is $F^\star_{\mathrm{fixed}}=K+F^\star(\mathcal N_{\mathrm{red}})$. Every such tree is also legal for the original problem, so

$$
\boxed{
0\le F^\star_{\mathrm{fixed}}-F^\star(\mathcal N_0)\le K.
}
\tag{13}
$$

The bound is **additive**: fixing these contractions can cost at most the work of the fixed contractions themselves. It does not say that the optimum is unchanged. On a logarithmic scale,

$$
\log_{10}F^\star_{\mathrm{fixed}}-\log_{10}F^\star
\le \log_{10}\left(1+\frac{K}{F^\star}\right).
\tag{14}
$$

A heuristic tree on the reduced network may be another $\delta$ above the reduced optimum. Its restored cost is then at most $K+\delta$ above the original optimum. Only the first term is the price of preprocessing.

For a connected network, suppose we allow a merge only when the inputs share a non-unit bond. To use the bound for the best tree in this class, the fixed absorption must itself share such a bond, and the projection must preserve connectivity. A connected leaf set containing $A$ but not $G$ contains at most one other neighbor of $A$: removing $A$ cannot disconnect the remaining set. A set containing $G$ but not $A$ stays connected when $G$ is replaced by $G'$. A set containing both contracts an internal edge, and a set containing neither keeps its original connections. Thus each surviving subtree is still connected, and Eq. (13) holds with both optima taken over connected trees.

The proof uses the exact size test. The implementation allows rounding slack of order $10^{-7}$ in its internal weight comparison. If this admits a pair that genuinely violates Eq. (4), the strict bound need not hold for that step. These results concern dense arithmetic cost, not a separately imposed memory limit.

### 1.5 Allowing more neighbors

The `unbounded` rule asks the same size question without the degree restriction. If the shared bond dimensions have product $p$, Eq. (1) gives $D(AG)\le D(G)$ precisely when

$$
D(A)\le p^2.
\tag{15}
$$

The projection still bounds the optimum **when outer products are allowed**. For a set containing exactly one of $A,G$, let $r$ and $s$ be the dimension products of the other indices of $A$ that enter and leave the boundary, respectively. Then $rs=D(A)/p\le p$, and the size ratio is $r/(ps)\le 1/s^2\le1$. Sets containing both or neither have the same size as before. The rest of the proof of Eq. (13) is unchanged. What can fail is **connectivity**: removing $A$ from a connected set containing several of its neighbors can separate them. The projected tree then need not be admissible in a connected-only search.

Implementation: [preprocessing rules](../include/nestopt/preprocess/preprocess.hpp) and [binary contraction cost](../include/nestopt/tree/contract.hpp).

## 2. Tree builders

A builder produces a complete tree before optimization starts. Its inputs can be the original tensors, the effective tensors left by preprocessing, or the boundary tensors of an NLO window. The builders differ in what they use to choose a merge: Random uses adjacency, Greedy compares tensor sizes, and subset dynamic programming compares whole contraction orders.

### 2.1 Connectedness

Two tensors with no shared index can only form an outer product. This eliminates no indices and can create a large intermediate before any contraction has done useful work. In connected mode, NestOpt treats a bond as a connection only if its dimension exceeds one (up to a small numerical tolerance). A unit bond may still be present in the tensor shape; an open index never connects two tensors.

For a disconnected network, the componentwise strategy constructs a tree for each component. Random, Cluster, recursive partitioning and Exact identify the components explicitly; Greedy keeps merging neighbors until no adjacent pair remains. When the component outputs are put into canonical order at the top, the two smallest current outputs are merged, and the product is reinserted before choosing the next pair. This is not a single initial sort.

Even a connected component may contain an intermediate outer product if its builder allowed one. To prepare an existing tree for a connected search, NestOpt visits it from the leaves up. Each child passes up its unmerged pieces. At their parent, the algorithm repeatedly merges the cheapest pair sharing a non-unit bond, passing any pieces that still cannot merge up to the next node. At the root, the remaining pieces are the completed component outputs. They are combined as above.

This repair consumes no random numbers and preserves an already connected order within each component. It cannot change the inside of a fixed preprocessing subtree. The resulting search excludes interleaved outer products between components; an optimum in that restricted search is not a claim about *all* binary trees.

Implementation: [finding components](../include/nestopt/builders/common.hpp) and [repairing connected trees](../include/nestopt/component_search.hpp).

### 2.2 Exact

All orders for a given subset $S$ leave the same output indices. Once $S$ has been contracted, later merges cannot tell which internal order produced it. This makes it sufficient to keep just the cheapest internal tree for each subset. Set $C(\{i\})=0$ for a single effective tensor; for a larger subset, try each unordered bipartition once:

$$
C(S)=\min_{\substack{L\mathbin{\dot\cup}R=S\\L,R\ne\varnothing}}
\left[C(L)+C(R)+c(L,R)\right].
\tag{16}
$$

Record the split that gives the minimum. Recursively reading the splits from the full set recovers the tree. Costs already incurred inside the effective tensors do not enter the recurrence: they are identical for all candidates and are restored in the full cost.

If outer products are allowed, any two disjoint subsets can be merged. A connected-only solve instead keeps connected subsets and requires a non-unit bond between the children of every split. It is exact within the specified class of trees. Given a feasible upper bound $U$, a partial cost above $U$ cannot lead to a cheaper full tree, since every subsequent contraction adds a nonnegative cost. Failure under a finite cap is not proof that the network has no legal contraction order.

Enumerating all subset splits takes $O(3^n)$ time. The costs and their winning splits take $O(2^n)$ space. The implementation also uses a weight table of order $n2^n$ and, for $n\le16$, caches lists of splits; this extra memory is not part of the basic DP bound. Sixteen is a caching threshold, not the mathematical limit of the method.

Equation (16) gives an exact optimum **with unperturbed scores**. The `ExactBuilder` helper, also used for small subproblems in Cluster, calls this kernel with outer products allowed and a score perturbation of 0.02. That builder therefore does not promise the unperturbed optimum. Section 3.1 explains the perturbation; the solver's exact branch instead uses zero perturbation.

Implementation: [Exact builder](../include/nestopt/builders/exact.hpp), [subset DP](../include/nestopt/kernels/exact/breadth_first.hpp), and [solver policy](../include/nestopt/solver.hpp).

### 2.3 Random

Within a connected component, pick one remaining tensor uniformly, then pick one of its *distinct* eligible neighbors uniformly. Merge them, return the output to the set of remaining tensors and repeat until one is left. Parallel bonds to the same neighbor do not give that neighbor additional probability. The builder uses no cost score or prescribed geometric sweep. It does not sample complete trees uniformly: the number of neighbors at each step affects the probability of the eventual tree.

Implementation: [Random builder](../include/nestopt/builders/random.hpp).

### 2.4 Greedy and random-greedy

For adjacent tensors $A,B$, let $S_A,S_B,S_{AB}$ be the numbers of elements in the two inputs and their output. Greedy minimizes

$$
s(A,B)=\frac{S_{AB}}{\lambda}-\lambda(S_A+S_B),
\qquad \lambda>0.
\tag{17}
$$

Here $\lambda$ is `costmod`. At $\lambda=1$, the score is the output size minus the sum of the input sizes. The algorithm favors a reduction in storage, not necessarily the merge with the fewest multiplications.

At zero temperature it takes the smallest raw score, breaking ties by insertion order. To obtain different trees on repeated builds, set a positive builder temperature $\tau$. For each new candidate draw $u$ uniformly in $(0,1)$, let $g=-\ln(-\ln u)$, and minimize

$$
h(A,B)=\operatorname{sign}(s)\ln|s|-\tau g.
\tag{18}
$$

The signed-log term is defined to be zero at $s=0$. The builder treats near cancellation in Eq. (17) as zero before taking the logarithm. The temperature stays fixed during a build and is unrelated to the SA temperature used later to optimize a tree.

A candidate keeps its perturbation until one of its endpoints changes; it is not redrawn whenever another pair merges. Initially the queue gets an entry for each non-unit bond, so parallel bonds between the same original tensors can create independently perturbed entries. After a merge, new entries are added once per distinct neighbor of the output. Whichever entry wins, the actual contraction eliminates **all** shared indices of the selected pair.

Implementation: [Greedy priorities and queue](../include/nestopt/builders/greedy.hpp).

### 2.5 Cluster

Greedy commits to a single pair at a time, whereas exact search on the full network is usually too expensive. The Cluster builder takes an intermediate approach: group strongly connected tensors, solve each small cluster, then repeat on the cluster outputs.

Choose an unassigned tensor as a seed and add adjacent unassigned tensors until the cluster reaches its target size or cannot grow. To select a seed, score the product of its bond dimensions to other unassigned tensors; to select a new member, use the product of its bond dimensions to the current cluster. In both cases $w_i$ is the base-ten logarithm of that product, and the sampling probabilities are

$$
P(i)=\frac{\exp(\beta w_i)}{\sum_j\exp(\beta w_j)}.
\tag{19}
$$

The implementation subtracts the largest score before exponentiating. At $\beta=0$ the choice is uniform; larger $\beta$ favors stronger connections.

A singleton has no internal contraction. After each growth round the builder therefore folds singletons into neighboring clusters, sampling by the intercluster bond score. A recipient may exceed the growth target. Each resulting cluster is contracted into one effective tensor and clustering starts again. With at most 12 tensors left, or if a round fails to reduce the count, the builder solves the remaining problem directly with its small-network kernel.

| Parameter | Default | Role |
|---|---:|---|
| Maximum growth size | 4 | Stop growing a cluster; later singleton merges may exceed it |
| Seed $\beta$ | 0.5 | Bias towards strongly connected seeds |
| Growth $\beta$ | 6 | Bias towards adding a strongly connected neighbor |
| Singleton-merge $\beta$ | 100 | Strongly favor the best-connected neighboring cluster |

Implementation: [cluster coarsening](../include/nestopt/builders/random_cluster.hpp) and [weighted sampling](../include/nestopt/builders/common.hpp).

### 2.6 Recursive partitioning and supplied paths

**Recursive partitioning** starts from the whole network rather than from small clusters. By default it chooses four random seeds and grows the parts using the connection score of Section 2.5 with $\beta=10$. It then runs up to four refinement rounds. A tensor can move if it is more strongly connected to a different part; near ties between targets are randomized. Growth and moves can leave a part disconnected, so the builder separates its connected components. It builds a tree recursively within each part and then for the part outputs. Parts with at most 12 tensors use the small-network kernel.

**A supplied path** specifies the order instead of searching for one. A linear order $A,B,C,D$ means merge $A,B$, merge their result with $C$, then merge with $D$. A pairwise path can also specify independent branches, such as forming $AB$ and $CD$ before merging the two outputs.

Implementation: [recursive partitioning](../include/nestopt/builders/random_partition.hpp) and [path builders](../include/nestopt/builders/path.hpp).

## 3. Optimizers

A builder cannot undo its early merges. An optimizer starts with a complete tree and revisits some of those choices. Exact and Ordered solve small reordering problems; LO and NLO apply such changes repeatedly within a larger tree. SA takes much cheaper three-subtree steps, while Forest decides which of several searches to continue.

### 3.1 Exact optimizer

#### Solving a window

Keep the interiors of several subtrees fixed and treat their outputs as inputs to a new contraction problem. Only the merges joining these effective tensors may change. These merges form a *window* (Section 3.3.1). With $n$ inputs there are $n-1$ merges to reorder, no matter how many original tensors lie inside the fixed subtrees. With one or two inputs there is no alternative binary topology.

The internal cost $C_{\mathrm{old}}$ of the old window gives a feasible starting bound. It excludes the cost of producing the boundary tensors. Run the subset recurrence (16) on the effective inputs and replace the old window if the solve succeeds; if it fails, leave the old tree in place.

#### Randomized scoring

Returning exactly the same local tree on every visit can prevent later windows from exploring alternatives. The solver can perturb the DP scores so that slightly more expensive structures sometimes survive. For a candidate split, let $V=\widetilde C(L)+\widetilde C(R)+c(L,R)$. When the subset has at least three inputs, draw $u$ uniformly in $[0,\rho)$ and compare the perturbed scores

$$
\widetilde V=V\,10^{-u}.
\tag{20}
$$

A pair has just one arrangement and keeps its unperturbed cost. For larger subsets, the child scores already contain their own perturbations: this is not a single perturbation applied to a complete tree. The default is $\rho=0.01$; zero recovers the unperturbed ranking.

In the logarithmic domain the solver subtracts $u$ from $\log_{10}V$. In the linear domain it uses $V/P(u)$, with $P(u)=1+(\ln10)u+\tfrac12(\ln10)^2u^2$, as a small-$u$ approximation to $V10^{-u}$. The soft cap for a supplied window cost is

$$
C_{\mathrm{cap}}
=C_{\mathrm{old}}\,10^{\,n\rho+10^{-5}},
\qquad\text{or equivalently}\qquad
\log_{10}C_{\mathrm{cap}}
=\log_{10}C_{\mathrm{old}}+n\rho+10^{-5}.
\tag{21}
$$

The $10^{-5}$ leaves room for floating-point rounding. The solver prunes using the cap and the best scores found so far. It then computes the **actual** cost from the selected tree, with no perturbation added to the reported number. A successful exact-window update has no additional Metropolis acceptance test: at positive $\rho$ its actual cost can increase. An enclosing NLO search tests the completed candidate separately.

Implementation: [Exact optimizer](../include/nestopt/optimizers/exact.hpp), [randomized DP](../include/nestopt/kernels/exact/breadth_first.hpp), and [cost-domain arithmetic](../include/nestopt/numeric/cost_domain.hpp).

### 3.2 Ordered optimizer

#### Drawing a leaf order from the current tree

A fixed leaf sequence makes reordering cheaper: the solver may now merge only adjacent intervals. To keep the current tree among the feasible choices, generate the sequence by traversing it, choosing at random which child to visit first at each fork. Every subtree then occupies one interval. For example, $((A,B),(C,D))$ allows $A,B,D,C$ but not $A,C,B,D$. What remains to optimize is the parenthesization of the chosen sequence.

#### Interval dynamic programming

Let $C_{i,j}$ be the minimum cost of contracting positions $i$ through $j$, with $C_{i,i}=0$. To compute it, try each possible final split $k$:

$$
C_{i,j}
=\min_{i\le k<j}
\left[
C_{i,k}+C_{k+1,j}
+c([i,k],[k+1,j])
\right].
\tag{22}
$$

In connected mode the two intervals must share a non-unit bond at the merge; infeasible intervals cannot be used in larger ones. Following the winning splits recovers the new parenthesization. There are $O(n^2)$ intervals and $O(n)$ splits per interval, giving $O(n^3)$ time and $O(n^2)$ space.

#### Repeated updates

The original parenthesization is feasible for the drawn order if it obeys the same connectivity constraint. Up to rounding, the best parenthesization for this order cannot be worse. It need not be globally optimal over all leaf orders. A subsequent call draws a new sequence from the updated tree, so it can consider parenthesizations that the previous call could not.

Implementation: [Ordered optimizer](../include/nestopt/optimizers/ordered.hpp).

### 3.3 Local and nested local optimization

#### 3.3.1 The window and its auxiliary network

Choose a root $r$ in the current tree. Partition all original leaves below $r$ into disjoint, intact subtrees. Their roots form the *window boundary*. Keep the computations inside those subtrees fixed, and reconsider only the merges that join their outputs at $r$.

~~~text
        r                         Auxiliary network
       / \                        effective inputs: A, B, C, D
      *   *
     / \ / \                      change the merges above A, B, C, D;
    A  B C  D                     keep the four subtrees intact
~~~

If there are $n$ boundary subtrees, the auxiliary network has $n$ effective tensors and the window contains $n-1$ merges. Its size is $n$, not the number of original leaves inside the boundary subtrees. Bonds from the window to the outside become open indices of the auxiliary network and still count towards intermediate sizes and cost. Every candidate has the same output indices at $r$, so no contraction above $r$ has to change. LO solves the window by subset DP; NLO rebuilds its tree and improves that candidate before deciding whether to keep it.

#### 3.3.2 Selecting the root

A small subtree offers few possible rearrangements, but a root need not have *exactly* the requested number of leaves. NestOpt first selects a root with enough leaves, then chooses how far to expand inside it. Counts here are relative to the active parent window: its boundary tensors are leaves even if they represent large subtrees in the full tree.

Clamp the target $n$ to the number of effective inputs in the parent window. For ordinary LO and NLO, a candidate root must have at least

$$
n_{\min}=\max\left(3,\left\lfloor\frac{4n}{5}\right\rfloor\right)
\tag{23}
$$

effective leaves. For a target of 10, a root with 8 or 9 leaves is expanded completely; a larger root can yield a window of 10. When optimizing one connected component, the chosen root must also lie within the permitted component.

| Chooser | Sampling weight of an eligible root |
|---|---|
| Random | Uniform |
| FLOPs | Cost of the merge **at this node**, raised to $1/\gamma$ |
| Size | Number of elements in this node's output, raised to $1/\gamma$ |
| Balance | $4LR/(L+R)^2+\epsilon$ |

The FLOPs weight is not the cumulative cost of the subtree, and Size does not use a historical maximum. Both use $\gamma=2$ by default; increasing it flattens the weights. For Balance, $L,R$ can be the effective leaf counts of the two children or counts of nodes visible within $\lfloor n/2\rfloor$ levels below each child, stopping at the parent window boundary. The latter is the default. Equal-sized sides have the largest balance term; an optional $\epsilon\ge0$ adds a floor to the weights.

#### 3.3.3 Expanding the window

Starting at the chosen root, replace an expandable boundary node by its two children. This adds one effective tensor to the boundary. Repeat until the target size is reached or all boundary nodes are already leaves of the parent window.

- **Random:** Choose uniformly among the boundary nodes that can still be opened.
- **Breadth-first (BFS):** Visit shallower nodes first; enqueue the smaller child first, as measured by effective leaves.
- **Depth-first (DFS):** Descend into the child with more effective leaves first.

Root selection determines *where* the update is made; expansion determines *which merges* it can rearrange. Random expansion does not sample all possible window shapes uniformly. LO defaults to uniform root selection and random expansion and can be constructed with different policies. The outer NLO search also defaults to a uniform root and random expansion.

Implementation: [eligible roots](../include/nestopt/agent.hpp), [FLOPs and Size](../include/nestopt/window/root_choosers/weighted.hpp), [Balance](../include/nestopt/window/root_choosers/balance.hpp), [Random expansion](../include/nestopt/window/expanders/random.hpp), and [BFS/DFS](../include/nestopt/window/expanders/traversal.hpp).

#### 3.3.4 LO

1. Pick a small window and compute its current *internal* cost.
2. Treat its boundary outputs as input tensors and solve for a new order with the Exact optimizer of Section 3.1.
3. If the solve succeeds, replace the window; otherwise keep it. Select the next window from the resulting tree.

One selection and solve counts as one LO update, even if it produces no new structure. With randomized DP, a successful replacement need not lower the true cost. The library optimizer continues from its current tree and leaves that tree in place when it stops. Recording or restoring a best tree in an enclosing program is a separate decision.

Unlike a three-subtree rotation, one exact-window update can rearrange several merges at once. The exponential cost of subset DP limits how far one such update can reach. LO does not cache visited windows or disable and reactivate roots after a visit.

Implementation: [local optimizer](../include/nestopt/reference_optimizer/local.hpp).

#### 3.3.5 Two-level NLO

A large window need not be solved *exactly* to improve the full tree; it needs a candidate good enough to replace its existing order. NLO therefore separates the outer window size $N$ from the size $M$ of the exact windows used by its inner LO search.

Pick an outer window and save its old structure. Each candidate trial proceeds as follows:

1. Start with the saved window and the same set of boundary tensors.
2. Rebuild a complete tree on those tensors with a builder (Random by default).
3. Refine it with LO($M$). An alternative inner method first runs high-temperature SA on this candidate, optionally cools it, and then runs LO on the same window.
4. Apply the outer acceptance rule. On acceptance, keep the candidate and select a new window. On rejection, restore the saved structure before trying another candidate in this window.

Retries use new random draws, not a new reference cost or a new boundary. The first acceptable candidate ends the window update. If all trials fail, the old window remains. A step budget counts **completed candidate attempts**, accepted or rejected, not the number of outer windows. If the budget runs out, the remaining trials in the current window are not run. Window and trial numbers are recorded separately.

#### 3.3.6 Accepting a candidate

With the FLOP objective, let $F_{\mathrm{old}}$ and $F_{\mathrm{new}}$ be the true cumulative costs before and after replacement in the active search component. They include the work inside the fixed boundary subtrees. Unrelated components do not affect the comparison; for a connected full-tree search these are whole-tree costs.

NLO accepts a candidate of equal or lower cost. For an uphill candidate it draws $u$ uniformly in $[0,a)$ and accepts if

$$
\log_{10}F_{\mathrm{new}}
\le \log_{10}F_{\mathrm{old}}+u.
\tag{24}
$$

For a positive log-cost increase $\Delta=\log_{10}F_{\mathrm{new}}-\log_{10}F_{\mathrm{old}}$ and $a>0$, the exact logarithmic rule therefore accepts with probability $\max(0,1-\Delta/a)$. At $a=0$ only non-increasing moves pass. The linear-domain implementation uses the small-$u$ approximation $P(u)$ from Section 3.1 in place of $10^u$.

The inner $\rho$ perturbs scores *within* DP; the outer $a$ controls how much a *completed* candidate may raise the true cost. Neither is the Metropolis temperature. The NLO optimizer itself returns the current tree; a caller may separately keep its best tree.

#### 3.3.7 Work and deeper nesting

| Parameter | What it changes |
|---|---|
| Outer size $N$ | How much of the original order a candidate can replace |
| Inner size $M$ | Size of each exact LO solve |
| Inner updates | How far to optimize each rebuilt candidate |
| Trials per window | Maximum number of rebuilds with the same boundary |
| Total attempts | Candidate budget, including rejections |
| $\rho$, $a$ | Inner DP randomness and outer acceptance, respectively |

A larger $N$ allows broader changes but can make good candidates harder to construct with the same inner effort. A larger $M$ strengthens each inner update at the cost of a more expensive DP. Repeating a trial instead samples another candidate on the same boundary. One LO step and one NLO step are not comparable units of computation: the latter includes building a tree and running an inner search.

The inner optimizer can itself be NLO. For instance, NLO($N_2,N_1,M$) rebuilds a window of size about $N_2$ and refines it with NLO($N_1,M$). Each level has its own rebuilds, acceptance tests and budget; the innermost level still works on small windows. If $N$ covers the full network, a candidate is free to change the entire tree, but its quality still depends on the finite inner search.

Implementation: [NLO](../include/nestopt/reference_optimizer/nested.hpp) and [SA followed by LO within a window](../include/nestopt/reference_optimizer/annealing_local.hpp).

### 3.4 Simulated annealing

#### 3.4.1 Three-subtree rotations

SA makes each individual proposal cheap. Select a non-root internal node in the active tree. Let its children be the roots of $A,B$, and let $C$ be its sibling. The two adjacent merges currently contract $A$ with $B$ and then merge their output with $C$. Swapping one child with the sibling gives either alternative:

~~~text
((A, B), C)  ->  ((A, C), B)
             or ((B, C), A)
~~~

The subtrees themselves remain intact. Only the two affected merge costs change, since the upper node still outputs the same indices. Each attempt chooses the lower node uniformly and the child to exchange with equal probability. The allowed window must contain the upper node as well: the change is not confined to the lower node. In connected mode the current and proposed merges must obey the connectivity rule. An invalid proposal consumes one attempt and leaves the tree unchanged; it is not repeatedly redrawn until valid.

#### 3.4.2 Local and global energy

Let $L,L'$ be the sums of the two changed merge costs before and after the rotation, and let $B$ be the unaffected arithmetic work in the search scope. For a search on one component, $B$ excludes other components.

- **Global** compares $\log_{10}(B+L)$ with $\log_{10}(B+L')$. This is the default energy of the standalone SA program.
- **Local** compares $\log_{10}L$ with $\log_{10}L'$. It excludes the internal costs of $A,B,C$. The single-core solver uses this energy for SA.

Both rules agree on whether a rotation is uphill. They need not agree on how large the rise is. For $L'>L>0$ and $B\ge0$,

$$
0<\log_{10}\frac{B+L'}{B+L}
\le\log_{10}\frac{L'}L.
\tag{25}
$$

An expensive contraction elsewhere can thus make an uphill rotation much easier to accept under Global than under Local at the same temperature. The numerical temperature range should be chosen for the energy being used.

#### 3.4.3 Acceptance

For the chosen log-cost change $\Delta E=E'-E$, the rule for a valid proposal is

$$
P_{\mathrm{accept}}=
\begin{cases}
1,&\Delta E\le0,\\
\exp(-\Delta E/T),&\Delta E>0,\ T>0,\\
0,&\Delta E>0,\ T=0.
\end{cases}
\tag{26}
$$

Lower temperatures suppress uphill moves more strongly. Because $E$ uses a base-ten logarithm, switching to another log base requires a corresponding temperature rescaling. Accepted rotations are reversible as tree moves. With Local, however, the energy used in the test depends on the proposed site: Eq. (26) alone does not establish a Boltzmann distribution for a fixed whole-tree energy.

#### 3.4.4 Warmup, cooling and a cold hold

The standalone program divides a total of $K$ attempts into $W$ warmup attempts, $C=K-W-H$ cooling attempts, and $H$ attempts at the final temperature. Rejected and invalid proposals count in these budgets. Suppose $T_{\mathrm{start}}\ge T_{\mathrm{end}}>0$. Without warmup and with $C>1$, attempt $i+1$ of the cooling phase uses

$$
T_i=T_{\mathrm{start}}
\left(\frac{T_{\mathrm{end}}}{T_{\mathrm{start}}}\right)^{i/(C-1)},
\qquad i=0,\ldots,C-1.
\tag{27}
$$

The temperature falls by a constant factor after each attempt, not once per batch. With no warmup and just one cooling attempt, that attempt uses the initial temperature.

With $W>0$, the default warmup holds at $T_{\mathrm{start}}$. Alternatively the program can split the attempts as evenly as possible among a non-increasing list of warmup temperatures ending at $T_{\mathrm{start}}$. When $C>0$, cooling then starts one temperature increment *below* the last warmup temperature, so attempt $j$ uses

$$
T^{\mathrm{cool}}_j=T_{\mathrm{start}}
\left(\frac{T_{\mathrm{end}}}{T_{\mathrm{start}}}\right)^{j/C},
\qquad j=1,\ldots,C.
\tag{28}
$$

A phase with no allocated steps is skipped. Cooling continues from the terminal warmup tree. If $H>0$, the final phase continues at $T_{\mathrm{end}}$.

#### 3.4.5 Current state and best state

The next rotation always starts from the current tree. A library SA segment can leave best tracking off, track the best tree but return the terminal state, or restore its best tree. For the FLOP objective, tracking compares the cost of the whole current scope even when Local is used for acceptance.

The standalone program passes the terminal warmup and cooling states to the next phase without tracking a best tree in either. When `sa_return_state=best` and a cold hold runs, the hold's entry state and subsequent states are the candidates for the returned best tree. With `terminal`, or with no cold hold, the returned tree is the terminal state. A current-cost trace can rise and fall; a best-so-far trace cannot rise and is meaningful only for the phase in which it was tracked.

Implementation: [rotations and energies](../include/nestopt/kernels/rotation3.hpp), [one SA segment](../include/nestopt/reference_optimizer/annealing.hpp), and [standalone phase schedule](../source/run_simulated_annealing.cpp).

### 3.5 Forest

#### 3.5.1 Running an optimizer on a population of trees

A stochastic optimizer can produce quite different trees from the same start. Forest gives several copies a chance to improve, then spends the next round on descendants of the better trees. The child optimizer still decides how to update a single tree; Forest decides which trees continue.

Let $P$ be the population size and $f$ the fraction retained. The number of survivors per generation is

$$
H=\max(1,\lfloor Pf\rfloor)
\tag{29}
$$

In the first generation, run the child optimizer on $P$ copies of the input tree with separate random-number streams. Sort the returned trees by increasing cost, preserving their existing order in a tie, and retain the first $H$. Number parents and offspring from zero: offspring $i$ starts from parent $i\bmod H$.

With $P=8$ and $f=1/2$, four parents each have two offspring. If $H$ does not divide $P$, the highest-ranked parents each have one extra offspring. Descendants have separate trees and use separate random streams. Descendants of the same parent share its search history, however; they are not independent restarts from the original input.

#### 3.5.2 Which tree enters selection?

Forest ranks the tree **returned by each child call**. It does not interrupt that call to select after every accepted update. This matters for an optimizer that can move to a worse intermediate tree before later improving it.

Forest-LO uses the same LO settings for every copy: uniform root selection, random window expansion, and fixed randomness $\rho=0.01$. It uses neither a window cache nor root exclusion. LO returns the tree at the end of its batch. The executable defaults to eight copies, keeps half, and runs up to 100 LO updates with target window size 10 per copy and generation. These defaults are distinct from an individual experiment's settings.

Other child optimizers can return a different state. If an SA call restores its best tree, Forest ranks that tree; if the call returns its terminal tree, Forest ranks the terminal tree. Forest also keeps the best tree among the input and all completed child calls. Completed calls in a partial final generation count toward this best tree; intermediate states that a child did not return do not.

#### 3.5.3 Work per tree and work across the population

$P$ controls how many branches are explored, $f$ how many survive, and the batch length $m$ how far each tree moves before selection. If every generation completes $m$ LO updates per copy and $g$ generations finish, then

$$
\text{updates along one lineage}=gm,\qquad
\text{updates across the population}=Pgm.
\tag{30}
$$

Use $gm$ when comparing how far one surviving tree has traveled with a single-tree LO run; use $Pgm$ when comparing total work. An LO update here is a window attempt, not necessarily a successful exact solve. Forest selection changes which searches receive more small-window updates. NLO instead changes how much of a tree one candidate can rearrange.

Implementation: [Forest selection](../include/nestopt/reference_optimizer/forest.hpp) and [the Forest-LO executable](../source/run_forest.cpp).

## 4. Slicing

Even a tree with a low contraction cost may produce an intermediate tensor too large to store. Slicing fixes an index of dimension $d$ to each of its $d$ values in turn. Each subtask then contracts a smaller network. For a summed index, add the subtask results; for a free index, the results are distinct pieces of the output tensor.

What is saved in storage may be paid for in repeated work. We therefore compare slicing choices by counting scalar multiplications across **all** subtasks. This count excludes result assembly, scheduling, and data transfer.

### 4.1 Scoring one index on a fixed tree

Fix a tree $T$ and consider an index $e$ of dimension $d_e>1$. Split the original binary contractions into two groups. Let $A_e$ be the sum of costs of contractions in which at least one input still carries $e$. Let $B_e$ be the sum for contractions in which neither input carries $e$. Fixing $e$ divides the cost of every contraction in the first group by $d_e$ and leaves the second group unchanged. One subtask costs

$$
F_{\mathrm{one}}^{(e)}(T)=A_e/d_e+B_e.
\tag{31}
$$

There are $d_e$ such subtasks. Executing the same tree on all of them costs

$$
F_{\mathrm{all}}^{(e)}(T)
=d_eF_{\mathrm{one}}^{(e)}(T)
=A_e+d_eB_e.
\tag{32}
$$

Among the remaining indices with dimension greater than one, the slicing routine selects an index minimizing (32). It does not necessarily choose the largest bond or the largest reduction in peak storage. Free indices are eligible too; slicing one partitions the output rather than a sum. The implementation accumulates $A_e$ and $B_e$ separately, since subtracting $A_e$ from a nearly equal total would lose precision in $B_e$.

### 4.2 Repeated slicing and tree reoptimization

After an index is fixed, the original tree can still be evaluated, but the operation costs and intermediate sizes have changed. A tree that was economical before the cut may no longer be the best choice. Slicing and optimization can therefore be alternated:

1. Start with a contraction tree for the current network.
2. When a subtask still needs too much memory, choose an index using (32).
3. Fix that index and update the network dimensions and tree cost.
4. Reoptimize the tree for the sliced network, then decide whether to slice again.

The slicing routine performs one cut. The caller chooses whether to reoptimize, for example with NLO, and when to stop. For several sliced indices the subtask count is $Q=\prod_e d_e$. If all subtasks have the same shapes and use the same tree, their total contraction cost is $QF_{\mathrm{one}}$, or

$$
\log_{10}F_{\mathrm{all}}
=\log_{10}F_{\mathrm{one}}+\sum_e\log_{10}d_e.
\tag{33}
$$

Recompute $A_e$ and $B_e$ after each cut: scores from the original network are no longer valid. Removing a bond can also split a component, so a connected search must use the connectivity of the sliced network.

For a fixed tree, (32) exceeds the original cost by $(d_e-1)B_e$: these are the operations repeated without becoming cheaper. Reoptimizing can reduce the cost per subtask. Sequential cuts followed by local reoptimization do not guarantee a joint optimum over all sliced-index sets and trees.

Implementation: [slicing scores and tree-cost updates](../include/nestopt/slice/slice.hpp).
