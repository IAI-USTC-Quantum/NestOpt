# NestOpt 算法说明大纲

读者：使用和维护 NestOpt 的研究人员。
整体问题：现有程序中的各类算法如何构建和优化缩并树。
目标：只讲算法、数学依据和参数作用；不讲接口、输出保存、运行管理或 Cotengra 对照实现。

[ROOT] NestOpt 算法说明
位置：全文
父节点：无
任务：按批准的四部分结构完整说明当前自有算法。
子节点：P、B、O、S
组织关系：Preprocess 约化问题；Builder 构建树；Optimizer 改善树；Slicing 在外层改变缩并任务并重新优化。
呈现层级：全文
预计形式：文字、必要公式、表格或文本流程图
输入：无
输出：ROOT；四章正文
外部材料：当前仓库源码

[P] Preprocess
位置：1
父节点：ROOT
任务：说明可固定哪些缩并，并证明 bounded 规则的总劣化界。
子节点：P1、P2、P3、P4、P5
组织关系：说明可固定哪些缩并，并证明 bounded 规则的总劣化界。
呈现层级：章
预计形式：文字、必要公式、表格或文本流程图
输入：无
输出：P；说明可固定哪些缩并，并证明 bounded 规则的总劣化界。
外部材料：当前仓库源码

[P1] 规则与代价
位置：1.1
父节点：P
任务：定义线性 dense-FLOP cost、预处理固定的缩并和三种模式。
子节点：无
组织关系：无
呈现层级：节
预计形式：文字、必要公式、表格或文本流程图
输入：无
输出：P1；cost 公式
外部材料：include/nestopt/preprocess/preprocess.hpp；include/nestopt/tree/contract.hpp

[P2] Bounded 判据
位置：1.2
父节点：P
任务：定义 p、q、o，解释单邻居、双邻居、自由脚和平行 bond。
子节点：无
组织关系：无
呈现层级：节
预计形式：文字、必要公式、表格或文本流程图
输入：P1
输出：P2；判据 qo<=p
外部材料：include/nestopt/preprocess/preprocess.hpp

[P3] 单次投影证明
位置：1.3
父节点：P
任务：从任意原树构造约化树，逐类比较边界大小并证明 cost 不增。
子节点：无
组织关系：无
呈现层级：节
预计形式：文字、必要公式、表格或文本流程图
输入：P1、P2
输出：P3；投影定义、边界比值表、单步定理
外部材料：基于 dense-FLOP 模型的推导

[P4] 完整过程与适用范围
位置：1.4
父节点：P
任务：逐步应用投影界，得到固定全部预处理的最优 cost 劣化不超过 K，并区分搜索误差和容差。
子节点：无
组织关系：无
呈现层级：节
预计形式：文字、必要公式、表格或文本流程图
输入：P3
输出：P4；完整劣化界
外部材料：基于单步定理的推导

[P5] Aggressive
位置：1.5
父节点：P
任务：说明不限制邻居数的吸收规则，以及为何不能直接套用 bounded 的证明。
子节点：无
组织关系：无
呈现层级：节
预计形式：文字与判定公式
输入：P2、P4
输出：P5；Aggressive 判据
外部材料：include/nestopt/preprocess/preprocess.hpp

[B] Builder
位置：2
父节点：ROOT
任务：先处理连通性，再按构造方式解释各类初始树。
子节点：B1、B2、B3、B4、B5、B6
组织关系：先处理连通性，再按构造方式解释各类初始树。
呈现层级：章
预计形式：文字、必要公式、表格或文本流程图
输入：P
输出：B；先处理连通性，再按构造方式解释各类初始树。
外部材料：当前仓库源码

[B1] Connectedness
位置：2.1
父节点：B
任务：说明分量构建、去外积和顶部从小到大合并。
子节点：无
组织关系：无
呈现层级：节
预计形式：文字、必要公式、表格或文本流程图
输入：P1
输出：B1；连通整理流程
外部材料：include/nestopt/component_search.hpp；include/nestopt/builders/common.hpp

[B2] Exact
位置：2.2
父节点：B
任务：给出无随机的子集 DP、剪枝、连通限制和复杂度，并标明当前 builder 的实际扰动。
子节点：无
组织关系：无
呈现层级：节
预计形式：文字、必要公式、表格或文本流程图
输入：P1、B1
输出：B2；DP 递推
外部材料：include/nestopt/builders/exact.hpp；include/nestopt/kernels/exact/breadth_first.hpp

[B3] Random
位置：2.3
父节点：B
任务：解释随机张量与随机邻居的逐次合并及采样偏好。
子节点：无
组织关系：无
呈现层级：节
预计形式：文字、必要公式、表格或文本流程图
输入：B1
输出：B3；Random 流程
外部材料：include/nestopt/builders/random.hpp

[B4] Greedy
位置：2.4
父节点：B
任务：给出大小评分、Gumbel 扰动和候选维护。
子节点：无
组织关系：无
呈现层级：节
预计形式：文字、必要公式、表格或文本流程图
输入：P1、B1
输出：B4；Greedy 评分
外部材料：include/nestopt/builders/greedy.hpp

[B5] Cluster
位置：2.5
父节点：B
任务：解释种子、簇增长、单节点簇合并和递归粗粒化。
子节点：无
组织关系：无
呈现层级：节
预计形式：文字、必要公式、表格或文本流程图
输入：B2、B3
输出：B5；Cluster 流程及参数
外部材料：include/nestopt/builders/random_cluster.hpp；include/nestopt/builders/common.hpp

[B6] 其他构建
位置：2.6
父节点：B
任务：解释递归划分与指定路径。
子节点：无
组织关系：无
呈现层级：节
预计形式：文字、必要公式、表格或文本流程图
输入：B2、B5
输出：B6；其他 builder
外部材料：include/nestopt/builders/random_partition.hpp；include/nestopt/builders/path.hpp

[O] Optimizer
位置：3
父节点：ROOT
任务：从单窗口求解到局部搜索、嵌套搜索、退火与种群筛选。
子节点：O1、O2、O3、O4、O5
组织关系：从单窗口求解到局部搜索、嵌套搜索、退火与种群筛选。
呈现层级：章
预计形式：文字、必要公式、表格或文本流程图
输入：B
输出：O；从单窗口求解到局部搜索、嵌套搜索、退火与种群筛选。
外部材料：当前仓库源码

[O1] Exact Optimizer
位置：3.1
父节点：O
任务：解释窗口 cost、旧 cost 上界、随机 DP 与实际 cost 的区别。
子节点：无
组织关系：无
呈现层级：节
预计形式：文字、必要公式、表格或文本流程图
输入：P1、B2
输出：O1；随机评分与 cap
外部材料：include/nestopt/optimizers/exact.hpp；include/nestopt/kernels/exact/breadth_first.hpp

[O2] Ordered Optimizer
位置：3.2
父节点：O
任务：解释树兼容叶序、区间 DP、非增性质及重复更新。
子节点：无
组织关系：无
呈现层级：节
预计形式：文字、必要公式、表格或文本流程图
输入：B2、O1
输出：O2；Ordered 递推
外部材料：include/nestopt/optimizers/ordered.hpp

[O3] NLO 包括 LO
位置：3.3
父节点：O
任务：定义窗口，在本节独立讲选根展开，再给 LO、嵌套 trial、接受和递归。
子节点：无
组织关系：无
呈现层级：节
预计形式：文字、必要公式、表格或文本流程图
输入：B3、O1
输出：O3；窗口示意、选窗公式、NLO 接受式
外部材料：include/nestopt/reference_optimizer/local.hpp；include/nestopt/reference_optimizer/nested.hpp；include/nestopt/window；include/nestopt/agent.hpp

[O4] SA
位置：3.4
父节点：O
任务：解释三子树旋转、两种能量、Metropolis、热身和逐步降温。
子节点：无
组织关系：无
呈现层级：节
预计形式：文字、必要公式、表格或文本流程图
输入：P1、B1、O1
输出：O4；rotation 示意、能量与温度公式
外部材料：include/nestopt/optimizers/rotation3.hpp；include/nestopt/reference_optimizer/annealing.hpp

[O5] Forest
位置：3.5
父节点：O
任务：解释候选复制、子优化、筛选繁殖、历史最好和每树深度与总工作量。
子节点：无
组织关系：无
呈现层级：节
预计形式：文字、必要公式、表格或文本流程图
输入：O3、O4
输出：O5；Forest 流程及工作量式
外部材料：include/nestopt/reference_optimizer/forest.hpp；source/run_forest.cpp

[S] Slicing
位置：4
父节点：ROOT
任务：说明最外层切片及切片后重新优化的组合。
子节点：S1、S2
组织关系：说明最外层切片及切片后重新优化的组合。
呈现层级：章
预计形式：文字、必要公式、表格或文本流程图
输入：O
输出：S；说明最外层切片及切片后重新优化的组合。
外部材料：当前仓库源码

[S1] 切片代价
位置：4.1
父节点：S
任务：区分单片 cost、切片数和总 cost，解释固定树上的选边准则。
子节点：无
组织关系：无
呈现层级：节
预计形式：文字、必要公式、表格或文本流程图
输入：P1
输出：S1；切片 score
外部材料：include/nestopt/slice/slice.hpp

[S2] 重复切片与优化
位置：4.2
父节点：S
任务：说明切边后再调用 optimizer，以及资源限制、自由脚和连通性变化。
子节点：无
组织关系：无
呈现层级：节
预计形式：文字、必要公式、表格或文本流程图
输入：S1、O
输出：S2；外层流程
外部材料：include/nestopt/agent.hpp；include/nestopt/slice/slice.hpp


