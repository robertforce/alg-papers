---
paper_title: Unified Heterogeneous Feature Interaction via Effective-Rank Scaling for Recommender Systems
paper_version: arXiv:2610.35318v4 (6 Nov 2026)
source_file: ../source/paper.pdf
translation_status: translation_complete
---

# 通过有效秩缩放实现统一异构特征交互的推荐系统（HiRank）——全文中文翻译

> 原文：Unified Heterogeneous Feature Interaction via Effective-Rank Scaling for Recommender Systems，arXiv:2610.35318v4，2026-11-06。
> 译稿为忠实中文版本，非摘要或评论；术语首现采用「中文（English）」，模型名、数据集名、指标缩写保留原文。图片取自原 PDF 渲染裁剪，路径相对本文件。

## 作者与单位

- Ao Zhang（张傲）—— Alibaba Group，中国浙江杭州，aozhang@zju.edu.cn
- Haochuan Li（李昊川）—— Alibaba Group，中国浙江杭州，lihaochuan.lhc@taobao.com
- Boya Du（杜博雅）—— Alibaba Group，中国浙江杭州，boya.dby@taobao.com
- Jian Yang（杨健）—— 中国人民大学，中国北京，yangjian0227@ruc.edu.cn
- Qihang Fang（方启航）—— 中国科学院自动化研究所，中国北京，fangqihang911@gmail.com
- Yulin Xu（徐玉林）—— 中国科学院自动化研究所，中国北京，xuyulincs@126.com

> 译注：中文名用字为译者的常识性推断，原文仅给出英文拼写；如与真实姓名不符以原文为准。

## 摘要

大规模工业排序模型必须在严苛的在线服务约束下，同时捕捉异构特征交互、长期用户行为与多场景依赖。现有架构通常用相互独立的模块处理序列特征与非序列特征，限制了双向信息交换；当序列信号与非序列信号呈现不同的有效秩（effective rank，eRank）时，把同构自注意力直接施加于全部语义令牌也可能效率低下；共享表示还会忽视场景特有模式，在场景之间引发负迁移（negative transfer）。本文提出 HiRank——一个通过有效秩缩放、对异构特征交互进行统一建模的多场景推荐框架。HiRank 在统一骨干网络中把门控序列注意力（gated sequential attention）与异构特征交互结合在一起，使序列表示与非序列表示之间能够双向融合。HiRank 进一步使用场景感知聚合（scenario-aware aggregation），把异构低阶令牌压缩为一个紧凑表示；再由多个相互独立的可学习投影，将完整的紧凑表示变换为多个场景感知复合令牌（composite tokens），这些令牌具有互补的全局特征视角和更均匀的信息密度，从而使高阶自注意力更有效。在工业规模数据集上的大量实验表明，该模型随参数量表现出良好的性能缩放，并在有竞争力的基线上取得一致改进。在线 A/B 测试进一步显示每用户订单数提升 2.27%。

**CCS 概念**：信息系统 → 数据挖掘；推荐系统。

**关键词**：特征交互（Feature Interaction）、大推荐模型（Large Recommendation Models）、缩放定律（Scaling Law）

## 1 引言

大规模推荐系统中的排序模型 [1, 2] 已不限于点击率（click-through rate，CTR）预估。在生产电商系统中，这些模型通常需要联合预估多个与转化相关的目标，包括购买转化率（purchase conversion rate，CVR）与加购率（add-to-cart rate）。为了预估这些目标，排序器会整合来自用户行为历史与候选商品特征的异构信号。

以往对推荐排序的研究大体沿两条并行路线推进：行为序列建模与特征交互。前者专注于从用户交互历史中提取与候选商品相关的兴趣信号，代表性进展包括 DIN [3] 的目标感知注意力、DIEN [4] 基于 GRU 的兴趣演化，以及 LONGER [5] 的高效长序列压缩。后者专注于学习跨多个字段的高维特征之间的依赖关系，这些字段涵盖用户属性、商品属性与上下文信号；这一方向的研究从因子分解机（FM）[6] 的二阶交互，发展到 DCNv2 [7] 的显式高阶特征交叉、Wukong [8] 的堆叠 FM 块，以及 RankMixer [9] 的多头令牌混合。

尽管两条路线都有进展，工业排序系统往往通过「先编码再交互」（encode-then-interact）的流水线连接这些组件：序列编码器先把用户历史压缩成固定维度的表示，再由下游交互模块将其与非序列特征结合。当这一摘要成为后续模块唯一的行为输入时，这些模块无法在同一次前向传播中直接访问事件级的序列状态以检索更多证据。

与此同时，大型基础模型 [10, 11] 的成功推动了提升推荐模型容量的努力 [12–14]。RankMixer [9] 与 OneTrans [15] 是这一方向的近期架构代表：RankMixer 把高效令牌混合与令牌专属变换结合起来以扩展异构特征交互，OneTrans 则把行为序列建模与特征交互统一进共享的 Transformer 骨干。两项研究都报告了良好的缩放行为，其性能增益通过对生产数据的离线评估和在线 A/B 测试得到展示。在 CVR 预估中，行为信号的相关性取决于候选商品，而其相对重要性随流量来源和用户群的不同而变化。鉴于购买转化反馈的稀疏性，淘宝首页 CVR 模型在全平台范围收集的、带购买反馈的用户-商品样本上训练。这一训练设定促使我们构建一个场景感知的 CVR 模型：它从全平台数据中学习可迁移的模式，同时适配目标推荐场景的特性。

本文提出 HiRank——一个多场景推荐统一框架，它把用户主行为序列的建模、长期记忆检索与异构特征交互耦合在一起。受 HSTU 系列 [16, 17] 启发，HiRank 为主序列维护显式状态（main-sequence states）用于门控序列建模，保留选定的长期行为序列作为独立记忆，并把非序列特征与池化的行为摘要组织成语义令牌。其设计在两个阶段考虑表示多样性：一是检索查询在不同用户之间的变化，二是用于后续特征交互的复合令牌的多样性。对于长期记忆检索，由相对静态的画像特征构建的查询可能集中在有限的表示方向集合内，从而限制其在不同用户间的有效维度。为了保留随行为而变化的信息，HiRank 先通过注意主序列来初始化兴趣查询（interest queries），再用所得表示从对应的长期记忆中检索证据。一条互补的候选条件通路（candidate-conditioned pathway）通过共享的门控注意力投影读取主序列，并从候选商品的视角访问同样的记忆。这些通路为与主序列状态、语义特征令牌的联合建模提供了互补的行为证据。

HiRank 通过按头令牌混合（head-wise token mixing）与令牌专属前馈变换整合这些表示。当多个块堆叠时，交互输出会同时更新主序列状态与用于后续长期检索的查询。这一反馈使不断演化的特征上下文得以引导后续的序列建模与记忆访问，在整个骨干中把行为证据提取与异构特征交互耦合起来。为了让融合后的表示适配不同推荐场景，HiRank 使用场景感知查询把最终令牌库聚合为紧凑表示。沿用 Hiformer [18] 的复合投影（composite-projection）原则，多个相互独立的可学习投影把这个完整表示变换为多个复合令牌以进行进一步的基于注意力的交互。每个复合令牌都能访问完整的聚合上下文，同时学习它的一个不同投影。这一构造旨在促进互补的表示方向，并使复合令牌之间获得更均衡的奇异值谱，为后续交互提供多样的输入。精炼后的共享表示随后被任务专属预测塔消费，用于多个与转化相关的目标。

我们的贡献有四点：

1. **统一的异构特征交互建模**。我们提出 HiRank，它在一个共享交互骨干内整合了显式主序列状态、对长期记忆的基于查询的访问，以及按语义分组的特征令牌。
2. **主序列引导的长期检索**。我们从主序列导出兴趣查询，以保留随行为而变的用户间差异，并用候选条件查询与之互补地检索长期记忆。当块堆叠时，交互输出同时更新主序列状态与检索查询，使不断演化的特征上下文能够引导后续的行为证据提取。
3. **场景感知的高秩潜在交互**。我们把场景感知聚合与完整聚合表示的复合投影相结合，构造多个复合令牌。从有效秩视角看，这一设计以多样的表示方向和均衡的谱为目标，服务后续基于注意力的交互。
4. **服务与部署**。我们在淘宝生产数据集上开展了大量实验，并把所提方法部署到服务数亿日活用户的淘宝推荐系统。结果显示每用户订单数与每用户 GMV（gross merchandise value，成交总额）都取得统计显著的提升。

## 2 相关工作

### 2.1 序列与非序列的统一建模

统一的排序架构在「哪些表示保持显式」以及「信息如何在输入类型之间流动」上各有不同。特征交互架构 [9, 18, 19] 为异构令牌提供了富有表达力的算子。以序列为中心的设计如 HSTU [16] 与 ULTRA-HSTU [17] 强调事件级处理，后者还探索了半局部注意力（semi-local attention）与面向不同行为流的独立转换器。联合建模进一步要求一种能在整个骨干中协调这些表示的架构。

一种做法是保留分离的计算流。InterFormer [20] 维护序列流与特征交互流，在双向交换选定摘要的同时，各流内部保持令牌级状态。OneTrans [15] 则把两种输入组织进同一条因果令牌流，行为令牌共享变换，异构特征令牌使用令牌专属参数；其金字塔结构逐层减少较深层需要处理的序列查询位置。查询中介（query-mediated）架构把交互集中在一小组不断演化的紧凑表示上。HyFormer [21] 分开保留行为序列，并交替进行交叉注意力解码与全局查询混合。MixFormer [22] 把特征混合与查询条件下的序列聚合耦合起来，将特征头与注意力头对齐，并通过逐层前馈变换构建序列键值状态。这些设计都允许在交互上下文演化的过程中反复访问行为证据。HiRank 采用一种分层组织：不断更新的主序列状态与按来源划分的长期记忆在共享交互骨干中扮演不同角色。

### 2.2 多场景建模

与骨干设计并行，多场景推荐研究共享模型如何适配异构的推荐上下文。它与多域学习（multi-domain learning）密切相关——后者在流量分布之间平衡共享模式与域特有特性；多任务学习（multi-task learning）则从另一个互补维度跨预测目标共享信息。基础架构包括 MMoE [23]（学习任务专属的共享专家组合）与 PLE [24]（渐进式分离共享与任务专属表示以缓解负迁移）。对于多域 CTR 预估，STAR [25] 把共享中央参数与域专属参数结合，以同时捕捉域间共性与差异。

后续方法持续改进跨域与跨任务的适配与信息共享。PEPNet [26] 用个性化先验对嵌入与隐藏表示做门控，实现多域多任务适配。M3oE [27] 通过多个专家模块与两级融合建模共有偏好、域侧面偏好与任务侧面偏好。更近期，SAF [28] 把样本重加权去相关与自适应特征及专家门控结合，解决多域多任务推荐中的虚假相关。多分布学习器 MDL [29] 把特征、场景与任务表示为令牌，让场景与任务令牌通过域感知注意力查询特征表示，并结合特征令牌交互与场景-任务融合，支持多场景多任务联合预估。HiRank 通过场景感知查询从共享的行为与非序列令牌库中选择证据来实现场景适配；聚合后的表示再被变换为多个复合令牌进行交互，然后进入任务专属预测，从而把依赖场景的证据选择与共享排序骨干连接起来。

## 3 方法

我们考虑工业电商推荐系统中的多场景排序。对每个推荐请求，排序模型为某用户评估候选商品，并联合预估多个与转化相关的结果，包括购买转化（CVR）、加购以及其他转化相关目标。用 $\mathcal{T} = \{\mathrm{cvr}, \mathrm{cart}, \ldots\}$ 表示任务集合。给定用户 $u$ 与候选商品 $i$，令 $\mathbf{F}_{u,i}$ 表示描述用户、候选商品与请求上下文的非序列特征块，令 $\mathbf{S}_u$ 表示用户的历史行为序列。任务 $t$ 的预测定义为

$$
\hat{y}^t_{u,i} = f^t_{\Theta}\!\left(\mathbf{F}_{u,i}, \mathbf{S}_u\right), \qquad t \in \mathcal{T},
\tag{1}
$$

其中 $\Theta$ 为可训练模型参数，$\hat{y}^t_{u,i}$ 估计正标签 $y^t_{u,i} = 1$（任务 $t$）的概率。训练样本采自淘宝多个流量来源，要求模型在适配场景相关特征重要性的同时捕捉共享行为模式。图 1 给出 HiRank 总览。

![图 1：HiRank 总览](../source/assets/fig-01-overview.png)

*图 1：HiRank 总览。每个块将门控主序列建模与使用主序列引导及候选条件查询的长期记忆检索耦合；按头令牌混合与逐令牌前馈变换整合异构令牌。当块堆叠时，混合后的状态引导后续的序列建模与记忆检索。场景感知查询把共享令牌聚合为紧凑表示，再投影为多个复合令牌做多头注意力。（原文 Figure 1，第 4 页）*

### 3.1 HiRank 总览

HiRank 维护四类状态：用户主序列状态（main-sequence state）、候选令牌（candidate token）、只读长期记忆（long-term memories）与语义特征令牌（semantic feature tokens）。每个块只对主序列施加受 HSTU 启发的自注意力；候选令牌通过一条参数共享的独立交叉注意力通路读取序列的键与值。更新后的状态与长期记忆读出（readouts）随后与特征令牌一起进入按头混合。一个检索查询初始化（Retrieval Query Initialization）模块在第一个 HiRank 层构造兴趣查询与候选条件检索查询；在后续层中，这些查询取自上一层检索输出经令牌混合与逐令牌前馈精炼后的表示。混合后的主序列与特征状态同样向下一层传播。混合后的序列槽、检索槽与特征槽构成下一层的初始状态，使更早发生的特征交互得以引导后续的序列建模与记忆访问。

最后一层之后，High-Rank Attention 块以场景属性为条件的查询聚合共享令牌库，再把紧凑读出投影为多个复合令牌，建模它们的交互，并把所得表示送入任务专属塔。我们还给出一个可选的用户-商品解耦（user-item decoupled）变体，用于在同一请求内的候选商品之间共享计算。

### 3.2 特征与令牌化

#### 3.2.1 语义特征令牌

非序列特征与池化行为摘要按语义分组组织，包括用户属性、商品属性与请求上下文。用 $\mathcal{G}$ 表示这些分组，对应特征令牌构造为

$$
\mathbf{F} = \mathrm{Tokenize}\left(\mathbf{F}_{u,i}, \mathbf{S}_u;\, \mathcal{G}\right).
\tag{2}
$$

每个分组内的特征块被独立投影为 $d$ 维令牌；所有分组的令牌组成 $\mathbf{F}$。我们把这些令牌划分为用户侧槽位 $\mathbf{F}_u$ 与候选侧槽位 $\mathbf{F}_i$；这两个标签只表示初始槽位分配，经过联合混合后两套槽位都可能包含跨侧信息。候选商品特征经一条独立投影初始化候选状态 $\mathbf{c}$。

#### 3.2.2 主序列与多个长期记忆

$\mathbf{S}_u$ 中的主行为序列按事件投影为 $\mathbf{S} \in \mathbb{R}^{T \times d}$，保留其事件级表示用于后续序列建模。每条选定的长期历史（如点击、加购或购买历史）被独立投影为长期记忆 $\mathbf{M}_j \in \mathbb{R}^{T_j \times d}$，并带相应的有效长度掩码。主序列状态在 HiRank 各层间更新，而长期记忆在前向传播全程保留其投影后的事件状态。记它们的集合为 $\mathbf{M} = \{\mathbf{M}_j\}_{j=1}^{J}$。检索查询在第一个 HiRank 层初始化，见下文。

### 3.3 HiRank 块

#### 3.3.1 门控序列建模

受 HSTU [16, 17] 启发，我们把用户主序列上的门控自注意力与候选到序列的交叉注意力结合。逐点聚合的注意力（pointwise aggregated attention）避免了 softmax 施加的「单位和」约束；乘性门控显式建模局部特征与聚合历史之间的交互。主序列投影为

$$
\mathbf{U}, \mathbf{V}, \mathbf{Q}, \mathbf{K} = \mathrm{Split}\left(\mathrm{Linear}(\mathrm{LayerNorm}(\mathbf{S}))\right),
\tag{3}
$$

其中 Linear 是位置共享的仿射投影，Split 把它分成四支。分裂之后，SiLU 只作用于门控分支：门控更新中的 $\mathbf{U}$ 指这个被激活的分支，而 $\mathbf{Q}, \mathbf{K}, \mathbf{V}$ 保持未激活。在有效位置上写方程、隐去头下标，注意力聚合投影后的值：

$$
\mathbf{S}' = \mathbf{S} + \mathrm{Linear}\!\left(\mathrm{LayerNorm}\!\left(\frac{\mathrm{SiLU}(\mathbf{Q}\mathbf{K}^{\top})\mathbf{V}}{N}\right) \odot \mathbf{U}\right),
\tag{4}
$$

其中 $N$ 是主序列有效位置数。主序列门控自注意力之后，候选令牌复用从块输入 $\mathbf{S}$ 投影并保留的 $\mathbf{K}, \mathbf{V}$：它自己的查询与门控替换同一计算中的序列查询与门控，残差加到 $\mathbf{c}$ 上。候选在两次注意力读取中都不提供键或值。两条通路在每个块内共享输入/输出投影和两级归一化。更新后的状态随后与长期记忆读出及特征令牌一起进入联合令牌混合。

#### 3.3.2 互补记忆检索

在第一个块中，可学习的查询令牌 $\mathbf{Q}_{\mathrm{seed}}$ 对主序列 $\mathbf{S}$ 做注意力，产生兴趣查询 $\mathbf{Q}_u$，并按记忆划分为 $\mathbf{Q}_{u,j}$。更新后的候选令牌为每条记忆初始化 $\mathbf{Q}_{i,j} = \mathbf{c}'$，堆叠为 $\mathbf{Q}_i$。这两组查询从同一条长期记忆 $\mathbf{M}_j$ 中检索互补证据：

$$
\mathbf{R}_{u,j} = \mathrm{CrossAttn}\left(\mathbf{Q}_{u,j}, \mathbf{M}_j\right), \qquad
\mathbf{R}_{i,j} = \mathrm{CrossAttn}\left(\mathbf{Q}_{i,j}, \mathbf{M}_j\right).
\tag{5}
$$

参数按通路、按块各自独立。经过联合令牌混合与逐令牌 SwiGLU 变换后，两条检索通路的更新表示成为下一个块的查询。长期记忆在整个堆叠中保持其事件表示。这一设计把持久的行为证据与不断演化的检索上下文分离，使后续块能结合更早的特征交互重新审视同样的历史。

#### 3.3.3 异构令牌交互

为便于记号，按输入类型对令牌分组，把它们沿令牌轴拼接为

$$
\mathbf{X} = \mathrm{Concat}\left(\mathbf{S}', \mathbf{R}, \mathbf{F}, \mathbf{c}'\right).
\tag{6}
$$

这里 $\mathbf{R}$ 堆叠两条检索通路在全部长期记忆上的输出，$\mathbf{F}$ 为全部语义特征令牌。沿用 TokenMixer-Large [30] 的「混合-还原」（mixing-and-reverting）设计，Mix 把跨令牌的匹配通道切片分组做按头交互，Revert 恢复原始令牌布局以保持残差更新中的对齐。独立参数化的按头 SwiGLU 之后，在还原的令牌布局中执行逐令牌 SwiGLU 变换：

$$
\mathbf{X}' = \mathbf{X} + \mathrm{Revert}\left(\mathbf{Z} + \mathrm{SwiGLU}_{\mathrm{head}}(\mathrm{Mix}(\mathbf{X}))\right),
\qquad
\mathbf{X}^{(l)} = \mathbf{X}' + \mathrm{SwiGLU}_{\mathrm{token}}(\mathrm{RMSNorm}(\mathbf{X}')) .
\tag{7}
$$

这里 $\mathbf{Z}$ 为混合后得到的令牌，$l$ 为 HiRank 块下标，$\mathbf{X}$ 为当前块内的令牌交互输入。第一阶段在每个通道组内跨令牌位置整合行为与特征证据；第二阶段用位置专属参数在每个令牌内重组通道。当块堆叠时，对应于 $\mathbf{R}$ 的更新表示成为下一个块的检索查询。

### 3.4 High-Rank Attention（高秩注意力）

High-Rank Attention 先对 $\mathbf{X}_s$ 形成场景感知表示，再对该摘要导出的复合令牌之间的交互建模。

#### 3.4.1 场景感知压缩

受 Hiformer [18] 启发，我们用复合投影从完整输入表示构造查询、键、值，以进行异构特征交互。若把这样的投影直接作用于全部骨干令牌的拼接，需要非常大的映射矩阵。HiRank 改为通过场景感知压缩降低投影输入维度：用样本的场景信息初始化场景令牌 $\mathbf{Q}_s$，并以交叉注意力聚合最后一层输出 $\mathbf{X}^{(L)}$：

$$
\mathbf{X}_s = \mathrm{CrossAttn}\left(\mathbf{Q}_s, \mathbf{X}^{(L)}\right).
\tag{8}
$$

场景令牌充当查询，$\mathbf{X}^{(L)}$ 提供键与值。把 $\mathbf{X}_s$ 展平，得到用于后续复合令牌交互的紧凑状态 $\mathbf{H}^0 \in \mathbb{R}^{d_c}$。

#### 3.4.2 异构注意力

三个独立参数化的复合投影 [18] 把压缩状态变换为查询、键与值。每个复合令牌拥有不同的投影参数，可以组合压缩状态的全部通道，从而对同一份场景感知证据做异构变换。设复合令牌数为 $N_t$，每个投影矩阵大小为 $d_c \times (N_t d_t)$，与骨干令牌数量无关。在块 $k = 0, \ldots, K-1$，投影后的令牌通过多头注意力交互：

$$
\mathbf{Q}, \mathbf{K}, \mathbf{V} = \mathrm{Reshape}\!\left(\mathrm{Split}\left(\mathrm{Linear}(\mathbf{H}^k)\right)\right), \qquad
\mathbf{H}^{k+1} = \mathbf{H}^k + \mathrm{Linear}\left(\mathrm{Concat}(\mathrm{MHA}(\mathbf{Q}, \mathbf{K}, \mathbf{V}))\right).
\tag{9}
$$

注意力建模这些复合令牌之间的依赖，残差更新把它们的交互融入紧凑预测状态。

#### 3.4.3 任务预估

任务专属 MLP 把共享状态映射为标量 logit，即 $\hat{y}^t = \mathrm{Sigmoid}(\mathrm{MLP}_t(\mathbf{H}^K))$。训练目标为

$$
\mathcal{L} = \sum_{t \in \mathcal{T}} \lambda_t \, \mathbb{E}\!\left[\mathrm{BCE}(y^t, \hat{y}^t)\right] + \mathcal{L}_{\mathrm{reg}}.
\tag{10}
$$

这里 $\lambda_t$ 为每个任务的权重，$\mathcal{L}_{\mathrm{reg}}$ 为模型参数的正则项。

### 3.5 用户-商品解耦

请求级批处理（Request-Level Batching，RLB）[31, 32] 通过在同一推荐请求的候选之间共享用户侧计算来减少冗余。受 MixFormer [22] 启发，我们给出一个可选变体：在保持用户到商品交互的同时，维护与候选无关的用户状态，如图 2 所示。

![图 2：可选的用户-商品解耦 HiRank](../source/assets/fig-02-decoupled.png)

*图 2：可选的用户-商品解耦 HiRank。用户侧处理在同一请求内共享，商品侧处理保持候选专属。蓝色与橙色分别表示用户侧与商品侧流。（原文 Figure 2，第 5 页）*

#### 3.5.1 令牌解耦

在该变体中，我们按「计算是否依赖候选商品」把骨干令牌划分为用户侧流与商品侧流。用户侧流包含主序列状态、兴趣查询检索通路的令牌，以及请求内跨候选共享的特征令牌。商品侧流包含候选令牌、以候选为条件的检索令牌，以及编码商品属性、用户-商品交叉特征或随候选变化的上下文的特征令牌。

#### 3.5.2 方向性交互

沿用 M-FALCON [16] 的计算共享原则，每层每个请求只计算一次主序列门控自注意力，并将其历史 K/V 复用于候选交叉注意力。候选查询读取这些键值，但不向用户序列写回信息。在令牌交互中，掩码按头 SwiGLU（masked head-wise SwiGLU）允许用户到商品的信息流动、同时阻断商品到用户的反馈：其升维（up）、门控（gate）与降维（down）投影采用相容的用户/商品划分，以强制如下依赖模式

$$
\mathbf{D} =
\begin{pmatrix}
1 & 0 \\
1 & 1
\end{pmatrix},
\tag{11}
$$

其中行索引输出、列索引输入，按 $(u, i)$ 顺序排列。方向性设计保留了逐层的用户到商品信息流，使候选表示能在整个骨干中融入共享的用户证据。它把计算复用扩展到行为建模与特征交互两者，在统一骨干中结合了请求级效率与候选感知的表示学习。

## 4 实验

通过离线评估与在线 A/B 测试，我们试图回答以下研究问题（RQ）。

- **RQ1：预测性能。** 在可比的稠密参数预算下，HiRank 能否在有竞争力的基线上改进 CVR 预估？
- **RQ2：消融与分析。** HiRank 的关键组件如何贡献预测质量与计算成本？有效秩在混合块、记忆检索与 High-Rank Attention 之间如何演化？
- **RQ3：缩放验证。** HiRank 块与 High-Rank Attention 的宽度、令牌长度与深度如何影响 CVR 预估质量与前向计算成本？
- **RQ4：在线 A/B 测试。** 在满足服务延迟约束的前提下，HiRank 能否在生产排序器之上提升订单与 GMV？

**表 1：近似日数据集统计。** B、M 分别表示十亿（billions）与百万（millions）。Interactions 计购买正样本数，Sparsity 为其相对曝光的比例。（原文 Table 1，第 6 页）

| 数据 | Impressions | Items | Users | Interactions | Sparsity |
| --- | --- | --- | --- | --- | --- |
| Taobao | 2.4B | 87M | 206M | 94M | 3.92% |
| Homepage | 438M | 17M | 91M | 4M | 0.92% |

![表 1：近似日数据集统计](../source/assets/table-01-dataset.png)

*表 1：近似日数据集统计。原文 Table 1，第 6 页。*

### 4.1 实验设置

#### 4.1.1 数据集

我们从淘宝全站用户交互日志构建工业规模 CVR 预估数据集，表 1 汇总其统计。购买转化预估为主任务，加购预估为辅助任务，在稀疏的转化反馈下提供额外监督。数据集覆盖主要流量来源，包括淘宝主搜（main search）与首页推荐，以及数十个较小场景。生产排序器在这些场景的合并数据上训练，以缓解购买反馈的稀疏性。

#### 4.1.2 任务与指标

离线评估聚焦 CVR 预估，加购在训练期提供辅助监督。我们报告全局 AUC、按用户分组的 AUC（grouped AUC，GAUC）、预测点击比（Predicted Click Over Click，PCOC）与相对提升（Relative Improvement，RI）。全局 AUC 度量合格测试曝光上的区分度；GAUC 按每个用户的总评估权重加权平均其 AUC，度量用户内排序质量；PCOC 越接近 1 表示预测转化与观测转化的一致性越好。遵循 DIN [3]，RI 度量全局 AUC 相对「基线对随机猜测优势」的提升：

$$
\mathrm{RI} = \left(\frac{\mathrm{AUC} - 0.5}{\mathrm{AUC}_{\mathrm{base}} - 0.5} - 1\right) \times 100\%.
\tag{12}
$$

#### 4.1.3 基线方法

我们比较两组基线。排序组：生产基线 DCNv2 + DIN（Base）用 DCNv2 [7] 做特征交互、DIN [3] 做目标感知历史聚合；RankMixer + DIN 与 Hiformer + DIN 分别把特征交互模块替换为 RankMixer [9] 与 Hiformer [18]；另含 MixFormer、OneTrans 与 HyFormer [15, 21, 22]。多任务与多场景组：Base + PLE 与 MDL [24, 29]。Base + PLE 替换生产基线的预测头，MDL 作为完整模型评估。各对比方法共享特征、历史、训练样本与调参预算。生产排序器作为运营参照。

#### 4.1.4 实现细节

所有模型使用相同的输入特征、行为历史与训练数据，超参数按验证集 CVR AUC 在可比的稠密参数预算下选择。对 HiRank，我们设令牌宽度 $d = 256$，使用 4 条长期记忆与 32 个混合头。主行为序列截断为 $T = 48$ 个事件。High-Rank Attention 块使用压缩维度 $d_c = 1536$、$N_t = 24$ 个宽度 $d_t = 256$ 的复合令牌。除非另有说明，HiRank 骨干用两层（$L = 2$），High-Rank Attention 阶段用一块（$K = 1$）。

### 4.2 RQ1：性能评估

表 2 比较离线 CVR 性能与前向计算成本。HiRank 在两个流量来源上同时取得最高 AUC 与 GAUC：相对各自最强基线，AUC 与 GAUC 在 Homepage 分别提升 0.0009 与 0.0019，在 Main Search 分别提升 0.0005 与 0.0009。HiRank 在 Homepage 上还取得最接近 1 的 PCOC。随后的消融研究考察 HiRank 各关键组件的贡献。

**表 2：性能对比。** 每个性能指标的最优结果加粗，最优基线加下划线。RI 相对 DCNv2 + DIN（Base）分别为 Homepage 与 Main Search 计算。Improv. 表示 HiRank 相对每个指标最强基线的改进（PCOC 为 $|\mathrm{PCOC}-1|$ 的下降）。Costs 报告稠密参数量（M）与每候选前向 GFLOPs。（原文 Table 2，第 6 页）

| Method | Homepage AUC ↑ | Homepage GAUC ↑ | Homepage PCOC | Homepage RI (%) ↑ | Main Search AUC ↑ | Main Search GAUC ↑ | Main Search PCOC | Main Search RI (%) ↑ | Params (M) | GFLOPs |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| DCNv2 + DIN (Base) | 0.9136 | 0.7729 | 1.1866 | 0.00 | 0.8748 | 0.6764 | 0.9770 | 0.00 | 36.98 | 0.043 |
| RankMixer [9] + DIN | 0.9143 | 0.7747 | 1.1184 | 0.17 | 0.8755 | 0.6772 | 0.9674 | 0.19 | 350.15 | 1.002 |
| Hiformer [18] + DIN | 0.9146 | 0.7752 | 1.0978 | 0.24 | 0.8754 | 0.6777 | 0.9829 | 0.16 | 392.97 | 1.243 |
| MixFormer [22] | 0.9138 | 0.7749 | 1.1268 | 0.05 | 0.8752 | 0.6754 | 1.0214 | 0.11 | 341.80 | 1.161 |
| OneTrans [15] | <u>0.9154</u> | 0.7759 | 1.1082 | <u>0.44</u> | <u>0.8759</u> | <u>0.6778</u> | 0.9896 | <u>0.29</u> | 345.40 | 1.768 |
| HyFormer [21] | 0.9148 | <u>0.7762</u> | 1.0665 | 0.29 | 0.8758 | 0.6775 | 0.9794 | 0.27 | 344.40 | 1.280 |
| Base + PLE [24] | 0.9138 | 0.7733 | <u>1.0426</u> | 0.05 | 0.8754 | 0.6770 | <u>0.9912</u> | 0.16 | 345.98 | 1.046 |
| MDL [29] | 0.9147 | 0.7744 | 1.0850 | 0.27 | 0.8756 | 0.6773 | 1.0684 | 0.21 | 343.62 | 0.990 |
| **HiRank (ours)** | **0.9163** | **0.7780** | **0.9865** | **0.65** | **0.8764** | **0.6787** | 0.9864 | **0.43** | 299.04 | 1.530 |
| Improv. | +0.0009 | +0.0019 | +0.0291 | +0.22 | +0.0005 | +0.0009 | -0.0048 | +0.13 | / | / |

![表 2：性能对比](../source/assets/table-02-performance.png)

*表 2：性能对比。原文 Table 2，第 6 页。*

与共享词表空间中的语言令牌不同，推荐特征在语义与统计性质上都高度异构。OneTrans [15] 这类统一 Transformer 架构展示了联合建模行为序列与特征交互的潜力，但其消融也表明：每层保留全部令牌可能增加计算却没有一致的性能收益。从表示角度看，单头注意力聚合满足 $\mathrm{rank}(\mathbf{A}\mathbf{V}) \le \mathrm{rank}(\mathbf{V})$，因此本身无法提高值表示的代数秩；此外，缺少残差连接与前馈变换的纯 softmax 注意力堆叠会偏向令牌均匀化 [33]。RankMixer [9] 提供了一个互补机制：高效的跨令牌通道重分组与拼接。这些考量促成了一个把注意力与令牌混合结合的统一框架，在自适应依赖建模与异构特征之间的高效信息交换之间取得平衡。

工业排序器还维护多条长期行为历史。把所有这些历史并入统一骨干的主序列，可能超出实际的计算与服务延迟预算。在候选感知检索之外，我们从主行为序列导出用户兴趣查询，以提供互补的兴趣视角。这一选择利用了主序列中保留的细粒度行为上下文，缓解了由聚合画像统计带来的信息压缩，为兴趣检索提供了更丰富的基础。最后，High-Rank Attention 可视为一种场景专属表示学习机制，在概念上与 PLE [24] 的共享与特化原则相关：它从一份共同的场景感知压缩表示生成多个复合投影，让注意力在已经融合异构信息的、学习到的潜在视角上运作；异构注意力再对这些视角建模高阶交互。我们的实验结果进一步支持了这一设计的有效性。

### 4.3 RQ2：消融与分析

#### 4.3.1 消融研究

我们做消融研究来量化 HiRank 关键组件的贡献。表 3 汇总以下变体。**行为建模变体**：i) 用 DIN 式目标注意力替换门控注意力（作用于主行为序列）；ii) 用仅以候选商品为条件的 DIN 式目标注意力替换互补检索（作用于同样的长期历史）。**交互变体**：i) 同时移除令牌交互（令牌混合与逐令牌 SwiGLU）与 High-Rank Attention，把序列、检索与特征表示直接送入预测 MLP；ii) 移除令牌交互但保留 High-Rank Attention 及其后的预测模块；iii) 保留完整 HiRank 块但移除 High-Rank Attention，骨干输出直接送入预测 MLP。如表 3 所示，完整 HiRank 在全部受评变体中取得最优 AUC 与 GAUC。把门控注意力或互补检索换成 DIN 式注意力会降低两项指标，支持了建模序列依赖与访问互补长期证据的价值。移除令牌交互或 High-Rank Attention 也使性能下降，二者同时移除造成最大降幅：AUC 下降 0.0020、GAUC 下降 0.0049。这些结果突出了行为建模与异构特征交互在 CVR 预估中的互补作用。

**表 3：HiRank 不同组件的消融研究。** “w/o” 为 “without” 的缩写。前两个变体以 DIN 式注意力替换对应的 HiRank 模块。每个性能指标的最优结果加粗。（原文 Table 3，第 7 页）

| Method | CVR AUC | CVR GAUC |
| --- | --- | --- |
| w/o Gated Attention | 0.9160 | 0.7762 |
| w/o Complementary Retrieval | 0.9159 | 0.7759 |
| w/o Token Interaction & High-Rank Attention | 0.9143 | 0.7731 |
| w/o Token Interaction | 0.9158 | 0.7771 |
| w/o High-Rank Attention | 0.9154 | 0.7769 |
| **Full HiRank** | **0.9163** | **0.7780** |

![表 3：消融研究](../source/assets/table-03-ablation.png)

*表 3：HiRank 不同组件的消融研究。原文 Table 3，第 7 页。*

#### 4.3.2 有效秩分析

受 RankElastor [34] 启发，我们用熵有效秩（entropy effective rank）[35] 刻画谱变化。对一个非零、按列中心化的表示矩阵 $\mathbf{A}$，令 $\sigma_j$ 表示其正奇异值：

$$
\mathrm{eRank}(\mathbf{A}) = \exp\!\left(-\sum_j p_j \log p_j\right), \qquad p_j = \frac{\sigma_j}{\sum_r \sigma_r}.
\tag{13}
$$

每个被记录的张量沿其前导维度展平、独立下采样至不超过 256 行，并按列中心化。为了考察 HiRank 在保持表示多样性的同时整合异构证据的方式，我们在关键阶段分析基于熵的有效秩。

图 3 报告 354 个对齐训练步上的池化 eRank 分布。两个完整混合块之后，主序列表示的平均 eRank 更高：分别从 96.51 升至 112.80、从 128.36 升至 134.80。对用户长期记忆检索，检索所得表示的平均 eRank 也高于输入查询：从 24.52 升至 54.88。这些偏移表明相应表示在我们的池化诊断下具有更大的谱多样性。对后续高阶交互，独立参数化的稠密投影把场景感知紧凑状态变换为复合令牌，使每个令牌都能利用状态的全部通道。在完整 High-Rank Attention 块上，平均 eRank 从 228.58 变为 224.09，相对下降 1.96%。这一小幅下降与「在交互精炼过程中大体保留紧凑状态的谱多样性」相一致。综上，这些观察支持 HiRank 的设计：通过混合与记忆检索丰富表示，同时把后续高阶交互中的谱多样性损失控制在有限范围内。

![图 3：354 个对齐训练步上的池化 eRank](../source/assets/fig-03-erank.png)

*图 3：354 个对齐训练步上的池化 eRank：(a)(b) 混合块；(c) 记忆检索；(d) High-Rank Attention。虚线标记均值。（原文 Figure 3，第 8 页）*

### 4.4 RQ3：缩放验证

图 4 对 HiRank 块的 $(d, T, L)$ 与 High-Rank Attention 的 $(d_t, N_t, K)$ 独立变化宽度、长度与深度并固定其他设置。测试 $d \in \{128, 256, 384\}$、$T \in \{24, 48, 96\}$、$d_t \in \{128, 256, 1024\}$、$N_t \in \{12, 24, 96\}$、$L, K \in \{1, 2, 4\}$。横轴为估计的全模型每候选前向矩阵 GFLOPs。参照配置为 $(d, T, L) = (256, 48, 2)$ 与 $(d_t, N_t, K) = (256, 24, 1)$，即 1.530 GFLOPs。对 HiRank 块，序列长度在受测配置中对 AUC 影响最大（$T = 96$：+0.23 pp；$T = 24$：−0.51 pp），而增加宽度或深度最多带来 +0.06 pp。对 High-Rank Attention，复合令牌宽度与数量都有贡献：在可比成本下，$d_t = 1024$ 与 $N_t = 96$ 分别带来 +0.08 与 +0.05 pp 的 AUC 增益，$K = 4$ 带来 +0.06 pp。

![图 4：(a) HiRank 块与 (b) High-Rank Attention 的缩放研究](../source/assets/fig-04-scaling.png)

*图 4：(a) HiRank 块与 (b) High-Rank Attention 的缩放研究。（原文 Figure 4，第 8 页）*

### 4.5 RQ4：在线 A/B 测试

我们在淘宝首页流量上对生产排序器开展在线 A/B 测试，使用持久的用户级随机化并固定非排序策略。Orders/u（每用户订单数）为主要结果指标，GMV/u 使用同样的分配用户分母与观察窗口。资格判定在随机化之前完成，两项指标都包含被分配但此后无订单的用户。如表 4 所示，相对生产基线，HiRank 使 PV、Orders/u、GMV/u 与 DAC 分别提升 0.45%、2.27%、2.86% 与 2.13%。这些增益表明每用户成交结果改善，同时每日购买用户数增加。

我们进一步观察到：点击首页推荐的用户数增加 0.85%，每千次曝光订单数增加 1.81%。这些额外增益表明 HiRank 的收益同时延伸到用户参与度与转化效率。

**表 4：在线 A/B 结果：HiRank vs. 生产基线。** 数值为相对变化（%）。DAC 表示每日独立购买用户数。* 表示 $p < 0.05$，** 表示 $p < 0.01$。（原文 Table 4，第 8 页）

| Scenario | PV | Click UV | Orders/u | GMV/u | DAC |
| --- | --- | --- | --- | --- | --- |
| Homepage | +0.45% | +0.85%* | +2.27%** | +2.86%* | +2.13%** |

![表 4：在线 A/B 结果](../source/assets/table-04-online.png)

*表 4：在线 A/B 结果：HiRank vs. 生产基线。原文 Table 4，第 8 页。*

## 5 结论

我们提出 HiRank——一个把多行为序列建模与异构特征交互结合的多场景推荐统一框架。其骨干迭代更新主序列状态与互补的长期检索查询，使特征上下文得以引导后续行为建模。场景感知聚合与复合投影进一步构造互补的潜在视角以供高阶交互。消融研究支持关键组件的互补作用；有效秩诊断刻画了表示多样性；缩放实验显示了更长序列与更大模型容量带来的收益。用户-商品解耦变体支持请求内跨候选复用用户侧计算。该方法已成功部署于淘宝首页信息流，离线评估与在线 A/B 测试均显示其优于生产基线。

## 参考文献

1. Shuai Li, Yasin Abbasi-Yadkori, Branislav Kveton, S. Muthukrishnan, Vishwa Vinay, and Zheng Wen. 2018. Offline Evaluation of Ranking Policies with Click Models. In *KDD 2018*. ACM, 1685–1694.
2. Paul Covington, Jay Adams, and Emre Sargin. 2016. Deep Neural Networks for YouTube Recommendations. In *RecSys 2016*. ACM, 191–198. doi:10.1145/2959100.2959190
3. Guorui Zhou, Xiaoqiang Zhu, Chengru Song, Ying Fan, Han Zhu, Xiao Ma, Yanghui Yan, Junqi Jin, Han Li, and Kun Gai. 2018. Deep Interest Network for Click-Through Rate Prediction. In *KDD 2018*. ACM, 1059–1068.
4. Guorui Zhou, Na Mou, Ying Fan, Qi Pi, Weijie Bian, Chang Zhou, Xiaoqiang Zhu, and Kun Gai. 2019. Deep Interest Evolution Network for Click-Through Rate Prediction. In *AAAI 2019*. AAAI Press, 5941–5948.
5. Zheng Chai, Qin Ren, Xijun Xiao, et al. 2025. LONGER: Scaling Up Long Sequence Modeling in Industrial Recommenders. In *RecSys '25*. ACM, 247–256. doi:10.1145/3705328.3748065
6. Steffen Rendle. 2010. Factorization Machines. In *ICDM 2010*. IEEE, 995–1000. doi:10.1109/ICDM.2010.127
7. Ruoxi Wang, Rakesh Shivanna, Derek Z. Cheng, Sagar Jain, Dong Lin, Lichan Hong, and Ed H. Chi. 2021. DCN V2: Improved Deep & Cross Network and Practical Lessons for Web-scale Learning to Rank Systems. In *The Web Conference 2021*. ACM, 1785–1795.
8. Buyun Zhang, Liang Luo, Yuxin Chen, et al. 2024. Wukong: Towards a Scaling Law for Large-Scale Recommendation. In *ICML 2024*, PMLR 235, 59421–59434.
9. Jie Zhu, Zhifang Fan, Xiaoxie Zhu, et al. 2025. RankMixer: Scaling Up Ranking Models in Industrial Recommenders. In *CIKM 2025*. ACM, 9 pages. doi:10.1145/3746252.3761507
10. OpenAI. 2023. GPT-4 Technical Report. arXiv:2303.08774 [cs.CL].
11. Robin Rombach, Andreas Blattmann, Dominik Lorenz, Patrick Esser, and Björn Ommer. 2022. High-Resolution Image Synthesis With Latent Diffusion Models. In *CVPR 2022*. IEEE, 10684–10695. doi:10.1109/CVPR52688.2022.01042
12. Wei Guo, Hao Wang, Luankang Zhang, et al. 2024. Scaling New Frontiers: Insights into Large Recommendation Models. arXiv:2412.00714 [cs.IR].
13. Chunqi Wang, Bingchao Wu, Zheng Chen, Lei Shen, Bing Wang, and Xiaoyi Zeng. 2025. Scaling Transformers for Discriminative Recommendation via Generative Pretraining. In *KDD '25*. ACM, 2893–2903. doi:10.1145/3711896.3737117
14. Gaowei Zhang, Yupeng Hou, Hongyu Lu, Yu Chen, Wayne Xin Zhao, and Ji-Rong Wen. 2024. Scaling Law of Large Sequential Recommendation Models. In *RecSys '24*. ACM, 444–453. doi:10.1145/3640457.3688129
15. Zhaoqi Zhang, Haolei Pei, Jun Guo, Tianyu Wang, Yufei Feng, Hui Sun, Shaowei Liu, and Aixin Sun. 2026. OneTrans: Unified Feature Interaction and Sequence Modeling with One Transformer in Industrial Recommender. arXiv:2510.26104 [cs.IR]. Accepted at The Web Conference 2026.
16. Jiaqi Zhai, Lucy Liao, Xing Liu, Yueming Wang, Rui Li, Xuan Cao, Leon Gao, Zhaojie Gong, Fangda Gu, Michael He, Yinghai Lu, and Yu Shi. 2024. Actions Speak Louder than Words: Trillion-Parameter Sequential Transducers for Generative Recommendations. In *ICML 2024*, PMLR 235, 58484–58509.
17. Qin Ding, Kevin Course, Linjian Ma, et al. 2026. Bending the Scaling Law Curve in Large-Scale Recommendation Systems. arXiv:2602.16986 [cs.IR].
18. Huan Gui, Ruoxi Wang, Ke Yin, Long Jin, Maciej Kula, Taibai Xu, Lichan Hong, and Ed H. Chi. 2023. Hiformer: Heterogeneous Feature Interactions Learning with Transformers for Recommender Systems. arXiv:2311.05884 [cs.IR].
19. Mingming Ha, Guanchen Wang, Linxun Chen, et al. 2026. UniMixer: A Unified Architecture for Scaling Laws in Recommendation Systems. arXiv:2604.00590 [cs.IR].
20. Zhichen Zeng, Xiaolong Liu, Mengyue Hang, et al. 2024. InterFormer: Effective Heterogeneous Interaction Learning for Click-Through Rate Prediction. arXiv:2411.09852 [cs.IR].
21. Yunwen Huang, Shiyong Hong, Xijun Xiao, et al. 2026. HyFormer: Revisiting the Roles of Sequence Modeling and Feature Interaction in CTR Prediction. arXiv:2601.12681 [cs.IR].
22. Xu Huang, Hao Zhang, Zhifang Fan, et al. 2026. MixFormer: Co-Scaling Up Dense and Sequence in Industrial Recommenders. In *KDD 2026*. ACM, 10 pages. doi:10.1145/3770855.3818447
23. Jiaqi Ma, Zhe Zhao, Xinyang Yi, Jilin Chen, Lichan Hong, and Ed H. Chi. 2018. Modeling Task Relationships in Multi-task Learning with Multi-gate Mixture-of-Experts. In *KDD 2018*. ACM, 1930–1939.
24. Hongyan Tang, Junning Liu, Ming Zhao, and Xudong Gong. 2020. Progressive Layered Extraction (PLE): A Novel Multi-Task Learning (MTL) Model for Personalized Recommendations. In *RecSys 2020*. ACM, 269–278. doi:10.1145/3383313.3412236
25. Xiang-Rong Sheng, Liqin Zhao, Guorui Zhou, et al. 2021. One Model to Serve All: Star Topology Adaptive Recommender for Multi-Domain CTR Prediction. In *CIKM 2021*. ACM, 4104–4113. doi:10.1145/3459637.3481941
26. Jianxin Chang, Chenbin Zhang, Yiqun Hui, Dewei Leng, Yanan Niu, Yang Song, and Kun Gai. 2023. PEPNet: Parameter and Embedding Personalized Network for Infusing with Personalized Prior Information. In *KDD 2023*. ACM, 3795–3804. doi:10.1145/3580305.3599884
27. Zijian Zhang, Shuchang Liu, Jiaao Yu, et al. 2024. M3oE: Multi-Domain Multi-Task Mixture-of Experts Recommendation Framework. In *SIGIR 2024*. ACM, 893–902. doi:10.1145/3626772.3657686
28. Ke Fei, Da Luo, Kangyi Lin, Zibin Zhang, and Jingjing Li. 2026. Stable and Adaptive Fusion for Multi-domain Multi-task Recommendation. *Proceedings of the AAAI Conference on Artificial Intelligence* 40, 17 (2026), 14720–14728. doi:10.1609/aaai.v40i17.38491
29. Shanlei Mu, Yuchen Jiang, Shikang Wu, et al. 2026. MDL: A Unified Multi-Distribution Learner in Large-scale Industrial Recommendation through Tokenization. arXiv:2602.07520 [cs.IR].
30. Yuchen Jiang, Jie Zhu, Xintian Han, et al. 2026. TokenMixer-Large: Scaling Up Large Ranking Models in Industrial Recommenders. arXiv:2602.06563 [cs.IR].
31. Lin Guan, Jia-Qi Yang, Zhishan Zhao, et al. 2025. Make It Long, Keep It Fast: End-to-End 10k-Sequence Modeling at Billion Scale on Douyin. arXiv:2511.06077 [cs.LG].
32. Liang Guo, Wei Li, Lucy Liao, et al. 2025. Request-Only Optimization for Recommendation Systems. arXiv:2508.05640 [cs.IR].
33. Yihe Dong, Jean-Baptiste Cordonnier, and Andreas Loukas. 2021. Attention is not all you need: pure attention loses rank doubly exponentially with depth. In *ICML 2021*, PMLR 139, 2793–2803.
34. Guoming Li, Shangyu Zhang, Junwei Pan, et al. 2026. Expand More, Shrink Less: Shaping Effective-Rank Dynamics for Dense Scaling in Recommendation. arXiv:2605.23191 [cs.LG]. Accepted at KDD 2026.
35. Olivier Roy and Martin Vetterli. 2007. The Effective Rank: A Measure of Effective Dimensionality. In *EUSIPCO 2007*. EURASIP, Poznan, Poland, 606–610.
