# 尺度不变架构下神经网络的鲁棒训练（中文全译）

**Robust Training of Neural Networks using Scale Invariant Architectures**

> 译自 arXiv:2202.00980v2（ICML 2022）· Zhiyuan Li（Princeton University）与 Google Research 合作完成（完整作者名单见原文首页）
>
> 译注：正文为原文第 1–13 页；第 13–16 页 References 保留英文原文；第 17–36 页为附录 A–G。插图取自原文，图片路径相对本文件。

## 摘要

与 SGD 不同，ADAM 等自适应梯度方法（adaptive gradient methods）能够稳健地训练现代深度网络，尤其是大型语言模型。然而，使用自适应性不仅带来额外的内存开销，还引出一个根本性问题：SGD 这类非自适应方法能否享受同样的好处？在本文中，我们对这一问题给出了肯定的答案，提出的通用方案可以同时实现稳健且节省内存的训练：(1) 修改网络结构，使其具有尺度不变（scale invariant）性，即参数的尺度不影响网络的输出；(2) 使用 SGD 加权重衰减（weight decay）进行训练；(3)（可选）按权重范数乘以 $\sqrt{2\lambda/\eta}$ 的比例对全局梯度范数进行裁剪，其中 $\eta$ 是学习率（learning rate），$\lambda$ 是权重衰减。我们证明了这一通用方法对参数和损失的重新缩放是稳健的：其收敛（convergence）速度只对初始化尺度和损失尺度呈对数依赖，而标准 SGD 在许多初始化下甚至可能不收敛。依照我们的方案，我们设计了一个尺度不变版本的 BERT，称为 SIBERT，它仅用朴素 SGD 训练，就能在下游任务上取得与 ADAM 等自适应方法训练的 BERT 相当的性能。

## 1 引言

Transformer 等神经架构是现代机器学习应用的基石。然而，训练它们十分困难，常常导致训练不稳定（Liu et al., 2020; Zhang et al., 2020b）。为了实现稳定训练，通常需要自适应且经过仔细调节的学习率。然而，这一问题的原因尚不十分清楚，也缺乏形式化的处理。在本文中，我们假设这种行为的一个主要原因是网络的 $k$ 次齐次（k-homogeneous）性（$k \ge 2$），即当网络参数被缩放 $s$ 倍时，网络输出被缩放 $s^k$ 倍的性质。为说明这一点，我们考察下面这个具有启发性的玩具模型。

**例 1.1.** 考虑在一维不可分（non-separable）数据 $\{z_i, y_i\}_{i=1}^n \in (\mathbb{R} \times \{\pm 1\})^n$ 上的逻辑回归。损失定义为 $L(x_1, \ldots, x_{2k}) = \tilde{L}(X) := -\sum_{i=1}^n \ln(1 + e^{-z_i y_i X})$，其中 $X = x_1 \ldots x_{2k}$，$k \ge 2$。

> 脚注（第 1 页）：\* 本工作完成于 Google Research New York（Work done at Google Research New York）。

由于 $\tilde{L}$ 关于 $X$ 是凸的且光滑度（smoothness）有界，存在与任何初始化无关的步长，使 GD 能够收敛到最优解。与此形成鲜明对比的是，具有 $2k$ 次齐次结构的重参数化损失 $L(x_1, \ldots, x_{2k})$ 并不具备这种良好的稳定性——学习率必须根据初始化来调节。特别地，当 $\eta \ge \frac{2}{|\nabla\tilde{L}(X(0))|}(X(0))^{\frac{1}{k}-1}$ 且 $X(0) > X^*$（其中 $X^* > 0$ 是全局极小值点）时，若所有 $x_i$ 被初始化为相同值，则 $X(t)$ 将单调增大并爆炸。

我们请读者参阅附录 B 以获得对这一例子的形式化论证。在上面的例子中，优化的成败对学习率的正确选取非常敏感，而该学习率依赖于初始化。此外，一旦范数因过大的梯度更新而爆炸，训练便无法恢复。

在上面的一维例子中，仍然可以通过依赖初始点的密集网格搜索找到一个较小的可行学习率；然而，当 $k$ 次齐次结构具有不均衡的初始化时，情况可能变得更糟，如下例所示。

**例 1.2.** 考虑用梯度下降求解低秩矩阵分解（low-rank matrix decomposition）。设 $L(A, B) = \frac{1}{2}\left\|AB^{\top} - Y\right\|_2^2$，其中 $A, B \in \mathbb{R}^{d \times r}$ 均以独立同分布高斯初始化，协方差满足 $\sigma_A^2 \gg \sigma_B^2 \approx \sigma_A^{-2}$，$Y \in \mathbb{R}^{d \times d}$，且 $d \gg r$。

求解这一优化问题需要 $A$ 和 $B$ 分别学习 $Y$ 的列空间和行空间，但不均衡的初始化会迫使学习率足够小以使 $B$ 不发生爆炸，从而 $A$ 几乎被冻结。为看清这一点，注意在 GD 的标准收敛分析中，我们需要学习率小于 $2/\left\|\nabla^2 L\right\|$ 才能保证下降引理（Descent Lemma）成立，即损失在单步中下降。这里，关于 $A$ 的光滑度（固定 $B$）是 $\lambda_{max}(BB^T)$，而关于 $B$ 的光滑度（固定 $A$）是 $\lambda_{max}(AA^T)$。因此，学习率至多为 $O\left(\frac{1}{\sigma_A^2}\right)$，但 $A$ 的梯度量级仅为 $O(\sigma_B)$，导致 $A$ 学习列空间非常缓慢。具体地，当 $d = 1$、$Y = 0$ 且任意 $r \ge 1$ 时，选择 $\eta > \frac{4}{\|\nabla_B^2 L\|}$ 将使 GD 可证明地爆炸（Lewkowycz et al., 2020）。

类似的问题也可能出现在深度神经网络中，因为 $k$ 次齐次结构相当常见。例如，Liu et al. (2020) 指出梯度范数随深度变化，且不存在对所有层全局最优的单一学习率。为此，人们不得不求助于 ADAM 等自适应方法来处理深度网络的 $k$ 次齐次结构，从而实现其稳健训练。然而，这不仅以更高的内存开销为代价，也引出了我们关心的关键问题：

*像 SGD 这样的非自适应方法能否在没有训练不稳定的情况下实现快速而稳健的收敛？*

回答这一问题，需要我们先定义稳健性（robustness）的概念。在本文中，我们主要追求三个方面的稳健性，即防止：参数爆炸（例如由频繁的大梯度更新导致）、训练进展缓慢（例如由损失平台期导致），以及损失爆炸或尖峰（例如由可能不频繁的大幅值更新导致）。在本文中，我们提出一个简单却强有力的通用方法来实现这种快速而稳健的收敛。在高层次上，我们的稳健训练方案包含三个关键要素：

1. 设计架构层面的尺度不变性，从而改善训练稳定性并防止参数爆炸。我们证明，通过在架构中使用尺度不变性（即让网络成为 0 次齐次的），可以在参数范数较大时有效控制梯度更新。
2. 使用带权重衰减的 SGD 进行训练，其中启用权重衰减可以在损失和初始化被重新缩放时改善训练效率。虽然尺度不变性防止了参数爆炸，但训练收敛强烈依赖于初始化尺度和学习率，这在参数和初始化被重新缩放时可能使训练低效。使用带权重衰减的 SGD 可以规避这一问题。
3. 使用一种新颖的相对全局裁剪（Relative Global Clipping）来防止训练损失出现尖峰并提升整体收敛速度。尽管架构中的尺度不变性已经保证了训练稳定性，但它并不能防止严重的非单调损失爆炸。通过使用一种新的全局裁剪方法，我们证明可以有效防止这类损失爆炸。

我们证明，这一出奇简单的训练方案不仅可以比自适应方法更节省内存，还能实现稳健训练。基于上述背景，我们列出本文的主要贡献如下。

- 在第 3 节中，我们提出一种新的通用方案，利用 (1) 尺度不变架构；(2) SGD+WD 训练；(3) 一种称为相对全局裁剪（Relative Global Clipping）的新颖裁剪规则来裁剪更新，实现节省内存的稳健训练。依照该方案，我们设计了 BERT 的一个新变体，称为尺度不变 BERT（Scale Invariant BERT, SIBERT）。
- 在第 4.1 节和第 4.2 节中，我们证明了 GD 和 SGD 在尺度不变损失上到近似一阶点的收敛速率。我们证明 SGD+WD 匹配标准速率，甚至在不知道损失光滑度的情况下也是如此，并且对初始化或损失的尺度是稳健的。
- 在第 4.3 节中，我们通过一种新颖的分析证明带相对全局裁剪的 SGD+WD 具有更好的参数范数收敛性。在裁剪不会给期望梯度带来太多偏差的假设下，我们证明了与 SGD+WD 类似的收敛结果。
- 在第 5 节的实证分析中，我们证明使用简单 SGD 训练的 SIBERT 可以达到与使用 ADAM 训练的标准 BERT 相当的性能。此外，我们还验证了理论结论。据我们所知，这是 BERT 类模型首次使用朴素 SGD 得到有效训练。

## 2 相关工作与背景

关于神经网络中自适应方法与尺度不变性的文献十分庞大，因此我们只讨论与本文最相关的工作。

**自适应方法与裁剪方法。** 自适应学习率早已被研究过（Polyak, 1987）。在机器学习中，自适应学习率因 ADAGRAD 而普及，它尤其受益于稀疏的随机梯度（Duchi et al., 2011）。受 ADAGRAD 启发，深度学习界提出了若干自适应方法，如 ADAM、RMSPROP 及其变体（Kingma & Ba, 2015; Tieleman & Hinton, 2012; Reddi et al., 2019; You et al., 2020; Shazeer & Stern, 2018）。这些方法对许多深度学习应用的成功至关重要（Vaswani et al., 2017; Devlin et al., 2018; Raffel et al., 2019）。若干工作研究了自适应方法在深度学习场景中的好处（例如 Liu et al. (2020); Zhang et al. (2020b)）。然而，如前所述，这些好处以计算和内存效率为代价。Anil et al. (2019) 提出了 ADAGRAD 的一个变体，自适应所需的参数更少，但仍需要动量。ADAFACTOR（Shazeer & Stern, 2018）去掉了动量并使用少得多的自适应参数，但对大型模型而言，ADAFACTOR 仍需要动量来保证训练稳定性（Chowdhery et al., 2022）。我们的方法还与归一化梯度下降和投影梯度下降相关，后者已在拟凸和非凸场景中被研究过（例如见 Hazan et al. (2015); Levy (2016); Huang et al. (2017)）。然而，这些方法取得的成功非常有限。

基于裁剪的优化方法，尤其是梯度裁剪，被广泛用于深度学习应用中以改善训练稳定性或保证隐私（Pascanu et al., 2013; Chen et al., 2020; Zhang et al., 2020a）。这些方法通常使用一个常数阈值在更新前裁剪梯度。然而，选取这一阈值很困难，需要仔细调节。裁剪方法的自适应变体部分缓解了这一问题，且与自适应方法密切相关（Zhang et al., 2020b）；然而，它们同样带来额外的计算和内存成本。

**深度网络中的尺度不变性。** 各类归一化方案是深度学习中尺度不变性的主要来源，例如 BatchNorm（Ioffe & Szegedy, 2015）、LayerNorm（Ba et al., 2016）、Weight Normalization（Salimans & Kingma, 2016）、GroupNorm（Wu & He, 2018）、InstanceNorm（Ulyanov et al., 2016）。归一化带来的尺度不变性使 GD 和 SGD 能从任意初始化、以任意学习率收敛到驻点，速率分别为 $O(T^{-1/2})$ 和 $\tilde{O}(T^{-1/4})$（Arora et al., 2018）。SGD、尺度不变性与权重衰减之间的相互作用也得到了充分研究。已有工作表明，对归一化网络，权重衰减的作用可以被学习率调度取代（Hoffer et al., 2018; Zhang et al., 2018）。Li & Arora (2019) 对尺度不变损失形式化地建立了 SGD+WD 与采用指数递增学习率调度的 SGD 之间的等价性。Van Laarhoven (2017) 首先针对归一化网络提出了有效学习率（effective LR）的概念 $\eta/\|\boldsymbol{x}\|_2^2$，并证明 $\|\boldsymbol{x}\|_2^4$ 的唯一驻点值与 $\lambda/\eta$ 成正比，其中 $\eta$ 是学习率，$\lambda$ 是权重衰减。Li et al. (2020) 通过将 SGD 建模为随机微分方程，证明了参数范数总会收敛到上述值。Wan et al. (2020) 直接证明了 SGD+WD 的参数范数收敛到同一值，但仅在期望意义下。

### 2.1 预备知识

本节给出尺度不变函数的定义及其若干有用性质。对 $\boldsymbol{x} \in \mathbb{R}^d$，我们定义 $\bar{\boldsymbol{x}} := \frac{\boldsymbol{x}}{\|\boldsymbol{x}\|_2}$。我们称一个函数是 $C^k$ 的，当且仅当它 $k$ 阶连续可微。

**定义 2.1.** 给定一个锥 $U \subset \mathbb{R}^d$，我们称函数 $f: U \to \mathbb{R}$ 是（正）$k$ 次齐次的（(positively) k-homogeneous）或具有 $k$ 次齐性（homogeneity of degree k），如果对任意 $c > 0$ 和 $x \in U$，有 $f(cx) = c^k f(x)$。我们称一个函数是尺度不变的，当且仅当它是 0 次齐次的。

下面给出齐次函数导数的若干有用性质。

**定理 2.2（欧拉齐次函数定理）.** 对任意 $k$ 次齐次的 $C^1$ 函数 $f$，有 $\langle \nabla f(x), x \rangle = k f(x)$。

**引理 2.3.** 对任意 $k$ 次齐次的 $C^l$ 函数 $f$，$\nabla^l f$ 是 $k - l$ 次齐次的。

**引理 2.4（等价缩放）.** 下列性质成立（并可推广到随机损失）：

1. 对任意损失 $L$、学习率 $\eta$、权重衰减 $\lambda$ 和初始化 $x(0)$，重新缩放 $(L, \eta, \lambda, x(0)) \to (cL, \eta/c, c\lambda, x(0))$ 不改变 GD 迭代 $x(t)$（对任意 $t \ge 0$）。
2. 对任意尺度不变损失 $L$、学习率 $\eta$、权重衰减 $\lambda$ 和初始化 $x(0)$，重新缩放 $(L, \eta, \lambda, x(0)) \to (L, c^2\eta, \lambda/c^2, cx(0))$ 不改变 GD 迭代 $x(t)$ 的方向（对任意 $t \ge 0$）。（见 Li & Arora (2019) 中的引理 2.4）

**1.** 对任意损失 $L$、学习率 $\eta$、权重衰减 $\lambda$ 与初始化 $\boldsymbol{x}(0)$，重标定 $(L, \eta, \lambda, \boldsymbol{x}(0)) \to (cL, \eta/c, c\lambda, \boldsymbol{x}(0))$ 不会改变 GD 迭代点 $\boldsymbol{x}(t)$，对任意 $t \geq 0$。

**2.** 对任意尺度不变损失（scale invariant loss）$L$、学习率 $\eta$、权重衰减（weight decay）$\lambda$ 与初始化 $\boldsymbol{x}(0)$，重标定 $(L, \eta, \lambda, \boldsymbol{x}(0)) \to (L, c^2\eta, \lambda/c^2, c\boldsymbol{x}(0))$ 不会改变 GD 迭代点 $\boldsymbol{x}(t)$ 的方向，对任意 $t \geq 0$。（见 Li & Arora (2019) 中的引理 2.4）

## 3 方法（Methods）

在本节中，我们对鲁棒且节省显存的网络训练方案给出更详细的描述。该方案包含三个组成部分：(1) 尺度不变（scale invariant）架构（第 3.1 节）；(2) 带权重衰减的 SGD（SGD with Weight Decay，第 3.2 节）；以及可选的 (3) 相对全局裁剪（Relative Global Clipping）（第 3.3 节与算法 1）。

**算法 1 $\sqrt{C}$-裁剪 SGD + WD（$\sqrt{C}$-Clipped SGD + WD）**

```text
输入：总步数 T；尺度不变损失 {L_t}_{t≥1}；初始化 x(0)；学习率 η；权重衰减 λ；
      裁剪因子 C > 1（C = ∞ ⇔ 不裁剪）。
for t = 0 to T − 1 do
    N_t ← min{ sqrt(2Cλ/η) · ‖x(t)‖₂ , ‖∇L_t(x(t))‖₂ }.
    x(t+1) ← (1 − ηλ)·x(t) − η·N_t·∇L_t(x(t)) / ‖∇L_t(x(t))‖₂.
end for
```

### 3.1 设计尺度不变架构

我们首先回顾一种在神经网络中引入尺度不变性的方法，该方法由 Li & Arora (2019) 提出。将神经网络的计算视为一张有向图，其高层次思想是确保到达同一节点的不同边具有相同的齐次度（homogeneity degree）。例如，在一个 RESNET 残差块（residual block）中，仿射变换的输出被加回到来自上一层的输入 $z$ 上，得到 $z + \mathrm{Aff}(z)$。此时若将网络的所有参数缩放 $c$ 倍，则 $z$ 与 $\mathrm{Aff}(z)$ 应具有相同的齐次度，并同样按 $c^k$ 缩放。否则网络就不再是齐次的，因而也不可能尺度不变。

在本文中，我们运用上述设计理念，为 BERT (Devlin et al., 2018)——一个基于 transformer 的模型——构建尺度不变版本。Transformer 有两个需要被改造为尺度不变的主要构件——残差块与注意力（Attention）Vaswani et al. (2017)。对于残差块，Li & Arora (2019) 已经展示了如何使 PreNorm 与 PostNorm 两种版本的 RESNET 均尺度不变（更多细节见其论文附录）。在本文中，我们采用其 PreNorm 变体（见图 5）。此外，我们为 transformer 中的注意力块设计了一种新颖的尺度不变版本，如下所述。

**尺度不变注意力（Scale Invariant Attention）：** 回顾标准自注意力块对给定输入 $Q, K, V \in \mathbb{R}^{n \times d_{model}}$ 计算如下：

$$
\mathrm{Attention}(Q, K, V) = \mathrm{Softmax}\Big(\frac{QW^Q (KW^K)^\top}{\sqrt{d_k}}\Big) V W^V.
$$

这里 $W^Q, W^K \in \mathbb{R}^{d_{model} \times d_k}$ 与 $W^V \in \mathbb{R}^{d_{model} \times d_v}$ 是仿射变换，因而都是 1 次齐次变换。Softmax 函数执行按行的 softmax 归一化。容易看出，标准注意力不是齐次的，因为 softmax 本身不是齐次的。

我们按如下方式设计一种新颖的尺度不变注意力（SI-Attention）：（另见图 7）

$$
\mathrm{SI\text{-}Attention}(Q, K, V) = \mathrm{N}\big(\mathrm{ReLU}(QW^Q (KW^K)^\top) V W^V,
$$

其中 $\mathrm{N}$ 表示按行求和归一化，即 $[\mathrm{N}(A)]_{ij} = \frac{a_{ij}}{\sum_j a_{ij}}$，$\mathrm{ReLU}(A)$ 表示矩阵 $A$ 与 $0$ 之间的逐元素取最大。值得注意的是，我们用 ReLU 激活加归一化替换了 softmax。ReLU 与归一化都是齐次操作；因此，在假设 $Q, K, V$ 已经对 $\boldsymbol{x}$ 正齐次的条件下，整体的注意力分数（attention score）计算（$\mathrm{N}(\mathrm{ReLU}(ZQK^\top Z^\top))$）对所有参数的拼接 $\boldsymbol{x}$ 尺度不变。由于篇幅所限，尺度不变 BERT（SIBERT）的完整设计放到附录 A。

### 3.2 训练算法：SGD + WD

尽管尺度不变性可以通过消除梯度与参数范数之间的正反馈，来防止大幅梯度更新后的参数发散，但仅凭它并不能保证 SGD 以鲁棒且高效的方式训练网络。这是因为，正如 Arora et al. (2018) 所指出的，当用 SGD 优化尺度不变损失时，参数范数会单调增加。结果，一旦范数变得过大（例如由于某一步出现大梯度），训练就可能急剧放缓，因为有效学习率（effective learning rate）$\frac{\eta}{\|\boldsymbol{x}_t\|_2^2}$ 过小；从而，即便是轻微的训练不稳定也无法有效恢复。

为解决这一问题，我们提出使用权重衰减（weight decay, WD）来减小参数范数；从而让网络能够从由偶发的大范数更新引起的慢训练中恢复过来。在"随机梯度平方范数的期望在单位球面上变化不大"这一温和假设下，Li et al. (2020); Wan et al. (2020) 证明参数范数将在 $O\big(\frac{1}{\eta\lambda}\big)$ 步内稳定下来，且学习动力学等价于单位球面上的动力学，其有效学习率正比于 $\Theta(\sqrt{\lambda\eta})$。

利用范数快速收敛的优势，我们证明 SGD+WD 的收敛对以下三种操作不敏感：损失重标定（A1）、初始化重标定（A2）与重参数化（A3），也就是说，可以在至多多花 $\frac{|\log c|}{\lambda\eta}$ 步的代价下，取得与缩放 $c$ 无关的相同收敛速率。（形式化表述见定理 4.1 与定理 4.5。该性质降低了超参数调优的工作量，也使训练在切换不同代码库与框架时更加鲁棒——它们很可能具有不同的默认缩放或参数化。另注意，由损失 $L$ 的尺度不变性可知，(A2) 与 (A3) 等价。

(A1). $L \to cL$，对任意 $c > 0$。

(A2). $\boldsymbol{x}(0) \to c\boldsymbol{x}(0)$，对任意 $c > 0$。

(A3). $(L, \boldsymbol{x}(0)) \to (L', c\boldsymbol{x}(0))$，其中 $L'$ 定义为：对任意 $c > 0$，$L'(\boldsymbol{x}) := L\big(\frac{\boldsymbol{x}}{c}\big)$。

作为对比，先前工作 Arora et al. (2018) 表明：GD 收敛到尺度不变损失的 $\epsilon$-近似驻点需要 $O\big(\frac{1}{\epsilon^2}\big)$ 步，而 SGD 在任意初始化下需要 $\tilde{O}(1/\epsilon^4)$ 步收敛。然而，$O(\cdot)$ 中的常数会随上述缩放（(A1-3) 中的 $c$）线性或反比地变化。这远不能令人满意；事实上，他们的实验表明，学习率过大或过小都会显著拖慢训练进程。

### 3.3 相对全局裁剪（Relative Global Clipping）

梯度裁剪是一种广泛使用且有效的稳定神经网络训练的策略。然而，裁剪阈值往往需要针对具体优化问题和特定的梯度分布进行调优。此外，简单使用常数阈值可能严重损害性能 (Zhang et al., 2020b)。因此，对于尺度不变函数上的 SGD+WD，应当如何设置裁剪阈值，使其对损失重标定与重参数化（例如 (A1-3)）不敏感，这一点并不清楚。

为此，我们提出一种名为相对全局裁剪（Relative Global Clipping）的裁剪策略，它使尺度不变损失上的 SGD+WD 在上述操作下具有一致且鲁棒的训练行为。具体地，我们提出将裁剪阈值设为 $\sqrt{\frac{2C\lambda}{\eta}}\,\|\boldsymbol{x}\|_2$，其中 $C \geq 1$ 是一个超参数，默认值为 $\sqrt{C} = 2$。其高层次设计思想是：(1) 裁剪规则应对缩放 $(L, \eta, \lambda) \to (cL, \eta/c, c\lambda)$ 与 $(\boldsymbol{x}, \eta, \lambda) \to (c\boldsymbol{x}, c^2\eta, \lambda/c^2)$（对任意 $c > 0$）保持不变，而 SGD+WD 正是对这些缩放不变（见引理 2.4）；(2) 裁剪规则应只剔除极端过大的梯度，且不应触发得过于频繁，以保证裁剪后的梯度几乎无偏。

直观上，相对全局裁剪的推导遵循如下推理路线：假设随机梯度 $\|\nabla L_\gamma(\boldsymbol{x})\|_2$ 的范数对所有数据以及单位球面上的每个参数 $\boldsymbol{x}$ 都是常数，设为 $\sigma$。此时，我们期望裁剪策略不被触发，因为并不存在极端高的随机梯度。由于 $L_\gamma$ 尺度不变，定理 2.2 蕴含 $\langle \nabla L_\gamma(\boldsymbol{x}), \boldsymbol{x} \rangle = 0$。也就是说，

$$
\begin{aligned}
\|\boldsymbol{x}(t+1)\|_2^2 = & (1-\eta\lambda)^2 \|\boldsymbol{x}(t)\|_2^2 + \eta^2 \, \|\nabla L_\gamma(\boldsymbol{x}(t))\|_2^2 \\
= & (1-\eta\lambda)^2 \|\boldsymbol{x}(t)\|_2^2 + \eta^2\sigma^2 \,/\, \|\boldsymbol{x}(t)\|_2^2 .
\end{aligned}
\tag{1}
$$

不难证明迭代 (1) 有唯一驻点：$\|\boldsymbol{x}(t)\|_2^2 = \sqrt{\frac{2\eta}{\lambda(2-\eta\lambda)}}\,\sigma$（Van Laarhoven, 2017）。换言之，在范数均衡处，有

$$
\|\nabla L_\gamma(\boldsymbol{x}(t))\|_2 = \frac{\sigma}{\|\boldsymbol{x}(t)\|_2} = \sqrt{\frac{\lambda(2-\eta\lambda)}{\eta}}\,\|\boldsymbol{x}(t)\|_2 .
\tag{2}
$$

上述计算表明，裁剪阈值至少应为 $\sqrt{\frac{2\lambda}{\eta}}\,\|\boldsymbol{x}(t)\|_2$。¹ 此外，不难验证该裁剪阈值 $\sqrt{\frac{2\lambda}{\eta}}\,\|\boldsymbol{x}(t)\|_2$ 确实对前述缩放 $(L, \eta, \lambda) \to (cL, \eta/c, c\lambda)$ 与 $(\boldsymbol{x}, \eta, \lambda) \to (c\boldsymbol{x}, c^2\eta, \lambda/c^2)$ 不变。对每个超参数 $C > 1$，SGD+WD 在不同缩放（(A1-3)）下的行为是一致的，并且它还改善了 SGD+WD 的范数收敛（减少训练过程中范数的不良尖峰）（见定理 4.8）。在"此类裁剪不会给梯度引入过多偏差"的温和假设下，我们证明我们的方案能够收敛到近似驻点。而且，如下一节所示，其速率对初始化与损失尺度仅呈对数依赖。

> ¹ 我们为方便起见略去了 $-\eta\lambda$ 项。由于 $\eta\lambda$ 通常非常小（例如小于 $10^{-4}$），这不会带来任何实质差别。

## 4 理论分析（Theoretical Analysis）

在本节中，我们对 SGD+WD 在尺度不变函数上收敛到近似一阶驻点给出理论分析。我们首先列出 SGD+WD 理论分析的关键要点：

1. 参数范数以高概率在 $T_1 = \widetilde{O}\big(\frac{1}{\eta\lambda}\big)$ 步内收敛到 $\Theta\big(\big(\frac{\lambda}{\eta}\big)^{\frac{1}{4}}\big)$，其中 $T_1$ 是损失 $L$、初始范数 $\|\boldsymbol{x}(0)\|_2$、学习率 $\eta$ 与权重衰减 $\lambda$ 的函数。此外，对操作 (A1-3) 而言，$T_1(L, \|\boldsymbol{x}(0)\|_2, \eta, \lambda)$ 的变化至多为 $\frac{\ln|c|}{\eta\lambda}$。

2. 在第 $T_1$ 步之后，开始向一阶近似驻点收敛，其速率只依赖于 $\eta\lambda$，且不受操作 (A1-3) 影响。

性质 (1) 与 (2) 表明，我们的结果对初始化尺度更加鲁棒（对它只有对数依赖），既展示了使用尺度不变函数的优势，又匹配了非凸函数的标准收敛速率。注意，标准的近似驻点概念——即梯度范数 $\|\nabla L(\boldsymbol{x})\|_2$ 较小的 $\boldsymbol{x}$——对尺度不变损失并无用处，因为只需把初始化 $\boldsymbol{x}(0)$ 放大到无穷，梯度范数便会随之反比缩小。一个更合理的"驻点"概念是：$\boldsymbol{x}$ 的方向，记为 $\overline{\boldsymbol{x}} := \frac{\boldsymbol{x}}{\|\boldsymbol{x}\|_2}$，具有较小的梯度范数；这一概念最早由 Arora et al. (2018) 引入。我们将在全文采用这一定义的近似驻点。本节我们还假设 $L$ 是 $C^2$ 的尺度不变函数，并记 $\rho := \max_{\|\boldsymbol{x}\|=1} \big\| \nabla^2 L(\boldsymbol{x}) \big\|$。

### 4.1 GD + WD 的收敛性

我们首先给出确定性情形——即对 $L(\boldsymbol{x}) + \frac{\lambda}{2}\|\boldsymbol{x}\|_2^2$ 执行梯度下降（Gradient Descent）——的收敛结果：

$$
\text{GD+WD:}\quad \boldsymbol{x}(t+1) = (1-\eta\lambda)\boldsymbol{x}(t) - \eta \nabla L(\boldsymbol{x}(t))
\tag{3}
$$

**定理 4.1（GD+WD）.** 对 $\eta\lambda \leq \frac{1}{2}$，设 $\boldsymbol{x}(t)$ 由 GD (3) 定义，且 $T_0 = \Big\lceil \frac{1}{2\eta\lambda} \Big( \Big| \ln \frac{\|\boldsymbol{x}(0)\|_2^2}{\rho\pi^2\eta} \Big| + 3 \Big) \Big\rceil$。我们有

$$
\min_{t=0,\ldots,T_0} \|\nabla L(\overline{\boldsymbol{x}}(t))\|_2^2 \leq 8\pi^4 \rho^2 \lambda\eta.
\tag{4}
$$

该界匹配了非凸函数向一阶驻点收敛的标准 $O\big(\frac{1}{\sqrt{T}}\big)$ 速率。值得注意的是，对给定的训练预算 $T$，只要我们能将 $\eta\lambda$ 设为 $\frac{D}{T}$（$D$ 为常数，例如 10），收敛就会因对超参数只有对数依赖而变得对其选取鲁棒。特别地，GD+WD 可以在损失 $L$ 的任意缩放（它影响单位球面上的光滑度 $\rho$）、任意学习率 $\eta$ 与任意初始范数 $\|\boldsymbol{x}(0)\|_2$ 下工作，只要 $\frac{\|\boldsymbol{x}(0)\|_2^2}{\rho\pi^2\eta} \in [e^{-D}, e^D]$。这与标准损失上的 GD 形成鲜明对比，后者需要了解光滑度才能设置最优学习率。

然而，上述结果的一个弱点是：在固定的 $\eta\lambda$ 下，更长时间的训练并不保证进一步收敛。其直观解释是：一旦迭代点在方向上收敛、梯度消失，权重衰减将主导动力学，于是范数趋近于 0，这会增大尖锐度（sharpness）。当尖锐度超过 $2/\eta$ 时，动力学变得不稳定并导致发散。这一现象最早由 Li et al. (2020) 观察到，并在实际设置中被 Lobacheva et al. (2021) 验证。该行为也可视为 Cohen et al. (2020) 所描述的"稳定边缘"（Edge of Stability）的一个特例。

**定理 4.1 的证明梗概.** 尺度不变函数在 $0$ 处不具有有界的光滑性，这使得标准收敛分析难以直接适用。我们的关键洞察是：对于尺度不变损失函数，即便学习率 $\eta$ 固定，GD 也可以通过改变范数来调节其有效学习率 $\frac{\eta}{\|\boldsymbol{x}(t)\|_2^2}$

函数，即使学习率 $\eta$ 固定，GD 也可以通过改变范数来调整其有效学习率 $\frac{\eta}{\|\boldsymbol{x}(t)\|_2^2}$。因此，一旦 GD 通过了合适范数所在的区域，尺度不变损失函数在以 $0$ 为中心、半径为 $r$ 的球之外的光滑度上界即为 $\frac{\rho}{r^2}$。

更具体地说，我们的证明由两步构成。第一步，我们证明 GD+WD 的迭代点会经过合适范数（$\approx\sqrt{\rho\eta}$）的区域。当初始范数较大时，权重衰减（weight decay，WD）能在对数时间内把范数调整到正确的尺度，随后收敛（定理 D.2）。若初始范数过小且方向并非近似平稳，则由小范数导致的大梯度会在单步内急剧增大参数范数（引理 D.1），随后权重衰减又能用对数步数把范数降下来。第二步，我们证明一旦范数达到该合适取值，下降引理（引理 4.2）便开始成立，且此时的收敛分析是标准性的。$\square$

**引理 4.2**（Lemma 4.2）. 设 $\boldsymbol{x}(t)$、$\boldsymbol{x}(t+1)$ 由式 (3) 定义，则有

$$
L(\boldsymbol{x}(t)) - L(\boldsymbol{x}(t+1)) \ge \eta\left(\frac{1}{1-\eta\lambda} - \frac{\rho\eta}{2\|\boldsymbol{x}(t)\|_2^2(1-\eta\lambda)^2}\right)\|\nabla L(\boldsymbol{x}(t))\|_2^2.
$$

当 $\eta\lambda \le \frac{1}{2}$ 时，上式可化简为

$$
L(\boldsymbol{x}(t)) - L(\boldsymbol{x}(t+1)) \ge \eta\left(1 - \frac{2\rho\eta}{\|\boldsymbol{x}(t)\|_2^2}\right)\|\nabla L(\boldsymbol{x}(t))\|_2^2.
$$

**注 4.3**（Remark 4.3）. 有人可能会问，为什么定理 4.1 中没有出现关于损失和梯度范数的上界。这是因为我们是在一个紧致域（单位球面）上工作，二阶可微性已隐含了这些界。（见引理 C.3 与引理 C.4）

### 4.2 SGD+WD 的收敛性（Convergence of SGD+WD）

下面我们给出针对 SGD+WD 的收敛性分析。

**设置（Setting）：** 设 $\Gamma$ 为一个指标集，且对每个 $\gamma \in \Gamma$，$L_\gamma:\mathbb{R}^d/\{0\}\to\mathbb{R}$ 均为尺度不变（scale invariant）损失函数。我们记 $\mathbb{E}_\gamma L_\gamma$ 为 $L$。我们假设随机梯度范数的最大可能取值是有限的，即 $M := \sup_{\gamma\in\Gamma}\max_{\|\boldsymbol{x}\|=1}\|\nabla L_\gamma(\boldsymbol{x})\|$。SGD 定义为式 (5)。

$$
\text{SGD+WD:}\quad \boldsymbol{x}(t+1) = (1-\eta\lambda)\boldsymbol{x}(t) - \eta\nabla L_{\gamma_t}(\boldsymbol{x}(t)),
\tag{5}
$$

其中 $\gamma_t\in\Gamma$ 为独立同分布的随机变量。我们进一步假设存在常数 $\underline{\sigma}$ 与 $\bar{\sigma}$，使得对任意 $\|\boldsymbol{x}\|_2=1$，均有 $\underline{\sigma}^2 \le \mathbb{E}\|\nabla L_\gamma(\boldsymbol{x})\|_2^2 \le \bar{\sigma}^2$。最后，为约束收敛性，我们还需要关于 $\eta\lambda$ 的如下条件。

**条件 4.4**（Condition 4.4）.

$$
\frac{\underline{\sigma}^2}{M^2} \ge 3e^{4\eta\lambda}\sqrt{\lambda\eta\ln\frac{2T^2}{\delta}}.
$$

条件 4.4 用于以高概率证明范数收敛。在实践中，$\eta\lambda$ 通常非常小。我们的实验取 $\eta = 0.0008$、$\lambda = 0.01$，因此 $e^{4\eta\lambda} \approx 1$。此时条件 4.4 本质上要求梯度范数的平方不能超过其平均值乘以 $1/\sqrt{\eta\lambda} \approx 350$，这对大多数迭代点而言是合理的。

**定理 4.5**（Theorem 4.5，SGD+WD）. 设 $\boldsymbol{x}(t)$ 由 SGD (5) 定义。当 $\eta\lambda \le 0.1$ 时，在条件 4.4 下，以至少 $1-5\delta$ 的概率，

$$
\forall\, T_1 \le t \le T-1,\quad \frac{\underline{\sigma}^2}{2} \le \frac{2\lambda}{\eta}\|\boldsymbol{x}(t)\|_2^4 \le 4\bar{\sigma}^2,
\tag{6}
$$

且

$$
\frac{1}{T-T_1}\sum_{t=T_1}^{T-1}\|\nabla L(\bar{\boldsymbol{x}}(t))\|_2^2 \le \frac{\pi^2\rho\bar{\sigma}}{(T-T_1)\sqrt{2\eta\lambda}} + 4\sqrt{\eta\lambda}\frac{\rho\bar{\sigma}^3}{\underline{\sigma}^2}
+ \sqrt{\frac{\ln\frac{2}{\delta}}{T-T_1}}\,4\frac{\pi\rho M\bar{\sigma}}{\underline{\sigma}} + \sqrt{\frac{\ln\frac{2}{\delta}}{T-T_1}}\,4\sqrt{\lambda\eta}\frac{M^2\rho\bar{\sigma}}{\underline{\sigma}^2},
\tag{7}
$$

其中 $T_1 = \frac{1}{4\eta\lambda}\max\left\{\ln\frac{M^2\eta\lambda}{\bar{\sigma}^2} + \left|\ln\frac{2e^4M^2}{\|\boldsymbol{x}(0)\|_2^4\eta^{-2}}\right|,\ 8\right\}$。

该定理的证明见附录 E。与我们此前针对 GD 的结果类似，取 $T = \tilde{O}\left(\frac{1}{\eta\lambda}\right)$ 时，该界与 SGD 在非凸函数上的标准 $O(T^{-1/4})$ 收敛速率相匹配。此外，它对初始化尺度 $\|\boldsymbol{x}(0)\|_2$ 只具有对数级依赖，并如前文针对 GD 所讨论的那样，对初始化尺度具有鲁棒性。我们在附录 G 中进一步把该结果推广到尺度不变损失含多个尺度不变参数组的情形。

接下来我们给出针对带裁剪（gradient clipping，梯度裁剪）SGD 的分析。

### 4.3 带相对全局裁剪的 SGD 的收敛性（Convergence of SGD with Relative Global Clipping）

现在我们给出针对裁剪 SGD 的分析。回顾算法 1 中裁剪 SGD 更新所具有的如下范数动力学。

**裁剪 SGD 的范数动力学（Norm dynamics of clipped SGD）：**

$$
\|\boldsymbol{x}(t+1)\|_2^2 = (1-\eta\lambda)^2\|\boldsymbol{x}(t)\|_2^2 + \eta^2\min\left\{\frac{\|\nabla L_\gamma(\bar{\boldsymbol{x}}(t))\|_2^2}{\|\boldsymbol{x}(t)\|_2^2},\ \frac{2\lambda C}{\eta}\|\boldsymbol{x}(t)\|_2^2\right\}.
$$

为给出我们的界，需要以下定义。

**定义 4.6**（Definition 4.6，$C$-裁剪均值）. 给定 $\mathbb{R}_{\ge 0}$ 上的分布 $P$ 与常数 $C > 1$，我们定义 $F_{P,C}(\mu) = \mathbb{E}_{t\sim P}[\min\{t,\ C\mu\}]$，并把 $P$ 的 $C$-裁剪均值（$C$-clipped mean）$\mu_{P,C}$ 定义为满足 $F_{P,C}(C\mu_{P,C}) = \mu_{P,C}$ 的最大正实数。这一定义是良定义的，因为 $F_{P,C}(0) = 0$，故 $0$ 总是一个解。

为方便起见，我们还定义 $G_{P,C}(\mu) := F_{P,C}(C\mu) - \mu$，并把 $M_{P,\frac{1}{C}}$ 定义为 $P$ 的 $\frac{1}{C}$ 分位数（median），即 $M_{P,C} := \sup\left\{M \ge 0\ \big|\ \mathbb{P}_{t\sim P}[t \ge M] \ge \frac{1}{C}\right\}$。由于累积密度函数 $\mathbb{P}_{t\sim P}[t \ge M]$ 关于 $M$ 左连续，故有 $\mathbb{P}_{t\sim P}[t \ge M_{P,C}] \ge \frac{1}{C}$。

设 $P_{\boldsymbol{x}}$ 表示 $\|\nabla L_\gamma(\bar{\boldsymbol{x}})\|_2^2$ 的分布。下面是一个温和的假设，它说 $P_{\boldsymbol{x}}$ 从下方普遍良好集中，其含义是：$P_{\boldsymbol{x}}$ 中最小的 $\left(1-\frac{1}{C}\right)$ 部分的均值至少是 $P_{\boldsymbol{x}}$ 的 $C$-裁剪均值的一个常数比例。由于 $\mu_{P_{\boldsymbol{x}},C} \le \mu_{\boldsymbol{x}}$，只要 $\alpha_C\mu_{\boldsymbol{x}} \le \mathbb{E}_{t\sim P_{\boldsymbol{x}}}\left[t\mathbb{1}\left[t < M_{P_{\boldsymbol{x}},\frac{1}{C}}\right]\right]$，下述假设即成立。

**假设 4.7**（Assumption 4.7）. 存在 $\alpha_C > 0$，使得对一切 $\boldsymbol{x} \ne 0$，均有 $\alpha_C\cdot\mu_{P_{\boldsymbol{x}},C} \le \mathbb{E}_{t\sim P_{\boldsymbol{x}}}\left[t\mathbb{1}\left[t < M_{P_{\boldsymbol{x}},\frac{1}{C}}\right]\right]$。

我们进一步定义 $\underline{\mu}_C := \min_{\|\boldsymbol{x}\|_2=1}\mu_{P_{\boldsymbol{x}},C}$ 与 $\bar{\mu}_C := \max_{\|\boldsymbol{x}\|_2=1}\mu_{P_{\boldsymbol{x}},C}$，并有如下定理：

**定理 4.8**（Theorem 4.8，$\sqrt{C}$-裁剪 SGD+WD）. 设 $\boldsymbol{x}(t)$ 由 $\sqrt{C}$-裁剪 SGD（$\sqrt{C}$-Clipped SGD）+WD（算法 1）定义。在假设 4.7 下，当 $\eta\lambda = O\left(\min\left\{1,\ \frac{\alpha_C}{C\ln T/\delta^2}\right\}\right)$ 时，以至少 $1-5\delta$ 的概率，有

$$
\forall\, T' \le t \le T-1,\quad \frac{\underline{\mu}_C}{2} \le \frac{2\lambda}{\eta}\|\boldsymbol{x}(t)\|_2^4 \le 2\bar{\mu}_C,
\tag{8}
$$

且

$$
\frac{1}{T-T'}\sum_{t=T'}^{T-1}\left\langle\nabla L(\bar{\boldsymbol{x}}(t)),\ \widetilde{\nabla L}(\boldsymbol{x}(t))\right\rangle \le \frac{\pi^2\rho\sqrt{\bar{\mu}_C}}{(T-T')\sqrt{2\eta\lambda}} + 4\sqrt{\eta\lambda}\frac{\rho\bar{\mu}_C^{\frac{3}{2}}}{\underline{\mu}_C}
+ \sqrt{\frac{\ln\frac{2}{\delta}}{T-T'}}\,8\frac{\pi\rho\bar{\mu}_C^2}{\underline{\mu}_C} + \sqrt{\frac{\ln\frac{2}{\delta}}{T-T'}}\,16\sqrt{\lambda\eta}\frac{\rho\bar{\mu}_C^3}{\underline{\mu}_C^2},
\tag{9}
$$

其中 $T' = \frac{1}{\alpha_C\eta\lambda}\max\left\{\ln\frac{R_0^2}{\underline{\mu}_C},\ \ln\frac{\bar{\mu}_C}{R_0^2}\right\} + O(1)$，且 $\widetilde{\nabla L}(\boldsymbol{x}) := \mathbb{E}\left[\nabla L_\gamma(\bar{\boldsymbol{x}})\min\left\{\sqrt{\frac{2C\lambda}{\eta}}\frac{\|\boldsymbol{x}\|_2^2}{\|\nabla L_\gamma(\bar{\boldsymbol{x}})\|_2},\ 1\right\}\right]$。

该定理的证明见附录 F。注意，借助裁剪，定理 4.8 表明范数收敛式 (8) 更加鲁棒：与定理 4.5 不同，它不需要对最大梯度范数 $M$ 作任何假设。事实上，由 $C$-裁剪均值的定义，对每个 $\boldsymbol{x}$，我们可以允许所有范数大于 $C\cdot\mu_{P_{\boldsymbol{x}},C}$ 的梯度变为无穷大，而不影响范数收敛，因为 $\mu_{P_{\boldsymbol{x}},C}$ 与假设 4.7 中的条件均不改变。

在附加假设 $\left\langle\nabla L(\boldsymbol{x}(t)),\ \widetilde{\nabla L}(\boldsymbol{x}(t))\right\rangle = \Omega\left(\|\nabla L(\boldsymbol{x}(t))\|_2^2\right)$ 之下，我们可以利用式 (9) 证明收敛到驻点。若裁剪触发频率较低，这是一个合理的假设，例如在我们针对 SIBERT 的实验中该频率为 1.5%。

## 5 实验（Experiments）

我们现在进行全面的实证研究，以展示本方案（recipe）的以下几个关键方面：(i) 以显著更低的内存占用（memory footprint）取得有竞争力的训练性能；(ii) 训练对初始化尺度高度鲁棒；(iii) 裁剪带来更好的范数收敛。

**实验设置（Experimental Setup）.** 我们遵循 Devlin et al. (2018)，考虑预训练一个 transformer 模型并在基准数据集上微调（fine-tune）之这一标准任务。我们将其性能与 SIBERT（如 3.1 节所述的尺度不变版 BERT）进行比较。除非另有说明，两种模型均使用其 base 规模版本。对 SIBERT，其尺度不变部分使用 SGD+WD 训练，采用分段恒定学习率调度，权重衰减为 $1e-2$；非尺度不变部分使用 LAMB 优化器。SGD 的初始学习率为 $8e-4$，无预热（warmup），并在第 600k 步和 900k 步除以 10。默认训练 1M 步。对 LAMB，我们使用线性衰减调度，初始学习率为 $8e-4$，并含 10k 步的线性预热。

**性能（Performance）.** 我们首先确立所提出的、以 SGD+WD 训练的 SIBERT 具有有竞争力的表现。为此，我们首先比较两者的预训练损失（pretraining loss）：一边是以 ADAM 标准训练的 BERT，另一边是我们的、由 SGD+WD 训练（带或不带裁剪，裁剪因子取 $\sqrt{C} = 2$）的 SIBERT。从图 3 可以看到，我们的训练曲线紧贴 ADAM 训练的 BERT 的曲线，但无需为跟踪一阶与二阶动量付出额外显存。若在标准 BERT 架构上使用 SGD，则要么必须使用很小的学习率而拖慢训练，要么损失发散。这进一步凸显了尺度不变架构的重要性：它通过消除 $k$-齐次（$k$-homogeneous）结构提升了训练稳定性。据我们所知，这是首个展示能够用简单 SGD（甚至不带任何动量）有效训练 BERT 类模型的工作。

![图 1：SGD+WD 在三种初始化尺度下对 SIBERT 尺度不变训练损失的鲁棒优化（训练损失曲线）](../source/assets/fig-01.png)

*图 1：SGD+WD 对 SIBERT 的尺度不变训练损失的优化对所有初始化尺度都是鲁棒的，因而对损失的缩放以及不同的学习率（在 $\lambda\eta$ 固定时）也是鲁棒的。此处 SIBERT 编码器中参数的默认初始化为标准差等于 0.02 的截断正态分布（与 BERT 相同）。原文 Figure 1，第 10 页。*

接下来，我们在三个基准数据集（SQuADv1.1 (Rajpurkar et al., 2016)、SQuADv2 (Rajpurkar et al., 2018) 与 MNLI (Williams et al., 2018)）上比较下游性能（downstream performance）。我们尽量遵循标准设置，例如 BERT 由 ADAM 微调；但对 SIBERT 我们不得不使用 LAMB，因为 ADAM 对尺度非常敏感。我们观察到二者性能相当，而训练更久时其甚至能超越常规 BERT。

![表 1：SIBERT（SGD+WD + 裁剪训练）与 BERT（ADAM 训练）的下游性能对比表原图](../source/assets/table-01.png)

*表 1：以 SGD+WD + 裁剪训练的 SIBERT 的下游性能接近以 ADAM 训练的 BERT —— 后者使用的内存是 SGD 的 3 倍。将 SIBERT 的训练预算加倍可进一步缩小该差距。原文 Table 1，第 13 页。*

| 分组 | 方法 | MNLI Acc | SQuAD1 F1 | SQuAD2 F1 | 预训练损失 |
|:---:|:---|:---:|:---:|:---:|:---:|
| Base | BERT | **84.4** | **90.3** | 78.8 | **1.479** |
| Base | SIBERT | 81.1 | 88.1 | 74.8 | 1.672 |
| Base | + clipping | 82.6 | 89.3 | 76.8 | 1.58 |
| Base | + 2x training | 83.3 | **90.3** | **80.0** | 1.495 |
| Large | BERT | **86.8** | **92.4** | **84.1** | **1.181** |
| Large | SIBERT | 83.7 | 90.6 | 79.3 | 1.404 |
| Large | + clipping | 85.3 | 91.6 | 81.3 | 1.322 |
| Large | + 2x training | 86.4 | **92.4** | 83.1 | 1.194 |

**训练稳定性：对初始化尺度不敏感（Training Stability: Insensitivity to the scale of initialization）.** 为展示本方案带来的优化便利性，我们考虑跨越两个数量级的不同初始化尺度。图 1 中预训练任务的结果表明，我们的方法全面收敛良好，而 SGD 即便在尺度不变架构下也举步维艰。

进一步注意，这些实验同时展示了对损失重缩放、参数化或学习率的鲁棒性。这是因为，在由 SGD+WD（+裁剪）训练的尺度不变模型中，以下所有缩放都是等价的：

$$
(c_1L,\ c_2\boldsymbol{x}(0),\ c_3\eta,\ c_4\lambda)\ \longleftrightarrow\ \left(L,\ \frac{c_2}{\sqrt{c_1c_3}}\boldsymbol{x}(0),\ \eta,\ c_3c_4\lambda\right)
$$

对任意 $c_1, c_2, c_3, c_4 > 0$ 成立。

![图 2：三种初始化尺度下参数范数平方曲线，SGD+WD（±裁剪）快速将范数调整到合适范围](../source/assets/fig-02.png)

*图 2：SGD+WD 对 SIBERT 尺度不变训练损失的鲁棒优化表现，源于其快速调整参数范数的能力。相比之下，当初始范数过大时，不带 WD 的 SGD 优化缓慢。相对全局裁剪（Relative Global Clipping）降低了范数曲线中的尖峰，这验证了我们的理论结果（定理 4.8）：裁剪带来更好的范数收敛。此处仅绘制了尺度不变部分（即编码器部分）的范数。原文 Figure 2，第 12 页。*

![图 3：训练损失五线对比：本方案（SIBERT + SGD+WD + 相对全局裁剪）显著优于 SGD 小学习率训练的 BERT 基线，最终损失接近 ADAM 训练的 BERT](../source/assets/fig-03.png)

*图 3：与基线——以小学习率 SGD 训练的 BERT——相比，我们的方案（SIBERT、SGD+WD 与相对全局裁剪）显著改善了优化性能。其最终训练损失接近 ADAM 训练的 BERT。原文 Figure 3，第 12 页。*

**训练稳定性：参数范数收敛的改善（Training Stability: Improvement in parameter norm convergence）.** 最后，我们在实验中考察训练过程中的参数范数。我们观察到，即便从相差悬殊的初始化尺度出发，SGD+WD（+裁剪）也能迅速把参数范数带入期望范围。相反，当初始范数与学习率不匹配时，SGD 会陷入困境——见图 2 中大初始化的最右侧子图。这表明我们的方案具备快速适应不同初始化尺度的能力，与我们的理论结果（定理 4.8）所展示的 SGD+WD（+裁剪）更好的范数收敛性相一致。

## 6 结论（Conclusion）

本文提出了一种简单而有效的方法，用以使用 SGD 等非自适应方法鲁棒地训练 transformer。通过设计新颖的尺度不变架构并采用量身定制的优化流程——这使得我们的优化方案真正做到"架构感知"（architecture aware）——我们可证明地实现了神经网络的鲁棒训练，且与自适应方法相比内存占用大幅降低。我们相信，联合设计神经架构与优化器是一个令人振奋的研究方向，并将在未来催生更优秀的训练流程。

## References（参考文献保留英文原文，见原文第 13–16 页）

# 附录

## A 尺度不变 BERT（SIBERT）的设计细节

**定义 A.1（Definition A.1）.** 对于一个有 $n$ 个输入、$m$ 个输出的模块，若每当这 $n$ 个输入对网络参数都是 $a_i$-齐次的，其 $m$ 个输出对网络参数就是 $b_i$-齐次的，则称该模块是 $(a_1, \ldots, a_n; b_1, \ldots, b_m)$-齐次的。一个模型是尺度不变（scale invariant）的，当且仅当其输出是 $(\,;\,0)$-齐次的。（一个完整模型不从其他模块接收任何输入。）

遵循 Li & Arora (2019)，我们把计算图视为一个有向无环图：每个模块是一个节点，每个张量（包括输入、中间计算结果和最终输出）是一条边。每条边都可以视为参数的函数，我们可以按拓扑序在计算图上做归纳来确定齐次性。具体地，对某个 $(a_1, \ldots, a_n; b_1, \ldots, b_m)$-齐次模块，若对其每个 $1 \le i \le n$，第 $i$ 条输入边都是 $a_i$-齐次的，则其第 $j$ 条输出边是 $b_j$-齐次的。为方便起见，我们允许 $a_i, b_i$ 是自由变量 $x$ 的函数，即该模块对每个 $x \in \mathbb{R}$ 都是 $(a_1(x), \ldots, a_n(x); b_1(x), \ldots, b_m(x))$-齐次的。

在表 2 中，我们总结了设计中各构件的齐次性。

![表 2：SIBERT 各构件的齐次性](../source/assets/table-02.png)

*表 2：SIBERT 各构件的齐次性。原文 Table 2，第 17 页。*

**SIBERT 结构概览：** 我们的 SIBERT 包含两个主要部分——编码器（encoder）和分类头（classification head），这一点与标准 BERT 相同。我们只把编码器部分做成尺度不变的，并用 SGD+WD 训练；分类头则不做成尺度不变的，用 LAMB 训练。注意分类头只在预训练中使用，在下游任务中不使用。

**(2;2)-齐次的编码器层：** 如附录 A 中所述，残差块（residual block）和注意力（attention）是需要做成尺度不变的两个主要构件。遵循 Li & Arora (2019)，我们选择对残差块采用 PreNorm 结构，并将其做成 $(2; 2)$-齐次的。同时，为了满足齐次性，我们把 BERT 中的 GeLU (Hendrycks & Gimpel, 2016) 替换为 ReLU。由于 ReLU 是 $(1; 1)$-齐次的，我们在设计中不显式写出 ReLU，这不会影响最终的尺度不变性。

| 记号 | 模块 | 齐次性 |
| :---: | :---: | :---: |
| I | 输入（Input） | $(0;1)$ |
| B | 加偏置（Adding Bias） | $(1;1)$ |
| N | 层归一化（LayerNorm，无仿射） | $(x;0)$ |
| L | 线性层（Linear Layer） | $(x;x+1)$ |
| Embed | 嵌入层（Embedding Layer） | $(x;x+1)$ |
| NA | 带仿射的层归一化（LayerNorm with affine） | $(x;1)$ |
| FF | 两层前馈网络（2-layer feedforward network） | $(0;2)$ |
| ATTN | 尺度不变注意力（Scale Invariant Attention） | $(x,x,x;x+2)$ |
| Encoder | 我们的编码器层（Our Encoder Layer） | $(2;2)$ |

![图 4：编码器与分类头（CLS）的结构图](../source/assets/fig-04.png)

*图 4：编码器（Encoder）与分类头（CLS）。"x12/24" 表示对 base SIBERT 堆叠 12 层我们的 $(2; 2)$-齐次编码器层（large SIBERT 则为 24 层）。原文 Figure 4，第 18 页。*

![图 5：(2;2)-齐次的编码器层结构图](../source/assets/fig-05.png)

*图 5：$(2; 2)$-齐次的编码器层。"ATTN" 表示我们的尺度不变注意力（见 图 7）。"FF" 表示两层前馈结构，它是 $(0; 2)$-齐次的。原文 Figure 5，第 18 页。*

![图 6：(0;2)-齐次的前馈层结构图](../source/assets/fig-06.png)

*图 6：$(0; 2)$-齐次的前馈（FeedForward）层。原文 Figure 6，第 18 页。*

![图 7：(x,x,x;x+2)-齐次的注意力结构图](../source/assets/fig-07.png)

*图 7：$(x, x, x; x + 2)$-齐次的注意力，其定义为 Multi-Head-SI-Attention$(Q, K, V) = \sum_i \mathrm{N}(\mathrm{ReLU}(QW_i^Q (KW_i^K)^\top) V W_i^V) W_i^O$，其中 $W_i^Q, W_i^K \in \mathbb{R}^{d_{model} \times d_k}$，$W_i^V \in \mathbb{R}^{d_k \times d_v}$，$W_i^O \in \mathbb{R}^{d_v \times d_{model}}$。也就是说，若 $Q, K, V$ 是参数 $x$ 的 $k$-齐次函数，则对任意 $k \in \mathbb{R}$，Multi-Head-SI-Attention$(Q, K, V)$ 是 $k + 2$-齐次的。我们也称其为*尺度不变注意力*，因为它的注意力分数（attention score）是尺度不变的。原文 Figure 7，第 18 页。*

## B 引言示例分析

在第一个示例中，由于数据不可分，全局最优值 $X^*$ 必为有限值，因此 $|\nabla \widetilde{L}(X)|$ 为正，且在所有 $X > X^* > 0$ 上单调递增。为简单起见，假设 $X^* > 0$，且在初始化时 $x_1 = \cdots = x_{2k} > (X^*)^{\frac{1}{2k}}$（因而在任意迭代步 $t$ 也如此）。于是有

$$
x_i(t + 1) = x_i(t) - \eta \frac{X(t)}{x_i(t)} \nabla \widetilde{L}(X(t)) = x_i(t) \left( 1 - \eta \frac{X(t)}{x_i^2(t)} \nabla \widetilde{L}(X(t)) \right), \quad \text{其中 } X(t) = \Pi_{j=1}^{2k} x_j(t).
$$

这意味着

$$
X(t + 1) = X(t) \left( 1 - \eta \frac{X(t)}{\sqrt[k]{X(t)} \nabla \widetilde{L}(X(t))} \right)^{2k} \ge 0.
$$

于是我们得出结论：若 $\eta \ge \frac{2}{|\nabla \widetilde{L}(X(0))|} (X(0))^{\frac{1}{k}-1}$ 且 $X(0) > X^*$，则 $X(t)$ 将单调递增并爆炸。

## C 有用的引理

### C.1 尺度不变性

**引理 C.1（Lemma C.1，光滑性）.** *对任意满足 $\langle \boldsymbol{x}, \boldsymbol{v} \rangle = 0$ 的 $\boldsymbol{v}, \boldsymbol{x} \in \mathbb{R}^d$，设 $L$ 是尺度不变的且二阶可微，记 $\rho := \max_{\|\boldsymbol{x}\|_2 = 1} \left\| \nabla^2 L(\boldsymbol{x}) \right\|$，则有*

$$
L(\boldsymbol{x} + \boldsymbol{v}) - L(\boldsymbol{x}) \le \langle \boldsymbol{v}, \nabla L(\boldsymbol{x}) \rangle + \frac{\rho}{2} \frac{\|\boldsymbol{v}\|_2^2}{\|\boldsymbol{x}\|_2^2}.
$$

**引理 C.1 的证明.** 定义 $\gamma(s) = \boldsymbol{x} + s\boldsymbol{v}$，则有 $L(\gamma(0)) = L(\boldsymbol{x})$ 且 $L(\gamma(1)) = L(\boldsymbol{x} + \boldsymbol{v})$。将 $F(s) = L(\gamma(s))$ 在 $s = 0$ 处做泰勒展开，得

$$
F(1) - F(0) = F'(0) + \frac{F''(s^*)}{2}, \quad \text{对某个 } s^* \in [0, 1].
$$

注意 $F'(0) = \langle \gamma'(0), \nabla L(\gamma(0)) \rangle = \langle \nabla L(\boldsymbol{x}), \boldsymbol{v} \rangle$，且

$$
F''(s^*) = \gamma'(s^*) \nabla^2 L(\gamma(s^*)) \gamma'(s^*) \le \frac{\rho}{\|\gamma(s^*)\|_2^2} \left\| \gamma'(s^*) \right\|_2^2,
$$

其中最后一步不等式利用了 $L$ 是尺度不变的这一事实。再注意到 $\|\gamma(s^*)\|_2 \ge \|\gamma(0)\|_2 = \|\boldsymbol{x}\|_2$ 以及 $\gamma'(s^*) = \boldsymbol{v}$，证明即告完成。$\square$

**引理 C.2（Lemma C.2，光滑性，多组情形）.** *对任意满足对所有 $k \in [K]$ 都有 $\langle \boldsymbol{x}_k, \boldsymbol{v}_k \rangle = 0$ 的 $\boldsymbol{v}, \boldsymbol{x} \in \mathbb{R}^d$，设 $L$ 是多组尺度不变（multi-group scale invariant，见 定义 G.1）的，则有*

$$
L(\boldsymbol{x} + \boldsymbol{v}) - L(\boldsymbol{x}) \le \langle \boldsymbol{v}, \nabla L(\boldsymbol{x}) \rangle + \frac{\rho}{2} \sum_{k=1}^{K} \frac{\|\boldsymbol{v}_k\|_2^2}{\|\boldsymbol{x}_k\|_2^2}.
$$

**引理 C.2 的证明.** 我们先证明 $\|\boldsymbol{x}_k\|_2 = 1,\ \forall k \in [K]$ 的情形。与引理 C.1 的证明类似，只需证明 $L$ 在连接 $\boldsymbol{x}$ 与 $\boldsymbol{x} + \boldsymbol{v}$ 的线段上的光滑度至多为 $\rho$。这成立，因为对任意 $s \in [0, 1],\ k \in [K]$，由所有 $k \in [K]$ 都有 $\langle \boldsymbol{x}_k, \boldsymbol{v}_k \rangle = 0$ 的假设可知 $\|\boldsymbol{x}_i + s\boldsymbol{v}_i\|_2 \ge \|\boldsymbol{x}_i\|_2$。

接下来考虑一般情形。定义 $\widehat{\boldsymbol{x}} = \left[ \frac{\boldsymbol{x}_1^\top}{\|\boldsymbol{x}_1\|_2}, \ldots, \frac{\boldsymbol{x}_K^\top}{\|\boldsymbol{x}_K\|_2} \right]^\top$ 以及 $\boldsymbol{v}' = \left[ \frac{\boldsymbol{v}_1^\top}{\|\boldsymbol{x}_1\|_2}, \ldots, \frac{\boldsymbol{v}_K^\top}{\|\boldsymbol{x}_K\|_2} \right]^\top$。由于 $L$ 是多组尺度不变的，我们有 $L(\boldsymbol{x}) = L(\widehat{\boldsymbol{x}})$ 且 $L(\boldsymbol{x} + \boldsymbol{v}) = L(\widehat{\boldsymbol{x}} + \boldsymbol{v}')$。将前面的论证应用于 $\widehat{\boldsymbol{x}}$ 和 $\boldsymbol{v}'$，证明即告完成。$\square$

**引理 C.3（Lemma C.3）.** *若 $L$ 是尺度不变的，则 $\|\nabla L(\boldsymbol{x})\|_2 \le \frac{\pi}{\|\boldsymbol{x}\|_2} \sup_{\|\boldsymbol{x}\| = 1} \left\| \nabla^2 L(\boldsymbol{x}) \right\|_2$。*

**引理 C.3 的证明.** 只需对所有 $\|\boldsymbol{x}\|_2 = 1$ 的 $\boldsymbol{x}$ 证明上述界。设 $\boldsymbol{x}^*$ 为 $L$ 在 $\mathbb{S}^{d-1}$ 上的任意局部极小点，$\gamma : [0, 1] \to \mathbb{S}^{d-1}$ 为满足 $\gamma(0) = \boldsymbol{x}^*$、$\gamma(1) = \boldsymbol{x}$ 的测地线。我们知道 $\{\gamma(t)\}_{t=0}^1$ 的长度 $\le \pi$，于是

$$
\|\nabla L(\boldsymbol{x})\| = \left\| \int_{t=0}^{1} \nabla^2 L(\gamma(t)) \frac{d\gamma(t)}{dt} \, dt \right\| \le \int_{t=0}^{1} \left\| \nabla^2 L(\gamma(t)) \right\|_2 \left\| \frac{d\gamma(t)}{dt} \right\|_2 \, dt \le \rho \cdot \pi
$$

**引理 C.4（Lemma C.4）.** *若 $L$ 是尺度不变的，则 $\sup_{\boldsymbol{x}, \boldsymbol{x}'} L(\boldsymbol{x}) - L(\boldsymbol{x}') \le \frac{\pi^2}{2} \sup_{\|\boldsymbol{x}\| = 1} \left\| \nabla^2 L(\boldsymbol{x}) \right\|_2$。*

**引理 C.4 的证明.** 与引理 C.3 的证明类似。$\square$

### C.2 概率

**定义 C.5（Definition C.5）.** 若随机变量 $X \in \mathbb{R}$ 的矩母函数满足

$$
\mathbb{E}[\exp(sX)] \le \exp\left( \frac{\sigma^2 s^2}{2} \right), \ \forall s \in \mathbb{R},
$$

则称其为以 $\sigma^2$ 为方差代理（variance proxy）的*亚高斯*（sub-Gaussian）随机变量（记作 $X \sim \mathrm{subG}(\sigma^2)$）。

在本工作中，我们还使用以下*条件亚高斯*（conditional subgaussian）的概念。若随机变量 $X \in \mathbb{R}$ 的矩母函数满足

$$
\mathbb{E}[\exp(sX)\mathbf{1}[\mathcal{E}]] \le \exp\left( \frac{\sigma^2 s^2}{2} \right), \ \forall s \in \mathbb{R},
$$

则称其为在事件 $\mathcal{E}$ 条件下以 $\sigma^2$ 为方差代理的*亚高斯*随机变量（记作 $X \sim \mathrm{subG}(\sigma^2, \mathcal{E})$）。

**引理 C.6（Lemma C.6，带条件的 Chernoff 界）.** *设 $X \sim \mathrm{subG}(\sigma^2, \mathcal{E})$。则对任意 $t > 0$，有*

$$
\mathbb{P}[X > t \wedge \mathcal{E}] \le \exp\left( -\frac{t^2}{2\sigma^2} \right), \quad \text{以及} \quad \mathbb{P}[X < -t \wedge \mathcal{E}] \le \exp\left( -\frac{t^2}{2\sigma^2} \right)
$$

*当 $\mathbb{P}[\mathcal{E}] = 1$ 时，我们得到标准的 Chernoff 界。设 $X \sim \mathrm{subG}(\sigma^2)$。则对任意 $t > 0$，有*

$$
\mathbb{P}[X > t] \le \exp\left( -\frac{t^2}{2\sigma^2} \right), \quad \text{以及} \quad \mathbb{P}[X < -t] \le \exp\left( -\frac{t^2}{2\sigma^2} \right)
$$

**引理 C.6 的证明.** 对任意 $s > 0$，有

$$
\mathbb{P}[X > t \wedge \mathcal{E}] = \mathbb{P}[e^{sX} \ge e^{st} \wedge \mathcal{E}] \le e^{-st} \mathbb{E}[e^{sX} \mathbf{1}[\mathcal{E}]] = \exp\left( -st + \frac{\sigma^2 s^2}{2} \right).
$$

取 $s = \frac{t}{\sigma^2}$，证明即告完成。$\square$

我们将用 $(\Omega, \Sigma, \mathbb{P})$ 表示概率空间，用 $\{\mathcal{F}_t\}_{t \in \mathbb{N}}$ 表示滤波（filtration）。

**引理 C.7（Lemma C.7，带条件的 Azuma 不等式）.** *设对所有 $t \ge 0$ 有 $\mathcal{E}_t \in \mathcal{F}_t$ 且 $\mathcal{E}_{t+1} \subset \mathcal{E}_t$。设 $\{X_t\}_{t \ge 1}$ 为鞅差（martingale difference）序列，且在 $\mathcal{F}_{t-1}$ 条件下为 $\mathrm{subG}(\sigma_t^2, \mathcal{E}_{t-1})$，即对一切 $t \ge 0$ 有 $\mathbb{E}[\exp(sX_t)\mathbf{1}[\mathcal{E}_{t-1}] \mid \mathcal{F}_{t-1}] \le \exp\left( \frac{s^2 \sigma_t^2}{2} \right)$。则 $\sum_{i=1}^{T} X_i$ 是 $\mathrm{subG}\left( \sum_{t=0}^{T-1} \sigma_t^2, \mathcal{E}_{T-1} \right)$。*

**证明.** 我们对 $T$ 做归纳。当 $T = 1$ 时，命题由假设直接成立。现在假设命题对 $T - 1$ 成立，则对任意 $s > 0$，有

$$
\begin{aligned}
\mathbb{E}\left[ \exp\left( s \sum_{i=1}^{T} X_i \right) \mathbf{1}[\mathcal{E}_{T-1}] \right]
&= \mathbb{E}\left[ \exp\left( s \sum_{i=1}^{T-1} X_i \right) \mathbf{1}[\mathcal{E}_{T-1}] \, \mathbb{E}\left[ \exp(sX_T)\mathbf{1}[\mathcal{E}_{t-1}] \mid \mathcal{F}_{T-1} \right] \right] \\
&\le \mathbb{E}\left[ \exp\left( s \sum_{i=1}^{T-1} X_i \right) \mathbf{1}[\mathcal{E}_{T-1}] \, \exp\left( \frac{s^2 \sigma_{T-1}^2}{2} \right) \right] \\
&\le \mathbb{E}\left[ \exp\left( s \sum_{i=1}^{T-1} X_i \right) \mathbf{1}[\mathcal{E}_{T-2}] \right] \exp\left( \frac{s^2 \sigma_{T-1}^2}{2} \right)
\end{aligned}
$$

于是我们得到 $\mathbb{E}\left[ \exp\left( s \sum_{i=1}^{T} X_i \right) \mathbf{1}[\mathcal{E}_{T-1}] \right] \le \exp\left( \frac{s^2 \sum_{t=0}^{T-1} \sigma_t^2}{2} \right)$。$\square$

### C.3 其他

**引理 C.8（Lemma C.8）.** *对任意 $t \in \mathbb{N}$，$k \in \mathbb{N}^+$，$0 < x < 1$，*

$$
\sum_{\tau=0}^{t} (1 - x)^{k\tau} \le \frac{e^{kx}}{kx}
$$

**引理 C.8 的证明.**

$$
\sum_{\tau=0}^{t} (1 - x)^{k\tau} \le \sum_{\tau=0}^{\infty} (1 - x)^{k\tau} \le \sum_{\tau=0}^{\infty} e^{-kx\tau} = \frac{1}{1 - e^{-kx}} \le \frac{e^{kx}}{kx},
$$

其中最后一步是因为 $e^x \ge 1 + x,\ \forall x \in \mathbb{R}$。$\square$

## D GD 收敛性的省略证明

**引理 4.2 的证明.** 这是引理 C.1 取 $\boldsymbol{x} = (1 - \eta\lambda)\boldsymbol{x}(t)$、$\boldsymbol{v} = -\eta\nabla L(\boldsymbol{x}(t))$ 时的特例。这里我们用到 $L$ 是尺度不变的假设，即 $\nabla L$ 是 $-1$-齐次的。由引理 2.3，这意味着 $\nabla L(\boldsymbol{x}) = \frac{\nabla L(\boldsymbol{x}(t))}{1 - \eta\lambda}$。$\square$

下面的引理处理 $\|\boldsymbol{x}(0)\|_2^2 < \pi^2 \rho \eta$ 的情形。

**引理 D.1（Lemma D.1）.** *设 $I = \left\{ T' \in \mathbb{N} \ \middle|\ \forall 0 \le t \le T',\ \|\boldsymbol{x}(t)\|_2^2 \le \pi^2 \rho \eta \ \wedge\ \|\nabla L(\overline{\boldsymbol{x}}(t))\|_2^2 > 8\pi^4 \rho^2 \lambda \eta \right\}$。设 $0 \in I$ 且 $T = \max I$。则 $T \le \frac{1}{6\lambda\eta}$ 且 $\|\boldsymbol{x}(T + 1)\|_2^2 \le \frac{2(\pi^2 \rho \eta)^2}{\|\boldsymbol{x}(0)\|_2^2}$。*

**引理 D.1 的证明.** 对任意 $t \le T$，有

$$
\begin{aligned}
\|\boldsymbol{x}(t + 1)\|_2^2 - \|\boldsymbol{x}(t)\|_2^2
&= \left( (1 - \lambda\eta)^2 - 1 \right) \|\boldsymbol{x}(t)\|_2^2 + \eta^2 \left\| \nabla L(\boldsymbol{x}(t)) \right\|_2^2 \\
&\ge -2\lambda\eta \|\boldsymbol{x}(t)\|_2^2 + \frac{\eta^2 \left\| \nabla L(\overline{\boldsymbol{x}}(t)) \right\|_2^2}{\|\boldsymbol{x}(t)\|_2^2} \\
&\ge -2\pi^2 \rho \lambda \eta^2 + 8\pi^2 \rho \lambda \eta^2 \\
&= 6\pi^2 \rho \lambda \eta^2.
\end{aligned}
$$

于是 $6\pi^2 \rho \lambda \eta^2 \cdot T \le \|\boldsymbol{x}(T)\|_2^2 - \|\boldsymbol{x}(0)\|_2^2 < \|\boldsymbol{x}(T)\|_2^2 \le \pi^2 \rho \eta$，由此推出 $T < \frac{1}{6\lambda\eta}$。此外，我们有

$$
\begin{aligned}
\|\boldsymbol{x}(T + 1)\|_2^2
&= (1 - \eta\lambda)^2 \|\boldsymbol{x}(T)\|_2^2 + \eta^2 \left\| \nabla L(\boldsymbol{x}(T)) \right\|_2^2 \\
&\le \|\boldsymbol{x}(T)\|_2^2 + \frac{\eta^2 \left\| \nabla L(\overline{\boldsymbol{x}}(T)) \right\|_2^2}{\|\boldsymbol{x}(T)\|_2^2} \\
&\le \|\boldsymbol{x}(T)\|_2^2 + \frac{\eta^2 \left\| \nabla L(\overline{\boldsymbol{x}}(T)) \right\|_2^2}{\|\boldsymbol{x}(0)\|_2^2} \\
&\le \pi^2 \rho \eta + \frac{\rho^2 \pi^2 \eta^2}{\|\boldsymbol{x}(0)\|_2^2} \\
&\le \frac{2(\pi^2 \rho \eta)^2}{\|\boldsymbol{x}(0)\|_2^2}.
\end{aligned}
$$

证明完毕。$\square$

**定理 D.2（Theorem D.2，GD+WD 的收敛速率）.** *设 $\eta\lambda \le \frac{1}{2}$。设 $\boldsymbol{x}(t)$ 为 GD (3) 的第 $t$ 步迭代，$T_0 = \left\lfloor \frac{1}{2\eta\lambda} \ln \frac{2\|\boldsymbol{x}(0)\|_2^2}{\rho \pi^2 \eta} \right\rfloor$。若 $\|\boldsymbol{x}(0)\|_2^2 \ge \pi^2 \rho \eta$，则有*

$$
\min_{t=0,\ldots,T_0} \|\nabla L(\overline{\boldsymbol{x}}(t))\|_2^2 \le 8\pi^4 \rho^2 \lambda \eta.
$$

**定理 D.2 的证明.** 我们首先断言：存在 $0 \le t \le T_0$，使得 $\|\boldsymbol{x}(t)\|_2^2 < \pi^2 \rho \eta$。

否则，由引理 4.2，对 $t = 0, \ldots, T_0$，有 $L(\boldsymbol{x}(t)) - L(\boldsymbol{x}(t + 1)) \le \frac{\eta}{2} \|\nabla L(\overline{\boldsymbol{x}}(t))\|_2^2$。注意

$$
\|\boldsymbol{x}(t + 1)\|_2^2 - (1 - \eta\lambda)^2 \|\boldsymbol{x}(t)\|_2^2 = \eta^2 \|\nabla L(\overline{\boldsymbol{x}}(t))\|_2^2.
$$

因此，我们有

$$
\begin{aligned}
\|\boldsymbol{x}(T_0)\|_2^2 - (1 - \eta\lambda)^{2T_0} \|\boldsymbol{x}(0)\|_2^2
&= \sum_{t=0}^{T_0-1} \eta^2 (1 - \eta\lambda)^{2(T_0 - t)} \left\| \nabla L(\overline{\boldsymbol{x}}(t)) \right\|_2^2 \\
&\le \sum_{t=0}^{T_0-1} \eta^2 \left\| \nabla L(\overline{\boldsymbol{x}}(t)) \right\|_2^2 \\
&\le \frac{\eta}{2} \left( L(\boldsymbol{x}(0)) - L(\boldsymbol{x}_{T_0-1}) \right) \\
&\le \frac{\eta \pi^2 \rho}{2}
\end{aligned}
$$

由 $T_0$ 的定义，我们有 $(1 - \eta\lambda)^{2T_0} \|\boldsymbol{x}(T_0)\|_2^2 \le e^{-2\eta\lambda T_0} \|\boldsymbol{x}(0)\|_2^2 \le \frac{\eta\pi^2\rho}{2}$。于是 $\|\boldsymbol{x}(T_0)\| \le \pi^2 \rho \eta$。

不失一般性，设 $T$ 为使 $\|\boldsymbol{x}(T)\|_2^2 < \pi^2 \rho \eta$ 的最小整数。由假设，$T \ge 1$。因此 $\|\boldsymbol{x}(T - 1)\|_2^2 \ge \pi^2 \rho \eta$。由于 $\|\boldsymbol{x}(T)\|_2^2 = (1 - \eta\lambda)^2 \|\boldsymbol{x}(T - 1)\|_2^2 + \eta^2 \|\nabla L(\overline{\boldsymbol{x}}(T - 1))\|_2^2$，我们有

$$
\|\nabla L(\overline{\boldsymbol{x}}(T - 1))\|_2^2 = \frac{\|\nabla L(\boldsymbol{x}(T - 1))\|_2^2}{\|\boldsymbol{x}(T - 1)\|_2^2} \le \eta^{-2} \left( \|\boldsymbol{x}(T)\|_2^2 - (1 - \eta\lambda)^2 \|\boldsymbol{x}(T - 1)\|_2^2 \right) \frac{1}{\|\boldsymbol{x}(T - 1)\|_2^2}.
$$

注意 $\|\boldsymbol{x}(T)\|_2^2 < \pi^2 \rho \eta$ 且 $\frac{\|\boldsymbol{x}(T)\|_2^2}{(1 - \lambda\eta)^2} \ge \|\boldsymbol{x}(T - 1)\|_2^2 \ge \pi^2 \rho \eta$，我们得出结论：

$$
\begin{aligned}
\|\nabla L(\overline{\boldsymbol{x}}(T - 1))\|_2^2
&\le \eta^{-2} \left( \|\boldsymbol{x}(T)\|_2^2 - (1 - \eta\lambda)^2 \|\boldsymbol{x}(T - 1)\|_2^2 \right) \frac{\|\boldsymbol{x}(T)\|_2^2}{(1 - \lambda\eta)^2} \\
&\le \frac{1 - (1 - \lambda\eta)^2}{\eta^2 (1 - \lambda\eta)^2} \left( \pi^2 \rho \eta \right)^2 \\
&\le 8\lambda\eta \pi^4 \rho^2,
\end{aligned}
$$

证明完毕。$\square$

将引理 D.1 与定理 D.2 相结合，即可去除定理 D.2 中的初始条件，从而完成定理 4.1 的证明。

## E SGD 收敛速率的省略证明

我们将用 $(\Omega, \Sigma, \mathbb{P})$ 表示概率空间，用 $\{\mathcal{F}_t\}_{t \in \mathbb{N}}$ 表示滤波，其中 $\mathcal{F}_t := \sigma(\{\gamma_i \mid 0 \le i \le t\})$ 是由 $\gamma_0, \ldots, \gamma_t$ 生成的 $\sigma$-代数。

**引理 E.1（Lemma E.1）.** $\|\nabla L_\gamma(\boldsymbol{x})\|_2^2 - \mathbb{E} \|\nabla L_\gamma(\boldsymbol{x})\|_2^2 \sim \mathrm{subG}\left( \frac{M^4}{4\|\boldsymbol{x}\|_2^4} \right)$。

**证明。**（引理 E.1）注意 $0 \le \|\nabla L_\gamma(x)\|_2^2 \le \frac{M^2}{\|x\|_2^2}$。该证明由 Hoeffding 引理立即得到（见 van Handel (2016) 中的引理 3.6）。$\square$

给定整数 $T \ge 0$，令 $\mathcal{E}_T$ 为如下事件：$\forall\, 0 \le t' \le t \le T-1$，

$$
\left|\sum_{\tau=t'}^{t}(1-\eta\lambda)^{4(t-\tau)}\left(\|\nabla L_{\gamma_\tau}(\overline{x}(\tau))\|_2^2 - \mathbb{E}\big[\|\nabla L_{\gamma_\tau}(\overline{x}(\tau))\|_2^2 \,\big|\, x(\tau)\big]\right)\right| \le e^{4\eta\lambda}\cdot\frac{M^2}{4}\sqrt{\frac{1}{\lambda\eta}\ln\frac{2T^2}{\delta}}.
\tag{10}
$$

**引理 E.2（Lemma E.2）。** 对任意 $0 \le t' \le t \le T-1$，

$$
\sum_{\tau=t'}^{t}(1-\eta\lambda)^{4(t-\tau)}\left(\|\nabla L_{\gamma_\tau}(\overline{x}(\tau))\|_2^2 - \mathbb{E}\big[\|\nabla L_{\gamma_\tau}(\overline{x}(\tau))\|_2^2 \,\big|\, x(\tau)\big]\right) \sim \mathrm{subG}\left(\frac{e^{8\eta\lambda}M^4}{32}\right)
$$

因此由引理 C.6 可得 $\mathbb{P}[\mathcal{E}_T] \ge 1-\delta$。

**引理 E.2 的证明。** 注意由引理 C.8 有 $\sum_{\tau=t'}^{t}(1-\eta\lambda)^{8(t-\tau)}\frac{M^4}{4} \le \frac{e^{8\eta\lambda}}{32}$。于是由 Azuma 不等式（Azuma inequality）与引理 E.1，我们得到下述鞅（martingale，其各项为鞅差分序列，martingale difference sequence）

$$
\sum_{\tau=t'}^{t}(1-\eta\lambda)^{4(t-\tau)}\left(\|\nabla L_{\gamma_\tau}(\overline{x}(\tau))\|_2^2 - \mathbb{E}\big[\|\nabla L_{\gamma_\tau}(\overline{x}(\tau))\|_2^2 \,\big|\, x(\tau)\big]\right)
$$

是 $\frac{e^{8\eta\lambda}}{32}$-次高斯（sub-Gaussian）的。

由引理 C.6，对任意 $0 \le t' \le t \le T-1$，式 (10) 以至少 $\frac{\delta}{T^2}$ 的概率成立。再应用并集界（union bound）即完成证明。$\square$

**引理 E.3（Norm Lower Bound，范数下界）。** 在条件 4.4 下，并额外假设 $\eta\lambda \le \frac{1}{2}$。在 $\mathcal{E}_T$ 上，对任意 $t \ge 0$ 有

$$
\eta^{-2}\|x(t)\|_2^4 \ge \frac{1-\eta\lambda}{2\eta\lambda}\left(1-e^{-4t\eta\lambda(1-\eta\lambda)}\right)\underline{\sigma}^2 - \frac{1}{2}(1-\eta\lambda)^2 M^2 e^{4\eta\lambda}\sqrt{\frac{1}{\lambda\eta}\ln\frac{2T^2}{\delta}}
\tag{11}
$$

当 $\frac{\underline{\sigma}^2}{12\eta\lambda} \ge \frac{M^2}{2}e^{4\eta\lambda}\sqrt{\frac{1}{\lambda\eta}\ln\frac{2T^2}{\delta}}$ 时，上述条件可简化为：在 $\mathcal{E}_T$ 上，对任意 $\frac{1}{\eta\lambda} \le t \le T$，

$$
\eta^{-2}\|x(t)\|_2^4 \ge \frac{5(1-\eta\lambda)^2\underline{\sigma}^2}{12\eta\lambda} - \frac{(1-\eta\lambda)^2\underline{\sigma}^2}{6\eta\lambda} = \frac{(1-\eta\lambda)^2\underline{\sigma}^2}{4\eta\lambda},
\tag{12}
$$

在上述不等式中，我们还用到了事实 $1 - e^{-4(1-\eta\lambda)} \ge \frac{5}{6}$，它由 $\eta\lambda \le 0.5$ 蕴含。

**引理 E.3 的证明。** 由于 $L_\gamma$ 是尺度不变损失（scale invariant loss），由定理 2.2，我们有

$$
\|x(t+1)\|_2^2 = (1-\eta\lambda)^2\|x(t)\|_2^2 + \eta^2\frac{\|\nabla L_{\gamma_t}(\overline{x}(t))\|_2^2}{\|x(t)\|_2^2}.
\tag{13}
$$

对式 (13) 两边平方，得

$$
\|x(t+1)\|_2^4 = (1-\eta\lambda)^4\|x(t)\|_2^4 + 2(1-\eta\lambda)^2\eta^2\|\nabla L_\gamma(\overline{x}(t))\|_2^2 + \frac{\eta^4\|\nabla L_{\gamma_t}(\overline{x}(t))\|_2^4}{\|x(t)\|_2^4}.
\tag{14}
$$

因此

$$
\begin{aligned}
\eta^{-2}\|x(t+1)\|_2^4 &\ge 2\sum_{\tau=0}^{t}(1-\eta\lambda)^{4(t-\tau)+2}\|\nabla L_{\gamma_\tau}(\overline{x}(\tau))\|_2^2 \\
&\ge 2\sum_{\tau=0}^{t}(1-\eta\lambda)^{4(t-\tau)+2}\mathbb{E}\|\nabla L_{\gamma_\tau}(x(\tau))\|_2^2 \\
&\quad + 2\sum_{\tau=0}^{t}(1-\eta\lambda)^{4(t-\tau)+2}\left(\|\nabla L_{\gamma_\tau}(\overline{x}(\tau))\|_2^2 - \mathbb{E}\|\nabla L_{\gamma_\tau}(x(\tau))\|_2^2\right).
\end{aligned}
$$

我们还有

$$
\sum_{\tau=0}^{t}(1-\eta\lambda)^{4(t-\tau)} \ge \sum_{\tau=0}^{t}e^{-4(t-\tau)\eta\lambda(1-\eta\lambda)} = \frac{1-e^{-4t\eta\lambda(1-\eta\lambda)}}{1-e^{-4\eta\lambda(1-\eta\lambda)}} \ge \frac{1-e^{-4t\eta\lambda(1-\eta\lambda)}}{4\eta\lambda(1-\eta\lambda)}.
$$

因此，在 $\mathcal{E}_T$ 条件下，对任意 $t \ge 0$ 有

$$
\eta^{-2}\|x(t)\|_2^4 \ge \frac{1-\eta\lambda}{2\eta\lambda}\left(1-e^{-4t\eta\lambda(1-\eta\lambda)}\right)\underline{\sigma}^2 - \frac{1}{2}(1-\eta\lambda)^2 M^2 e^{4\eta\lambda}\sqrt{\frac{1}{\lambda\eta}\ln\frac{2T^2}{\delta}}
$$

证明完成。$\square$

**引理 E.4（Norm upper bound，范数上界）。** 在条件 4.4 下，并额外假设 $\eta\lambda \le 0.1$。令 $T_0 = \lceil\frac{1}{\eta\lambda}\rceil$。设 $t^*$ 为 $\{0,\ldots,T_0-1\}$ 中最早满足 $\eta^{-2}\|x(t)\|_2^4 \ge \frac{e^8(1-\eta\lambda)^2\underline{\sigma}^2}{4\eta\lambda}$ 的步骤 $t$；若该情形在 $\{0,\ldots,T_0-1\}$ 中不发生，则记 $t^* = T_0$。对 $t^* = T_0$ 的情形，我们有 $\eta^{-2}\|x(T_0)\|_2^4 \le \frac{(1-\eta\lambda)^2\underline{\sigma}^2}{4\eta\lambda}$。在 $\mathcal{E}_T$ 上，对任意 $t \ge t^*$，

$$
\eta^{-2}\|x(t+1)\|_2^4 \le e^{-4\lambda\eta(t-t^*)}\max\left\{2M^2 e^{\left|\ln\frac{2e^4M^2}{\|x(0)\|_2^4\eta^{-2}}\right|},\, e^4\frac{\underline{\sigma}^2}{\eta\lambda}.\right\} + \frac{\overline{\sigma}^2}{\eta\lambda}.
\tag{15}
$$

因此，存在 $T_1 = T_0 + \frac{1}{4\eta\lambda}\max\left\{\ln\frac{M^2\eta\lambda}{\overline{\sigma}^2} + \left|\ln\frac{2e^4M^2}{\|x(0)\|_2^4\eta^{-2}}\right|,\, 4\right\}$，使得 $\forall\, t \ge T_1$，$\eta^{-2}\|x(t+1)\|_2^4 \le \frac{2\overline{\sigma}^2}{\eta\lambda}$。

**引理 E.4 的证明。** 若 $t^* < T_0$，则在 $\mathcal{E}_T$ 条件下，对任意 $t^* \le t < T_0$，

$$
\eta^{-2}\|x_t\|_2^4 \ge (1-\eta\lambda)^{4(t-t^*)}\eta^{-2}\|x(t^*)\|_2^4 \ge (1-\eta\lambda)^{4(T_0-1)}\eta^{-2}\|x(t^*)\|_2^4 \ge \frac{(1-\eta\lambda)^2\underline{\sigma}^2}{4\eta\lambda}
$$

因此，对任意 $t \ge t^*$，我们有

$$
\begin{aligned}
\eta^{-2}\|x(t+1)\|_2^4
=&(1-\eta\lambda)^4\eta^{-2}\|x(t)\|_2^4 + 2(1-\lambda\eta)^2\|\nabla L_\gamma(\overline{x}(t))\|_2^2 + \frac{\|\nabla L_{\gamma_t}(\overline{x}(t))\|_2^4}{\|x(t)\|_2^4}\eta^{-2} \\
=&(1-\eta\lambda)^{4(t+1-t^*)}\eta^{-2}\|x(t^*)\|_2^4
+ \underbrace{2\sum_{\tau=t^*}^{t}(1-\eta\lambda)^{4(t-\tau)+2}\mathbb{E}\big[\|\nabla L_{\gamma_\tau}(x(\tau))\|_2^2 \,\big|\, x(\tau)\big]}_{(A)} \\
&+ \underbrace{2\sum_{\tau=t^*}^{t}(1-\eta\lambda)^{4(t-\tau)+2}\left(\|\nabla L_{\gamma_\tau}(\overline{x}(\tau))\|_2^2 - \mathbb{E}\big[\|\nabla L_{\gamma_\tau}(x(\tau))\|_2^2 \,\big|\, x(\tau)\big]\right)}_{(B)} \\
&+ \underbrace{\sum_{\tau=t^*}^{t}(1-\eta\lambda)^{4(t-\tau)}\frac{\|\nabla L_{\gamma_\tau}(\overline{x}(\tau))\|_2^4}{\|x(\tau)\|_2^4}\eta^{-2}}_{(C)}.
\end{aligned}
\tag{16}
$$

下面我们将在 $\mathcal{E}_T$ 上分别给出项 (A)、(B)、(C) 的上界。

(A). 由引理 C.8，我们有

$$
(A) \le 2\sum_{\tau=t^*}^{t}(1-\eta\lambda)^{4(t-\tau)+2}\overline{\sigma}^2 \le \frac{(1-\eta\lambda)^2e^{4\eta\lambda}}{2\eta\lambda}\overline{\sigma}^2 \le \frac{e^{0.2}}{2\eta\lambda}\overline{\sigma}^2,
\tag{17}
$$

其中最后一步用到了 $\eta\lambda \le 0.1$ 以及对任意 $0 \le x \le 1$ 有 $e^x(1-x) \le 1$。

(B). 由事件 $\mathcal{E}_T$ 的定义，我们有

$$
(B) \le (1-\eta\lambda)^2\frac{M^2}{2}e^{4\eta\lambda}\sqrt{\frac{1}{\lambda\eta}\ln\frac{2T^2}{\delta}} \le \frac{(1-\eta\lambda)^2}{6\eta\lambda}\underline{\sigma}^2
\tag{18}
$$

(C). 结合上述分析与引理 E.3，我们可知在 $\mathcal{E}_T$ 条件下，对任意 $t \ge t^*$，成立 $\|x(t)\|_2^4/\eta^2 \ge \frac{(1-\eta\lambda)^2\underline{\sigma}^2}{4\eta\lambda}$。

因此，由引理 C.8，我们有

$$
(C) \le \frac{4\eta\lambda M^4}{\underline{\sigma}^2}\sum_{\tau=t^*}^{t}(1-\eta\lambda)^{4(t-\tau)-2} \le \frac{e^{4\eta\lambda}M^4}{(1-\eta\lambda)^2\underline{\sigma}^2}
\tag{19}
$$

在条件 4.4 下，我们可以进一步把 $(C)$ 上界为

$$
\frac{\underline{\sigma}^2}{9\eta\lambda e^{4\eta\lambda}(1-\eta\lambda)^2} \le \frac{\underline{\sigma}^2}{9\times\frac{8}{9}\times\frac{7}{8}\eta\lambda} = \frac{\underline{\sigma}^2}{7\eta\lambda},
$$

其中用到了 $\eta\lambda \le 0.1$ 的事实。

剩下要做的是给出 $\eta^{-2}\|x(t^*)\|_2^4$ 的上界。我们分如下三种情形分别讨论：

- $t^* = 0$。此时 $\eta^{-2}\|x(t^*)\|_2^4 = \eta^{-2}\|x(0)\|_2^4$。

- $1 \le t^* \le T_0-1$。此时我们有

$$
\eta^{-1}\|x_{t^*-1}\|_2^2 \ge (1-\eta\lambda)^{2(t^*-1)}\eta^{-1}\|x(0)\|_2^2 \ge e^{-4(T_0-1)\eta\lambda}\eta^{-1}\|x(0)\|_2^2 \ge e^{-4}\|x(0)\|_2^2\eta^{-1}.
$$

于是可得

$$
\begin{aligned}
\eta^{-1}\|x(t^*)\|_2^2
=&(1-\eta\lambda)^2\eta^{-1}\|x_{t^*-1}\|_2^2 + \frac{\|\nabla L_{\gamma_{t^*-1}}(\overline{x}(t^*-1))\|_2^2}{\|x_{t^*-1}\|_2^2}\eta^{-1} \\
\le& (1-\eta\lambda)^2\sqrt{\frac{e^8(1-\eta\lambda)^2\underline{\sigma}^2}{4\eta\lambda}} + e^4\frac{M^2}{\|x(0)\|_2^2\eta^{-1}} \\
\le& 2\max\left\{\sqrt{\frac{e^8\underline{\sigma}^2}{4\eta\lambda}},\, e^4\frac{M^2}{\|x(0)\|_2^2\eta^{-1}}\right\}
\end{aligned}
$$

- $t^* = T_0$。此时有 $\eta^{-2}\|x(t^*)\|_2^4 \le \frac{(1-\eta\lambda)^2\underline{\sigma}^2}{4\eta\lambda}$。

对三种情形取最大值，得

$$
\eta^{-2}\|x(t^*)\|_2^4 \le \max\left\{2e^4M^2 e^{\left|\ln\frac{2e^4M^2}{\|x(0)\|_2^4\eta^{-2}}\right|},\, e^8\frac{\underline{\sigma}^2}{\eta\lambda}.\right\}
\tag{20}
$$

把 (20) 代回 (16)，我们得到：对任意 $t \ge t^*$，

$$
\begin{aligned}
\eta^{-2}\|x(t+1)\|_2^4
=&(1-\eta\lambda)^{4\eta\lambda(t+1-t^*)}\eta^{-2}\|x(t^*)\|_2^4 + (A) + (B) + (C) \\
\le& e^{-4\lambda\eta(t-t^*)}\max\left\{2M^2 e^{\left|\ln\frac{2e^4M^2}{\|x(0)\|_2^4\eta^{-2}}\right|},\, e^4\frac{\underline{\sigma}^2}{\eta\lambda}.\right\} + \frac{\overline{\sigma}^2}{\eta\lambda},
\end{aligned}
\tag{21}
$$

其中最后一步用到了事实 $(0.5e^{0.2} + \frac{1}{6} + \frac{1}{7} \approx 0.9202 < 1)$。

因此存在 $T_1 = T_0 + \frac{1}{4\eta\lambda}\max\left\{\ln\frac{M^2\eta\lambda}{\overline{\sigma}^2} + \left|\ln\frac{2e^4M^2}{\|x(0)\|_2^4\eta^{-2}}\right|,\, 4\right\}$，使得对全体 $t \ge T_1$，$\eta^{-2}\|x(t)\|_2^4 \le \frac{2\overline{\sigma}^2}{\eta\lambda}$。$\square$

**定理 4.5（Theorem 4.5，SGD+WD，即带权重衰减（weight decay）的 SGD）。** 设 $x(t)$ 由 SGD (5) 定义。对 $\eta\lambda \le 0.1$，在条件 4.4 下，以概率 $1-5\delta$，

$$
\forall\, T_1 \le t \le T-1, \quad \frac{\underline{\sigma}^2}{2} \le \frac{2\lambda}{\eta}\|x(t)\|_2^4 \le 4\overline{\sigma}^2,
\tag{6}
$$

且

$$
\begin{aligned}
\frac{1}{T-T_1}\sum_{t=T_1}^{T-1}\|\nabla L(\overline{x}(t))\|_2^2
&\le \frac{\pi^2\rho\overline{\sigma}}{(T-T_1)\sqrt{2\eta\lambda}} + 4\sqrt{\eta\lambda}\frac{\rho\overline{\sigma}^3}{\underline{\sigma}^2} \\
&\quad + \sqrt{\frac{\ln\frac{2}{\delta}}{T-T_1}}\,4\,\frac{\pi\rho M\overline{\sigma}}{\underline{\sigma}} + \sqrt{\frac{\ln\frac{2}{\delta}}{T-T_1}}\,4\sqrt{\lambda\eta}\,\frac{M^2\rho\overline{\sigma}}{\underline{\sigma}^2},
\end{aligned}
\tag{7}
$$

其中 $T_1 = \frac{1}{4\eta\lambda}\max\left\{\ln\frac{M^2\eta\lambda}{\overline{\sigma}^2} + \left|\ln\frac{2e^4M^2}{\|x(0)\|_2^4\eta^{-2}}\right|,\, 8\right\}$。

**证明。** 由引理 C.1，我们有

$$
L(x(t+1)) - L(x_t) \le -\frac{\eta}{1-\eta\lambda}\frac{\langle\nabla L(\overline{x}(t)), \nabla L_{\gamma_t}(\overline{x}(t))\rangle}{\|x(t)\|_2^2} + \frac{\rho\eta^2\|\nabla L_{\gamma_t}(\overline{x}(t))\|_2^2}{2(1-\eta\lambda)^2\|x(t)\|_2^4}
$$

对 $t = T_1$ 到 $T-1$ 求和，得

$$
\begin{aligned}
&\sum_{t=T_1}^{T-1}\eta\,\|\nabla L(\overline{x}(t))\|_2^2\|x(t)\|_2^{-2} = \sum_{t=T_1}^{T-1}\eta\,\|\nabla L(x(t))\|_2^2 \\
\le&\, (1-\eta\lambda)\left(L(x_{T_1}) - L(x_T)\right)
+ \underbrace{\sum_{t=T_1}^{T-1}\frac{\rho\eta^2\mathbb{E}\big[\|\nabla L_{\gamma_t}(\overline{x}(t))\|_2^2 \,\big|\, x(t)\big]}{2(1-\eta\lambda)\|x(t)\|_2^4}}_{(A)} \\
&+ \underbrace{\sum_{t=T_1}^{T-1}\frac{\eta\left\langle\nabla L(\overline{x}(t)), \nabla L(\overline{x}(t)) - \nabla L_{\gamma_t}(\overline{x}(t))\right\rangle}{\|x(t)\|_2^2}}_{(B)} \\
&+ \underbrace{\sum_{t=T_1}^{T-1}\frac{\rho\eta^2\left(\|\nabla L_{\gamma_t}(\overline{x}(t))\|_2^2 - \mathbb{E}\big[\|\nabla L_{\gamma_t}(\overline{x}(t))\|_2^2 \,\big|\, x(t)\big]\right)}{2(1-\eta\lambda)\|x(t)\|_2^4}}_{(C)}
\end{aligned}
$$

下面我们将分别给出 (A)、(B)、(C) 的高概率（high probability）界。为方便起见，我们用 $A(t), B(t), C(t)$ 表示 (A)、(B)、(C) 中的第 $t$ 项。

**断言 E.4.1（Claim E.4.1）。** $\mathcal{E}_T \Longrightarrow \forall\, T_1 \le t \le T$，$A(t) \le 2\sqrt{2}\rho\eta\lambda\frac{\overline{\sigma}^2}{\underline{\sigma}^2}$

**断言 E.4.2（Claim E.4.2）。** $(B) = \sum_{t=T_1}^{T-1}B(t)$ 是 $\mathrm{subG}\left((T-T_1)\frac{4\pi^2\lambda\eta\rho^2M^2}{\underline{\sigma}^2},\, \mathcal{E}_T\right)$

**断言 E.4.3（Claim E.4.3）。** $(C) = \sum_{t=T_1}^{T-1}C(t)$ 是 $\mathrm{subG}\left((T-T_1)\frac{4\rho^2\lambda^2\eta^2M^4}{\underline{\sigma}^4},\, \mathcal{E}_T\right)$

这里断言 E.4.1 由 $2(1-\eta\lambda) \ge \sqrt{2}$ 与引理 E.3 得到。注意由 $T_1$ 的选取，我们可以用引理 E.3 与 E.4 给出 $\|x(t)\|_2$ 的上下界，即 $\frac{\underline{\sigma}^2}{4\eta\lambda} \le \eta^{-2}\|x(t)\|_2^2 \le \frac{2\overline{\sigma}^2}{\eta\lambda}$。于是断言 E.4.2 与 E.4.3 是引理 C.7 的直接推论。

于是我们以 $1-5\delta$ 的概率得到

$$
\sqrt{\frac{\lambda\eta}{2\overline{\sigma}^2}}\,\frac{1}{T-T_1}\sum_{t=T_1}^{T-1}\|\nabla L(\overline{x}(t))\|_2^2
\le \frac{L(x(T_1)) - \min_x L(x)}{T-T_1} + 2\sqrt{2}\rho\eta\lambda\frac{\overline{\sigma}^2}{\underline{\sigma}^2}
$$

$$
+ \sqrt{\frac{8\lambda\eta\ln\frac{2}{\delta}}{T-T_1}}\,\frac{\pi\rho M}{\underline{\sigma}} + \sqrt{\frac{8\ln\frac{2}{\delta}}{T-T_1}}\,\lambda\eta\frac{M^2\rho}{\underline{\sigma}^2},
$$

整理该式并应用引理 C.4，得到

$$
\begin{aligned}
\frac{1}{T-T_1}\sum_{t=T_1}^{T-1}\|\nabla L(\overline{x}(t))\|_2^2
&\le \frac{\pi^2\rho\overline{\sigma}}{(T-T_1)\sqrt{2\eta\lambda}} + 4\sqrt{\eta\lambda}\frac{\rho\overline{\sigma}^3}{\underline{\sigma}^2} \\
&\quad + \sqrt{\frac{\ln\frac{2}{\delta}}{T-T_1}}\,\frac{4\pi\rho M\overline{\sigma}}{\underline{\sigma}} + \sqrt{\frac{\ln\frac{2}{\delta}}{T-T_1}}\,4\sqrt{\lambda\eta}\,\frac{M^2\rho\overline{\sigma}}{\underline{\sigma}^2}.
\end{aligned}
$$

由条件 4.4，我们有 $\frac{\underline{\sigma}^2}{M^2} \ge 3\sqrt{\lambda\eta\ln\frac{2}{\delta}}$，于是

$$
\frac{1}{T-T_1}\sum_{t=T_1}^{T-1}\|\nabla L(\overline{x}(t))\|_2^2 \le \frac{\pi^2\rho\overline{\sigma}}{(T-T_1)\sqrt{2\eta\lambda}} + 4\sqrt{\eta\lambda}\frac{\rho\overline{\sigma}^3}{\underline{\sigma}^2} + \frac{4}{3}\sqrt{\frac{1}{(T-T_1)\eta\lambda}}\,\pi\rho\underline{\sigma} + \sqrt{\frac{1}{T-T_1}}\,\frac{4\rho\overline{\sigma}}{3}.
$$

证明完成。$\square$

## F 带相对全局裁剪（relative global clipping）的 SGD 收敛的省略证明

**裁剪（clipping）SGD 的范数动力学：**

$$
\|x(t+1)\|_2^2 = (1-\eta\lambda)^2\|x(t)\|_2^2 + \eta^2\min\left\{\frac{\|\nabla L_\gamma(x(t))\|_2^2}{\|x(t)\|_2^2},\, \frac{2\lambda C}{\eta}\|x(t)\|_2^2\right\}.
\tag{22}
$$

**引理 F.1（Lemma F.1，$G_{P,C}$ 的一般性质）。** 对任意 $C > 1$ 与支撑在 $\mathbb{R}_{\ge 0}$ 上的测度 $P$，成立：

1. $G_{P,C}$ 连续且凹；
2. $\sup_{\mu \ge 0} G_{P,C}(\mu) = G_{P,C}\left(\frac{1}{C}M_{P,\frac{1}{C}}\right)$；
3. $\frac{1}{C}M_{P,\frac{1}{C}} \le \mu_{P,C} \le \mu_P$，其中 $\mu_P$ 为 $P$ 的期望。

**引理 F.1 的证明。** (1). 注意 $\min\{x,\cdot\}$ 对任意 $x$ 都是连续凹函数，故 $G_{P,C}$ 是凹函数。(2). 当 $G_{P,C}$ 可微时，有 $G'_{P,C}(\mu) = CF'_{P,C}(C\mu) - 1$。令 $G'_{P,C}(\mu) = 0$ 意味着 $F'_{P,C}(C\mu) = \frac{1}{C}$。注意 $F'_{P,C}(C\mu) = \mathbb{P}_{t\sim P}[t > F_{P,C}]$，可知 $G'_{P,C}\left(\frac{1}{C}M_{P,\frac{1}{C}}\right) = 0$。由凹性，$\sup_{\mu \ge 0} G_{P,C}(\mu) = G_{P,C}\left(\frac{1}{C}M_{P,\frac{1}{C}}\right)$。利用对无穷小 $\delta$ 必有 $G_{P,C}(\mu)$ 大于 $G_{P,C}(\mu \pm \delta)$ 这一事实，该论证可以容易地推广到不可微的情形。(3). 首先注意 $F_{P,C}\left(M_{P,\frac{1}{C}}\right) = \mathbb{E}_{t\sim P}\left[\min\left\{t, M_{P,\frac{1}{C}}\right\}\right] \ge M_{P,\frac{1}{C}}\cdot\mathbb{P}_{t\sim P}\left[t \ge M_{P,\frac{1}{C}}\right] = \frac{1}{C}M_{P,\frac{1}{C}}$。换言之，$G_{P,C}\left(\frac{1}{C}M_{P,\frac{1}{C}}\right) \ge 0$。

现在假设 $\frac{1}{C}M_{P,\frac{1}{C}} > \mu_{P,C}$。若 $G_{P,C}\left(\frac{1}{C}M_{P,\frac{1}{C}}\right) = 0$，则由定义有 $\frac{1}{C}M_{P,\frac{1}{C}} \le \mu_{P,C}$。若 $G_{P,C}\left(\frac{1}{C}M_{P,\frac{1}{C}}\right) > 0$，则由凹性有 $G_{P,C}(\mu_{P,C}) > 0$，矛盾！

**定理 F.2（Theorem F.2）。** [$F_{P,C}(C\mu) = \mu$ 的解的分类]

1. 若 $P[x=0] < 1-\frac{1}{C}$，则 $F_{P,C}(C\mu) = \mu$ 恰有两个解，即 $0$ 与 $\mu_{P,C} > 0$；
2. 若 $P[x=0] = 1-\frac{1}{C}$，则对所有 $0 \le \mu \le \frac{1}{C}M_{P,C}$ 都有 $F_{P,C}(C\mu) = \mu$，且 $\mu_{P,C} = \frac{1}{C}M_{P,C}$；
3. 若 $P[x=0] > 1-\frac{1}{C}$，则 $F_{P,C}(C\mu) = \mu$ 只有一个解，即 $\mu_{P,C} = 0$。

**证明。** 假设存在两个解 $0 < \mu_1 < \mu_2$。由凹性，我们有 $\forall\, 0 \le \mu \le \mu_2$，$G_{P,C}(\mu) = 0$。于是 $0 = G_{P,C}(0) + G_{P,C}(\mu_2) = 2g\left(\frac{\mu_2}{2}\right)$，这意味着

$$
\mathbb{E}_{t\sim P}\left[\min\{t, C\mu_2\}\right] = 2\mathbb{E}_{t\sim P}\left[\min\left\{t, \frac{C\mu_2}{2}\right\}\right] = \mathbb{E}_{t\sim P}\left[\min\{2t, C\mu_2\}\right],
$$

即 $\mathbb{P}_{t\sim P}\left[t \ge C\mu_2 \vee t = 0\right] = 1$。于是对任意 $0 \le \mu \le \mu_2$，有 $G_{P,C}(\mu) = C\mu\,\mathbb{P}\left[x \ge C\mu_2\right] - \mu = 0$，这意味着 $\mu_2 = \frac{1}{C}M_{P,\frac{1}{C}}$ 且 $P[x=0] = 1-\frac{1}{C}$！

**引理 F.3（Lemma F.3）。** 在假设 4.7 下，对全体 $x \neq 0$ 成立 $G_{P,C_x}\left(\frac{1}{C}M_{P_x,\frac{1}{C}}\right) \ge \alpha_C\mu_{P_x,C}$。

**引理 F.3 的证明。** 由定义，

$$
G_{P,C_x}\left(\frac{1}{C}M_{P_x,\frac{1}{C}}\right) = \mathbb{E}_{t\sim P_x}\big[t\mathbb{1}[t < M_{P_x,C}]\big] + \left(\mathbb{P}_{t\sim P_x}\big[t \ge M_{P_x,C}\big] - \frac{1}{C}\right)\cdot M_{P_x,C}.
\tag{23}
$$

由 $\frac{1}{C}$-中位数的定义，第二项非负。再应用假设 4.7 即完成证明。$\square$

**引理 F.4（Lemma F.4，$G_{P_x,C}$ 的下界与上界）。** 在假设 4.7 下，成立：

1. $G_{P_x,C}(\mu) \ge \alpha_C\mu$，对 $0 \le \mu \le \frac{\mu_{P_x,C}}{2}$；
2. $G_{P_x,C}(\mu) \ge \alpha_C(\mu_{P_x,C} - \mu)$，对 $\frac{\mu_{P_x,C}}{2} \le \mu \le \mu_{P_x,C}$；
3. $G_{P_x,C}(\mu) \le -\alpha_C(\mu - \mu_{P_x,C})$，对 $\mu \ge \mu_{P_x,C}$。

**引理 F.4 的证明。** 由引理 F.3，假设 4.7 蕴含对全体 $x \neq 0$ 有 $G_{P,C_x}\left(\frac{1}{C}M_{P_x,\frac{1}{C}}\right) \ge \alpha_C\mu_{P_x,C}$。进一步注意 $G_{P,C_x}(0) = G_{P,C_x}(\mu_{P_x,C}) = 0$。断言 (a)、(b)、(c) 由 $G_{P,C_x}$ 的凹性立即得到。$\square$

上述不等式还直接蕴含以下以 $\underline{\mu}_C$ 与 $\overline{\mu}_C$ 为阈值的版本。

**引理 F.5（Lemma F.5，$G_{P_x,C}$ 的一致下界与上界）。** 在假设 4.7 下，对 $\|x\|_2 = 1$ 成立：

1. $G_{P_x,C}(\mu) \ge \alpha_C\mu$，对 $0 \le \mu \le \frac{\underline{\mu}_C}{2}$；
2. $G_{P_x,C}(\mu) \ge \alpha_C(\underline{\mu}_C - \mu)$，对 $\frac{\underline{\mu}_C}{2} \le \mu \le \underline{\mu}_C$；
3. $G_{P_x,C}(\mu) \le -\alpha_C(\mu - \overline{\mu}_C)$，对 $\mu \ge \overline{\mu}_C$；
4. $G_{P_x,C}(\mu) \ge \frac{\alpha_C\mu}{4}$，对 $0 \le \mu \le \frac{4\underline{\mu}_C}{5}$；（第 4 条由性质 1 与 2 得到。）

为方便起见，我们定义 $R_t := \frac{2\lambda}{\eta}\|x(t)\|_2^2$，$g_t := \|\nabla L_{\gamma_t}(x(t))\|_2^2$，$\widehat{g}_t := \min\{CR_t, g_t\}$，$\widetilde{g}_t := R_t\widehat{g}_t = \min\left\{CR_t^2, \|\nabla L_{\gamma_t}(\overline{x}(t))\|_2^2\right\}$ 以及 $\overline{g}_t := \frac{\widehat{g}_t}{R_t} = \min\left\{C, \frac{\|\nabla L_{\gamma_t}(\overline{x}(t))\|_2^2}{R_t}\right\}$。于是我们有 $\mathbb{E}\big[\widehat{g}_t \,\big|\, x(t)\big] = \mu_{P_{x(t)},C}$。我们进一步定义 $\beta_l := 1 - 2\lambda^2\eta^2 + \eta^4\lambda^4 - 4\eta\lambda\alpha_C(1-\eta\lambda)^2 = 1 - 4\eta\lambda\alpha_C + O(\eta^2\lambda^2)$ 以及 $\beta_u := 1 - 2\lambda^2\eta^2 + \eta^4\lambda^4 - 4\eta\lambda\alpha_C(1-\eta\lambda)^2 + 4C^2\eta^2\lambda^2 = 1 - 4\eta\lambda\alpha_C + O(\eta^2\lambda^2)$。

给定整数 $T \ge 0$，令 $\mathcal{E}_T^1$ 为如下事件：$\forall\, 0 \le t' \le t \le T$，

$$
\left|\sum_{s=t'}^{t}\beta_l^{\,t-s}\left(\widetilde{g}_s - \mathbb{E}\big[\widetilde{g}_s \,\big|\, x(s)\big]\right)\mathbb{1}\left[R_s^2 \le \underline{\mu}_C\right]\right| \le \sqrt{C}\,\underline{\mu}_C\sqrt{\frac{1}{1-\beta_l^{\,2}}\ln\frac{2T^2}{\delta}}.
$$

令 $\mathcal{E}_T^2$ 为如下事件：$\forall\, 0 \le t' \le t \le T$，

$$
\left|\sum_{s=t'}^{t}\beta_l^{\,t-s}\left(\widetilde{g}_s - \mathbb{E}\big[\widetilde{g}_s \,\big|\, x(s)\big]\right)\mathbb{1}\left[R_s^2 \le 2\overline{\mu}_C\right]\right| \le 2\sqrt{C}\,\overline{\mu}_C\sqrt{\frac{1}{1-\beta_l^{\,2}}\ln\frac{2T^2}{\delta}}.
$$

令 $\mathcal{E}_T^3$ 为如下事件：$\forall\, 0 \le t' \le t \le T$，

$$
\left|\sum_{s=t'}^{t}\overline{g}_s - \mathbb{E}\big[\overline{g}_s \,\big|\, x(s)\big]\right| \le C\sqrt{T\ln\frac{2T^2}{\delta}}.
$$

**引理 F.6（Lemma F.6）。** $\mathbb{P}\big[\mathcal{E}_T^i\big] \ge 1-\delta$，对 $i = 1, 2, 3$。

**引理 F.6 的证明。** 注意 $\mathcal{E}_T^i$ 中的序列是差分一致有界（分别为 $\underline{\mu}_C$、$\overline{\mu}_C$ 与 $C$）的鞅。该引理由 Hoeffding 不等式（Hoeffding inequality）与 Azuma 不等式直接得到。$\square$

**定理 F.7（Theorem F.7，带裁剪的范数下界：温启动（Warm Start））。** 设假设 4.7 成立，以至少 $1-\delta$ 的概率（或在 $\mathcal{E}_T^1$ 成立时），若 $R_t^2 \ge \frac{3}{4}\underline{\mu}_C$，则对任意 $t' \ge t$，我们有

$$
R_{t'}^2 \ge \left(1 - \frac{\beta_l^{\,t'-t}}{4} - O(\sqrt{\eta\lambda}) - \sqrt{\frac{2C}{\alpha_C}\eta\lambda\ln\frac{T^2}{\delta}}\left(1 + O(\eta\lambda)\right)\right)\underline{\mu}_C
\tag{24}
$$

**证明。** 我们首先断言：对任意 $t \le t' \le T$，在 $\mathcal{E}_T^1$ 条件下，成立 $R_{t'}^2 \ge \frac{\underline{\mu}_C}{2}$。下面用反证法证明。若不然，设 $t'$ 为满足 $R_{t'}^2 < \frac{\underline{\mu}_C}{2}$ 的最小步骤。令 $t^*$ 为 $t$ 与 $t'$ 之间满足 $R_{t^*}^2 \ge \underline{\mu}_C$ 的最大步骤（若不存在这样的 $t^*$，则 $t^* = t-1$）。于是若 $t^* \ge t$，则 $R_{t^*+1}^2$ 至少为 $(1-\eta\lambda)^4 R_t^2 = (1-O(\eta\lambda))\underline{\mu}_C$；否则 $t^* = t$，这意味着 $R_{t^*+1}^2 = R_t^2 = \left(\frac{3}{4} - O(\sqrt{\eta\lambda})\right)\underline{\mu}_C$。由定义，我们知对任意 $t^*+1 \le s \le t'$，$R_s^2 \le \underline{\mu}_C$。

与式 (14) 类似，我们有

$$
\begin{aligned}
R_{s+1}^2 =& R_s^2(1-\eta\lambda)^4 + 4\eta\lambda(1-\eta\lambda)^2\widetilde{g}_s + 4\eta^2\lambda^2\widetilde{g}_t^2 \\
\ge& R_s^2\left((1-\eta\lambda)^4 + 4\eta\lambda(1-\eta\lambda)^2 + 4C^2\eta^2\lambda^2\right) \\
&+ 4\eta\lambda(1-\eta\lambda)^2\left(\mathbb{E}\big[\widetilde{g}_s \,\big|\, x(s)\big] - R_s^2\right) + 4\eta\lambda(1-\eta\lambda)^2\left(\widetilde{g}_s - \mathbb{E}\big[\widetilde{g}_s \,\big|\, x(s)\big]\right)
\end{aligned}
\tag{25}
$$

于是对任意满足 $\overline{\mu}_C \le R_s^2 \le 2\overline{\mu}_C$ 的 $s$，由引理 F.5，成立

$$
G_{P_{\overline{x}(s)},C}\left(R_s^2\right) = \mathbb{E}\big[\widetilde{g}_s \,\big|\, x(s)\big] - R_s^2 \le \alpha_C\left(\underline{\mu}_C - R_s^2\right).
$$

因此，我们有

$$
\begin{aligned}
R_{s+1}^2 \ge& R_s^2\left(1 - 2\eta^2\lambda^2 + \eta^4\lambda^4\right) \\
&+ 4\eta\lambda\alpha_C(1-\eta\lambda)^2\left(\underline{\mu}_C - R_s^2\right) + 4\eta\lambda(1-\eta\lambda)^2\left(\widetilde{g}_s - \mathbb{E}\big[\widetilde{g}_s \,\big|\, x(s)\big]\right) \\
=&\, \beta_l R_s^2 + 4\eta\lambda\alpha_C(1-\eta\lambda)^2\underline{\mu}_C + 4\eta\lambda(1-\eta\lambda)^2\left(\widetilde{g}_s - \mathbb{E}\big[\widetilde{g}_s \,\big|\, x(s)\big]\right).
\end{aligned}
$$

也就是说，

$$
\begin{aligned}
&R_{s+1}^2 - \frac{4\eta\lambda\alpha_C(1-\eta\lambda)^2\underline{\mu}_C}{1-\beta_l} \\
\ge&\, \beta_l\left(R_s^2 - \frac{4\eta\lambda\alpha_C(1-\eta\lambda)^2\underline{\mu}_C}{1-\beta_l}\right) + 4\eta\lambda(1-\eta\lambda)^2\left(\widetilde{g}_s - \mathbb{E}\big[\widetilde{g}_s \,\big|\, x(s)\big]\right)
\end{aligned}
$$

对 $s = t^*+1, \ldots, t'-1$ 应用上述不等式，我们得到

$$
\begin{aligned}
R_{t'}^2 \ge& \underbrace{\beta_l^{\,t'-t^*-1}\left(R_{t^*+1}^2 - \frac{4\eta\lambda\alpha_C(1-\eta\lambda)^2\underline{\mu}_C}{1-\beta_l}\right)}_{(A)} + \underbrace{\frac{4\eta\lambda\alpha_C(1-\eta\lambda)^2\underline{\mu}_C}{1-\beta_l}}_{(B)} \\
&+ \underbrace{4\eta\lambda(1-\eta\lambda)^2\sum_{s=t^*+1}^{t'}\beta_l^{\,t-s}\left(\widetilde{g}_s - \mathbb{E}\big[\widetilde{g}_s \,\big|\, x(s)\big]\right)\mathbb{1}\left[R_s^2 \le \underline{\mu}_C\right]}_{(C)}.
\end{aligned}
$$

对项 (B)，我们有 $1-\beta_u = 4\eta\lambda\alpha_C(1-\eta\lambda)^2(1+O(\eta\lambda))$，因此 $(B) = \underline{\mu}_C(1+O(\eta\lambda))$。由于 $R_{t^*+1} \ge \frac{3}{4}\underline{\mu}_C$，成立 $(A) \ge -\beta_l^{\,t'-t^*-1}\left(\frac{1}{4} + O(\sqrt{\lambda\eta})\right)\underline{\mu}_C \ge -\left(\frac{1}{4} + O(\sqrt{\lambda\eta})\right)\underline{\mu}_C$。由于 $\mathcal{E}_T^1$ 成立，我们有

$$
|(C)| \le 4\eta\lambda(1-\eta\lambda)^2\cdot\sqrt{C}\,\underline{\mu}_C\sqrt{\frac{1}{1-\beta_l^{\,2}}\ln\frac{2T^2}{\delta}} = \underline{\mu}_C\sqrt{\frac{2C}{\alpha_C}\eta\lambda\ln\frac{T^2}{\delta}}\left(1 + O(\eta\lambda)\right)
$$

于是存在某个常数 $\iota$，使得当 $\eta\lambda \le \min\left\{\iota, \frac{\alpha_C}{64C\ln T^2/\delta}\right\}$ 时，$(A) + (B) + (C) \ge \left(\frac{6-\sqrt{2}}{8} - O(\sqrt{\eta\lambda})\right)\underline{\mu}_C \ge \frac{\underline{\mu}_C}{2}$。这与 $t'$ 的定义矛盾。因此，对任意 $t \le t' \le T$，在 $\mathcal{E}_T^1$ 条件下，成立 $R_{t'}^2 \ge \frac{\underline{\mu}_C}{2}$。此外，若 $t^* \neq t$，则 $R_{t^*+1} \ge (1-O(\sqrt{\eta\lambda}))\underline{\mu}_C$，于是 $(A) \ge -O(\sqrt{\eta\lambda})\underline{\mu}_C$；否则若 $t^* = t$，则 $(A) \ge -\beta_l^{\,t'-t}\left(\frac{1}{4} + O(\sqrt{\lambda\eta})\right)\underline{\mu}_C$。综合这两种情形的界，我们得到结论

$$
R_{t'}^2 \ge \left(1 - \frac{\beta_l^{\,t'-t}}{4} - O(\sqrt{\eta\lambda}) - \sqrt{\frac{2C}{\alpha_C}\eta\lambda\ln\frac{T^2}{\delta}}\left(1 + O(\eta\lambda)\right)\right)\underline{\mu}_C
$$

$\square$

**定理 F.8（Theorem F.8，带裁剪的范数上界：温启动（Warm Start））。** 设假设 4.7 成立，以至少 $1-\delta$ 的概率（或在 $\mathcal{E}_T^2$ 成立时），若 $R_t^2 \le \frac{3}{2}\overline{\mu}_C$，则对任意 $t' \ge t$，我们有

$$
R_{t'}^2 \le \left(1 + \frac{\beta_l^{\,t'-t}}{2} + O(\sqrt{\eta\lambda}) + \sqrt{\frac{2C}{\alpha_C}\eta\lambda\ln\frac{T^2}{\delta}}\left(1 + O(\eta\lambda)\right)\right)\overline{\mu}_C
$$

**定理 F.8 的证明。** 我们首先断言：对任意 $t \le t' \le T$，在 $\mathcal{E}_T^2$ 条件下，成立 $R_{t'}^2 \le 2\overline{\mu}_C$。下面用反证法证明。若不然，设 $t'$ 为满足 $R_{t'}^2 > 2\overline{\mu}_C$ 的最大步骤。令 $t^*$ 为 $t$ 与 $t'$ 之间满足 $R_{t^*}^2 \le \overline{\mu}_C$ 的最大步骤（若不存在这样的 $t^*$，则 $t^* = t-1$）。于是若 $t^* \ge t$，则 $R_{t^*+1}^2$ 至多为 $(1+2C\eta\lambda)^2 R_t^2 = (1+2C\eta\lambda)^2\overline{\mu}_C$；否则 $t^* = t$，这意味着 $R_{t^*+1}^2 = R_t^2 \le \frac{3}{2}\overline{\mu}_C$。由定义，我们知对任意 $t^*+1 \le s \le t'$，$R_s^2 \ge \overline{\mu}_C$。

与式 (14) 类似，我们有

$$
\begin{aligned}
R_{s+1}^2 \le& R_s^2(1-\eta\lambda)^4 + 4\eta\lambda(1-\eta\lambda)^2\widetilde{g}_s + 4\eta^2\lambda^2\widehat{g}_s^2 \\
\le& R_s^2\left((1-\eta\lambda)^4 + 4\eta\lambda(1-\eta\lambda)^2 + 4\eta^2\lambda^2C^2\right) \\
&+ 4\eta\lambda(1-\eta\lambda)^2\left(\mathbb{E}\big[\widetilde{g}_s \,\big|\, x(s)\big] - R_s^2\right) + 4\eta\lambda(1-\eta\lambda)^2\left(\widetilde{g}_s - \mathbb{E}\big[\widetilde{g}_s \,\big|\, x(s)\big]\right)
\end{aligned}
\tag{26}
$$

于是对任意满足 $\overline{\mu}_C \le R_s^2$ 的 $s$，由引理 F.5，成立

$$
G_{P_{\overline{x}(s)},C}\left(R_s^2\right) = \mathbb{E}\big[\widetilde{g}_s \,\big|\, x(s)\big] - R_s^2 \ge \alpha_C\left(\overline{\mu}_C - R_s^2\right).
$$

因此，我们有

$$
\begin{aligned}
R_{s+1}^2 \le& R_s^2\left(1 - 2\eta^2\lambda^2 + \eta^4\lambda^4 + 4\eta^2\lambda^2C^2\right) \\
&+ 4\eta\lambda\alpha_C(1-\eta\lambda)^2\left(\overline{\mu}_C - R_s^2\right) + 4\eta\lambda(1-\eta\lambda)^2\left(\widetilde{g}_s - \mathbb{E}\big[\widetilde{g}_s \,\big|\, x(s)\big]\right) \\
=&\, \beta_u R_s^2 + 4\eta\lambda\alpha_C(1-\eta\lambda)^2\overline{\mu}_C + 4\eta\lambda(1-\eta\lambda)^2\left(\widetilde{g}_s - \mathbb{E}\big[\widetilde{g}_s \,\big|\, x(s)\big]\right).
\end{aligned}
$$

也就是说，

$$
\begin{aligned}
&R_{s+1}^2 - \frac{4\eta\lambda\alpha_C(1-\eta\lambda)^2\overline{\mu}_C}{1-\beta_u} \\
\le&\, \beta_u\left(R_s^2 - \frac{4\eta\lambda\alpha_C(1-\eta\lambda)^2\overline{\mu}_C}{1-\beta_u}\right) + 4\eta\lambda(1-\eta\lambda)^2\left(\widetilde{g}_s - \mathbb{E}\big[\widetilde{g}_s \,\big|\, x(s)\big]\right)
\end{aligned}
$$

对 $s = t^*+1, \ldots, t'-1$ 应用上述不等式，我们有

$$
\begin{aligned}
R_{t'}^2 \le& \underbrace{\beta_u^{\,t'-t^*-1}\left(R_{t^*+1}^2 - \frac{4\eta\lambda\alpha_C(1-\eta\lambda)^2\overline{\mu}_C}{1-\beta_u}\right)}_{(A)} + \underbrace{\frac{4\eta\lambda\alpha_C(1-\eta\lambda)^2\overline{\mu}_C}{1-\beta_u}}_{(B)} \\
&+ \underbrace{4\eta\lambda(1-\eta\lambda)^2\sum_{s=t^*+1}^{t'}\beta_u^{\,t-s}\left(\widetilde{g}_s - \mathbb{E}\big[\widetilde{g}_s \,\big|\, x(s)\big]\right)\mathbb{1}\left[R_s^2 \le 2\overline{\mu}_C\right]}_{(C)}.
\end{aligned}
$$

对项 (B)，我们有 $1-\beta_u = 4\eta\lambda\alpha_C(1-\eta\lambda)^2(1+O(\eta\lambda))$，因此 $(B) = \overline{\mu}_C(1+O(\eta\lambda))$。由于 $R_{t^*+1} \le \frac{3}{2}\overline{\mu}_C$，成立 $(A) \le \beta_u^{\,t'-t^*-1}\left(\frac{1}{2} + O(\sqrt{\lambda\eta})\right)\overline{\mu}_C \le \left(\frac{1}{2} + O(\sqrt{\lambda\eta})\right)\overline{\mu}_C$。由于 $\mathcal{E}_T^2$ 成立，我们有

$$
|(C)| \le 8\eta\lambda(1-\eta\lambda)^2\cdot\sqrt{C}\,\overline{\mu}_C\sqrt{\frac{1}{1-\beta_u^{\,2}}\ln\frac{2T^2}{\delta}} = 2\overline{\mu}_C\sqrt{\frac{2C}{\alpha_C}\eta\lambda\ln\frac{T^2}{\delta}}\left(1 + O(\eta\lambda)\right)
$$

于是存在某个常数 $\iota$，使得当 $\eta\lambda \le \min\left\{\iota, \frac{\alpha_C}{64C\ln T^2/\delta}\right\}$ 时，$(A) + (B) + (C) \le \left(\frac{6+\sqrt{2}}{4} + O(\sqrt{\eta\lambda})\right)\overline{\mu}_C \le 2\overline{\mu}_C$。这与 $t'$ 的定义矛盾。因此，对任意 $t \le t' \le T$，在 $\mathcal{E}_T^1$ 条件下，成立 $R_{t'}^2 \ge 2\overline{\mu}_C$。此外，若 $t^* \neq t$，则 $R_{t^*+1} \le (1+O(\sqrt{\eta\lambda}))\overline{\mu}_C$，于是 $(A) \le O(\sqrt{\eta\lambda})\overline{\mu}_C$；否则若 $t^* = t$，则 $(A) \le \beta_u^{\,t'-t}\left(\frac{1}{2} + O(\sqrt{\lambda\eta})\right)\overline{\mu}_C$。综合这两种情形的界，我们得到结论

$$
R_{t'}^2 \le \left(1 + \frac{\beta_l^{\,t'-t}}{2} + O(\sqrt{\eta\lambda}) + \sqrt{\frac{2C}{\alpha_C}\eta\lambda\ln\frac{T^2}{\delta}}\left(1 + O(\eta\lambda)\right)\right)\overline{\mu}_C
$$

$\square$

**定理 F.9（Theorem F.9，裁剪 SGD 的范数收敛（norm convergence））。** 假设假设 4.7 成立，对 $\eta\lambda = O\left(\min\left\{1, \frac{\alpha_C}{C\ln T/\delta^2}\right\}\right)$，以概率 $1-3\delta$（当 $\mathcal{E}_T^1$、$\mathcal{E}_T^2$ 与 $\mathcal{E}_T^3$ 发生时），存在

$$
T' = \frac{\max\left\{\ln\frac{R_0^2}{\overline{\mu}_C}, \ln\frac{\underline{\mu}_C}{R_0^2}\right\} + O(1)}{\alpha_C\eta\lambda},
$$

使得对全体 $T' \le t \le T$，我们有

$$
\frac{\underline{\mu}_C}{2} \le R_t^2 \le 2\overline{\mu}_C.
$$

更具体地，我们有

$$
R_t^2 \in \left[(1-\beta_l^{\,t-T'})\underline{\mu}_C - \widetilde{O}(\sqrt{\lambda\eta}),\;\; \overline{\mu}_C\left(1 + \beta_u^{\,t-T'}\right) + \widetilde{O}(\sqrt{\lambda\eta})\right].
$$

**定理 F.9 的证明。** 我们将证明：当 $\mathcal{E}_T^i$（$i = 1, 2, 3$）成立时，所期望的不等式总成立。对 $\frac{3}{4}\underline{\mu}_C \le R_t^2 \le \frac{3}{2}\overline{\mu}_C$ 的情形，我们已在定理 F.7 与 F.8 中证明了结果。现在转向 $R_0^2 \ge \frac{3}{2}\overline{\mu}_C$ 与 $R_0^2 \le \frac{1}{2}\underline{\mu}_C$ 的情形。我们的目标是证明：以高概率，至少存在某个 $t < T'$ 使 $R_t^2 \in \left[\frac{3}{4}\underline{\mu}_C, \frac{3}{2}\overline{\mu}_C\right]$。

下面我们先证明 $\exists\, 0 < t < T'$，$R_t^2 \le \frac{3}{2}\overline{\mu}_C$。若不然，与式 (26) 类似，

$$
\begin{aligned}
R_{s+1}^2 \le& R_s^2(1-\eta\lambda)^4 + 4\eta\lambda(1-\eta\lambda)^2\widetilde{g}_s + 4\eta^2\lambda^2\widehat{g}_s^2 \\
\le& R_s^2\left((1-\eta\lambda)^4 + 4\eta\lambda(1-\eta\lambda)^2 + 4\eta^2\lambda^2C^2\right) \\
&+ 4\eta\lambda(1-\eta\lambda)^2\left(\mathbb{E}\big[\widetilde{g}_s \,\big|\, x(s)\big] - R_s^2\right) + 4\eta\lambda(1-\eta\lambda)^2\left(\widetilde{g}_s - \mathbb{E}\big[\widetilde{g}_s \,\big|\, x(s)\big]\right)
\end{aligned}
\tag{27}
$$

于是对任意满足 $\frac{3}{2}\overline{\mu}_C \le R_s^2$ 的 $s$，由引理 F.5，成立

$$
G_{P_{\overline{x}(s)},C}\left(R_s^2\right) = \mathbb{E}\big[\widetilde{g}_s \,\big|\, x(s)\big] - R_s^2 \ge \alpha_C\left(\overline{\mu}_C - R_s^2\right) \ge -\frac{\alpha_C}{3}R_s^2.
$$

因此，

$$
\begin{aligned}
R_{s+1}^2 \le& R_s^2\left(1 - 2\eta^2\lambda^2 + \eta^4\lambda^4 + 4\eta^2\lambda^2C^2\right) \\
&- \frac{4}{3}\eta\lambda\alpha_C(1-\eta\lambda)^2 R_s^2 + 4\eta\lambda(1-\eta\lambda)^2\left(\widetilde{g}_s - \mathbb{E}\big[\widetilde{g}_s \,\big|\, x(s)\big]\right) \\
=&\, R_s^2\left(1 - 2\eta^2\lambda^2 + \eta^4\lambda^4 + 4\eta^2\lambda^2C^2 - \frac{4}{3}\eta\lambda\alpha_C(1-\eta\lambda)^2 + 4\eta\lambda(1-\eta\lambda)^2\left(\overline{g}_s - \mathbb{E}\big[\overline{g}_s \,\big|\, x(s)\big]\right)\right)
\end{aligned}
$$

注意 $\overline{g}_s \le C$，我们有

$$
\ln R_{s+1}^2 - \ln R_s^2 \le -\frac{4}{3}\eta\lambda\alpha_C + \eta\lambda\left(\overline{g}_s - \mathbb{E}\big[\overline{g}_s \,\big|\, x(s)\big]\right) + O(\eta^2\lambda^2)
$$

由于我们假设 $\forall\, 0 \le t \le T'$，$R_t^2 \ge \frac{3}{2}\overline{\mu}_C$，在 $\mathcal{E}_T^3$ 条件下，我们有

$$
\ln\frac{3}{4} + \ln\overline{\mu}_C - \ln R_0^2 \le \ln R_{T'}^2 - \ln R_0^2 \le -\frac{4T}{3}\eta\lambda\alpha_C + C\eta\lambda\sqrt{T\ln\frac{2T^2}{\delta}} + O(\eta^2\lambda^2 T),
$$

这与 $T' = \frac{\max\left\{\ln\frac{R_0^2}{\overline{\mu}_C}, \ln\frac{\underline{\mu}_C}{R_0^2}\right\} + O(1)}{\alpha_C\eta\lambda}$ 的定义矛盾。

现在我们证明 $\exists\, 0 < t < T'$，$R_t^2 \ge \frac{3}{4}\underline{\mu}_C$。若不然，与式 (26) 类似，

$$
\begin{aligned}
R_{s+1}^2 =& R_s^2(1-\eta\lambda)^4 + 4\eta\lambda(1-\eta\lambda)^2\widetilde{g}_s + 4\eta^2\lambda^2\widetilde{g}_t^2 \\
\ge& R_s^2\left((1-\eta\lambda)^4 + 4\eta\lambda(1-\eta\lambda)^2 + 4C^2\eta^2\lambda^2\right) \\
&+ 4\eta\lambda(1-\eta\lambda)^2\left(\mathbb{E}\big[\widetilde{g}_s \,\big|\, x(s)\big] - R_s^2\right) + 4\eta\lambda(1-\eta\lambda)^2\left(\widetilde{g}_s - \mathbb{E}\big[\widetilde{g}_s \,\big|\, x(s)\big]\right)
\end{aligned}
\tag{28}
$$

于是对任意满足 $R_s^2 \le \frac{4}{5}\underline{\mu}_C$ 的 $s$，由引理 F.5，成立

$$
G_{P_{\overline{x}(s)},C}\left(R_s^2\right) = \mathbb{E}\big[\widetilde{g}_s \,\big|\, x(s)\big] - R_s^2 \ge \frac{\alpha_C}{4}R_s^2.
$$

因此，我们有

$$
\begin{aligned}
R_{s+1}^2 \ge& R_s^2\left(1 - 2\eta^2\lambda^2 + \eta^4\lambda^4\right) \\
&+ \eta\lambda\alpha_C(1-\eta\lambda)^2 R_s^2 + 4\eta\lambda(1-\eta\lambda)^2\left(\widetilde{g}_s - \mathbb{E}\big[\widetilde{g}_s \,\big|\, x(s)\big]\right) \\
=&\, R_s^2\left(1 - 2\eta^2\lambda^2 + \eta^4\lambda^4 + \eta\lambda\alpha_C(1-\eta\lambda)^2 + 4\eta\lambda(1-\eta\lambda)^2\left(\overline{g}_s - \mathbb{E}\big[\overline{g}_s \,\big|\, x(s)\big]\right)\right)
\end{aligned}
$$

注意 $\overline{g}_s \le C$，我们有

$$
\ln R_{s+1}^2 - \ln R_s^2 \ge \eta\lambda\alpha_C + \eta\lambda\left(\overline{g}_s - \mathbb{E}\big[\overline{g}_s \,\big|\, x(s)\big]\right) + O(\eta^2\lambda^2)
$$

由于我们假设 $\forall\, 0 \le t \le T'$，$R_t^2 \ge \frac{3}{2}\overline{\mu}_C$，在 $\mathcal{E}_T^3$ 条件下，我们有

$$
\ln\underline{\mu}_C - \ln R_0^2 \ge \ln R_{T'}^2 - \ln R_0^2 \ge T\eta\lambda\alpha_C - C\eta\lambda\sqrt{T\ln\frac{2T^2}{\delta}} + O(\eta^2\lambda^2 T),
$$

这与 $T' = \frac{\max\left\{\ln\frac{R_0^2}{\overline{\mu}_C}, \ln\frac{\underline{\mu}_C}{R_0^2}\right\} + O(1)}{\alpha_C\eta\lambda}$ 的定义矛盾。$\square$

**定理 4.8 的证明。** 算法 1 的证明与定理 4.5 的证明几乎完全相同，只需把 $M$ 替换为 $2\overline{\mu}_C$、$\overline{\sigma}$ 替换为 $\overline{\mu}_C$、$\underline{\sigma}$ 替换为 $\underline{\mu}_C$，因为裁剪后的随机梯度具有更小的最大范数、最大协方差与更小的协方差。$\square$

## G 多组尺度不变函数的 SGD 收敛

在本节中，我们把结果推广到多组尺度不变（multi-group scale invariant）的情形，这种情形在实践中相当常见，例如每层之后带归一化的前馈网络。由定义 G.1，多组尺度不变函数也是尺度不变的。然而，它违反了“光滑性以及随机梯度范数平方的期望在单位球面上有下界”这一假设（事实上，该损失函数在单位球面上并非处处有定义），因此需要单独处理。一个简单的例子是 $L(x, y) = L\left(\frac{x}{\|x\|_2}, \frac{y}{\|y\|_2}\right)$，损失 $L$ 在任何满足 $\|x\|_2 = 1$ 且 $y = 0$ 的点处无定义。不过，我们针对单组尺度不变参数组的分析仍然可以扩展到这种情形，只需一个类似的假设：期望梯度范数平方有下界。

设 $d_1, \ldots, d_K$ 为正整数，且 $d = \sum_{k=1}^K d_k$。对 $x \in \mathbb{R}^d = \mathbb{R}^{d_1} \times \ldots \times \mathbb{R}^{d_K}$，我们用 $s_k$ 表示 $\sum_{i \le k} d_i$，用 $x_k$ 表示向量 $\left[x_{s_{k-1}}, \ldots, x_{s_k-1}\right]^\top$。为方便起见，对任意 $1 \le k \le K$，我们定义 $\nabla_k f(x) = \frac{\partial f(x)}{\partial x_k}$。

**定义 G.1（Definition G.1）。** 给定 $d_1, \ldots, d_K$ 与一个锥（cone）$U \subset \mathbb{R}^d$，我们称函数 $f : U \to \mathbb{R}$ 是多组尺度不变的，当且仅当 $f(x_1, \ldots, x_K) = f(c_1x_1, \ldots, c_Kx_K)$ 对任意 $x \in U$ 与任意 $c_k > 0$（$1 \le k \le K$）成立。

**设定（Setting）：** 类似地，我们假设存在常数 $\underline{\sigma}_k$ 与 $\overline{\sigma}_k$，使得对任意满足 $\|x_k\|_2 = 1$ 的 $x$，有 $\underline{\sigma}_k^2 \le \mathbb{E}\|\nabla_k L_\gamma(x)\|_2^2 \le \overline{\sigma}_k^2$。在本小节中，我们定义 $\rho := \max_{\|x_k\|_2 = 1, \forall k} \lambda_{\max}\left(\nabla^2 L(x)\right)$。

**条件 G.2（Condition G.2）。**

$$
\frac{\underline{\sigma}_k^2}{M_k^2} \ge 3e^{4\eta\lambda}\sqrt{\lambda\eta\ln\frac{2T^2}{\delta}}.
$$

**定理 G.3（Theorem G.3，SGD+WD，多组尺度不变性）。** 以概率 $1-(K+2)\delta$，成立

$$
\begin{aligned}
&\frac{\sqrt{\lambda\eta/2}}{\sum_{k=1}^K \underline{\sigma}_k}\,\frac{1}{T-T_1}\sum_{t=T_1}^{T-1}\|\nabla L(\overline{x}(t))\|_2^2 \\
\le&\, \frac{\pi^2\rho}{T-T_1} + 2\sqrt{2}\rho\eta\lambda\sum_{k=1}^K\frac{\overline{\sigma}_k^2}{\underline{\sigma}_k^2} \\
&+ \sqrt{\frac{8\lambda\eta\ln\frac{2}{\delta}}{T-T_1}}\,\pi\rho\sum_{k=1}^K\frac{M_k}{\underline{\sigma}_k} + \sqrt{\frac{8\ln\frac{2}{\delta}}{T-T_1}}\,\lambda\eta\rho\sum_{k=1}^K\frac{M_k^2}{\underline{\sigma}_k^2},
\end{aligned}
\tag{29}
$$

其中 $T_1 = \frac{1}{4\eta\lambda}\max_k\left\{\ln\frac{M_k^2\eta\lambda}{\overline{\sigma}_k^2} + \left|\ln\frac{2e^4M_k^2}{\|x_k(0)\|_2^4\eta^{-2}}\right|,\, 8\right\}$。

遵循相同的策略，我们可以证明范数收敛结果引理 E.2 的多组对应版本。给定整数 $T \ge 0$，令 $\mathcal{E}_{T,k}$ 为如下事件：$\forall\, 0 \le t' \le t \le T-1$，

$$
\left|\sum_{\tau=t'}^{t}(1-\eta\lambda)^{4(t-\tau)}\left(\|\nabla_k L_{\gamma_\tau}(\overline{x}(\tau))\|_2^2 - \mathbb{E}\big[\|\nabla_k L_{\gamma_\tau}(\overline{x}(\tau))\|_2^2 \,\big|\, \overline{x}(\tau)\big]\right)\right| \le e^{4\eta\lambda}\cdot\frac{M_k^2}{4}\sqrt{\frac{1}{\lambda\eta}\ln\frac{2T^2}{\delta}}.
$$

**引理 G.4（Lemma G.4）。** 对任意 $0 \le t' \le t \le T-1$，$1 \le k \le K$，成立

$$
\sum_{\tau=t'}^{t}(1-\eta\lambda)^{4(t-\tau)}\left(\|\nabla_k L_{\gamma_\tau}(\overline{x}(\tau))\|_2^2 - \mathbb{E}\big[\|\nabla_k L_{\gamma_\tau}(\overline{x}(\tau))\|_2^2 \,\big|\, x(\tau)\big]\right) \sim \mathrm{subG}\left(\frac{e^{8\eta\lambda}M_k^4}{32}\right)
$$

因此由引理 C.6 可得 $\mathbb{P}\big[\mathcal{E}_{T,k}\big] \ge 1-\delta$。

下面的定理是引理 E.3 与 E.4 在多组尺度不变情形下的重述。

**引理 G.5（Lemma G.5）。** 在条件 G.2 下，存在

$$
T_1 = \frac{1}{4\eta\lambda}\max_k\left\{\ln\frac{M_k^2\eta\lambda}{\overline{\sigma}_k^2} + \left|\ln\frac{2e^4M_k^2}{\|x_k(0)\|_2^4\eta^{-2}}\right|,\, 8\right\},
$$

使得在 $\bigcup_{k=1}^K \mathcal{E}_{T,k}$ 条件下，$\forall\, t \ge T_1$，$\frac{\underline{\sigma}_k^2}{4\eta\lambda} \le \eta^{-2}\|x(t)\|_2^4 \le \frac{2\overline{\sigma}_k^2}{\eta\lambda}$。

定理 G.3 的证明是定理 4.5 的自然推广。

**定理 G.3 的证明。** 在引理 C.2 中取 $x = (1-\eta\lambda)x(t)$，我们有

$$
L(x(t+1)) - L(x_t) \le -\frac{\eta}{1-\eta\lambda}\left\langle\nabla L(x(t)), \nabla L_{\gamma_t}(x(t))\right\rangle + \sum_{k=1}^K\frac{\rho\eta^2\|\nabla_k L_{\gamma_t}(x(t))\|_2^2}{2(1-\eta\lambda)^2\|x_k(t)\|_2^4}
$$

为方便起见，我们定义 $\widehat{x} = \left[\frac{x_1^\top}{\|x_1\|_2}, \ldots, \frac{x_K^\top}{\|x_K\|_2}\right]^\top$。对 $t = T_1$ 到 $T-1$ 求和，得

$$
\begin{aligned}
&\sum_{t=T_1}^{T-1}\eta\,\|\nabla L(\overline{x}(t))\|_2^2\|x(t)\|_2^{-2} = \sum_{t=T_1}^{T-1}\eta\,\|\nabla L(x(t))\|_2^2 \\
\le&\, (1-\eta\lambda)\left(L(x_{T_1}) - L(x_T)\right) \\
&+ \underbrace{\sum_{t=T_1}^{T-1}\sum_{k=1}^K\frac{\rho\eta^2\mathbb{E}\big[\|\nabla_k L_{\gamma_t}(\overline{x}(t))\|_2^2 \,\big|\, x(t)\big]}{2(1-\eta\lambda)\|x_k(t)\|_2^4}}_{(A)} \\
&+ \underbrace{\sum_{t=T_1}^{T-1}\sum_{k=1}^K\frac{\eta\left\langle\nabla_k L(\widehat{x}(t)), \nabla_k L(\widehat{x}(t)) - \nabla_k L_{\gamma_t}(\widehat{x}(t))\right\rangle}{\|x_k(t)\|_2^2}}_{(B)} \\
&+ \underbrace{\sum_{t=T_1}^{T-1}\sum_{k=1}^K\frac{\rho\eta^2\left(\|\nabla_k L_{\gamma_t}(\overline{x}(t))\|_2^2 - \mathbb{E}\big[\|\nabla_k L_{\gamma_t}(\overline{x}(t))\|_2^2 \,\big|\, x(t)\big]\right)}{2(1-\eta\lambda)\|x_k(t)\|_2^4}}_{(C)}
\end{aligned}
$$

下面我们将分别给出 (A)、(B)、(C) 的高概率界。为方便起见，我们用 $A(t), B(t), C(t)$ 表示 (A)、(B)、(C) 中的第 $t$ 项。

**断言 G.5.1（Claim G.5.1）。** $\bigcup_{k=1}^K \mathcal{E}_{T,k} \Longrightarrow \forall\, T_1 \le t \le T$，$A(t) \le 2\sqrt{2}\rho\eta\lambda\sum_{k=1}^K\frac{\overline{\sigma}_k^2}{\underline{\sigma}_k^2}$

**断言 G.5.2（Claim G.5.2）。** $(B) = \sum_{t=T_1}^{T-1}B(t)$ 是 $\mathrm{subG}\left(4\pi^2\lambda\eta\rho^2(T-T_1)\left(\sum_{k=1}^K\frac{M_k}{\underline{\sigma}_k}\right)^2,\, \bigcup_{k=1}^K\mathcal{E}_{T,k}\right)$

**断言 G.5.3（Claim G.5.3）。** $(C) = \sum_{t=T_1}^{T-1}C(t)$ 是 $\mathrm{subG}\left(4\rho^2\lambda^2\eta^2(T-T_1)\left(\sum_{k=1}^K\frac{M_k^2}{\underline{\sigma}_k^2}\right)^2,\, \bigcup_{k=1}^K\mathcal{E}_{T,k}\right)$

这里断言 G.5.1 由 $2(1-\eta\lambda) \ge \sqrt{2}$ 与引理 E.3 得到。注意由 $T_1$ 的选取，我们可以用引理 G.5 给出 $\|x(t)\|_2$ 的上下界，即 $\frac{\underline{\sigma}_k^2}{4\eta\lambda} \le \eta^{-2}\|x_k(t)\|_2^2 \le \frac{2\overline{\sigma}_k^2}{\eta\lambda}$。于是断言 G.5.2 与 G.5.3 是引理 C.7 的直接推论。

于是由 Chernoff 界（引理 C.6），式 (29) 以至少 $1-(K+2)\delta$ 的概率成立。$\square$
