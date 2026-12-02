# 尺度不变架构下神经网络的鲁棒训练（arXiv:2202.00980v2）· 第 5–8 页

> 译注：本部分承接第 4 页（由 part-1 覆盖）。第 5 页顶部为第 2 节引理 2.4 陈述的末尾两条，随后进入第 3 节 Methods；末尾至第 8 页 Theorem 4.1 证明梗概的开头（该段在第 9 页由 part-3 续完）。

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

**定理 4.1 的证明梗概.** 尺度不变函数在 $0$ 处不具有有界的光滑性，这使得标准收敛分析难以直接适用。我们的关键洞察是：对于尺度不变损失函数，即便学习率 $\eta$ 固定，GD 也可以通过改变范数来调节其有效学习率 $\frac{\eta}{\|\boldsymbol{x}(t)\|_2^2}$……

<!-- 待核实：原文第 8 页 —— 上一句在第 8 页页面末尾被物理截断（"Our key insight is that for scale invariant loss" 止于页末），句子自第 9 页起续写（"…function, even with a fixed LR η, GD can tune its effective LR…"），续文由 part-3（第 9 页起）完整译出；此处省略号仅为分页衔接标记，非原文删节。 -->
