<!-- 本文件覆盖原文（arXiv:2202.00980v2）第 9–13 页；第 9 页开头承接第 8 页 4.1 节末尾的句子。 -->

……函数，即使学习率 $\eta$ 固定，GD 也可以通过改变范数来调整其有效学习率 $\frac{\eta}{\|\boldsymbol{x}(t)\|_2^2}$。因此，一旦 GD 通过了合适范数所在的区域，尺度不变损失函数在以 $0$ 为中心、半径为 $r$ 的球之外的光滑度上界即为 $\frac{\rho}{r^2}$。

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
