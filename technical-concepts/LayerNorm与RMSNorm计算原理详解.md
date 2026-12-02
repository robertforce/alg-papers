# LayerNorm 与 RMSNorm：计算原理及在 Pre-Norm 中的应用差异

> 类型：技术概念解析（通用原理 + 论文事实 + 说明性示例）
> 相关概念：Pre-Norm/Post-Norm、残差流、尺度不变性、零空间、QKNorm、Pre-LN 梯度量级
> 姊妹篇：[PreNorm与PostNorm归一化位置详解](./PreNorm与PostNorm归一化位置详解.md)（本文第 6、7 节与其第 9、10 节互相衔接）

---

## 1. 共同目标

两者都是**沿特征维 $D$、对每个 token 独立**做尺度归一化（不跨 batch、不跨位置统计，因此都不是 BatchNorm），目的相同：让下游分支（Attention/FFN）看到的输入尺度恒定，不再随残差流范数的增长而漂移。二者的全部行为差异，集中在一件事上：**减不减均值**。

---

## 2. LayerNorm 计算原理

对单个 token 的向量 $x\in\mathbb R^D$（Ba et al., 2016）：

$$
\mu=\frac1D\sum_{i=1}^D x_i,\qquad
\sigma^2=\frac1D\sum_{i=1}^D(x_i-\mu)^2
$$

$$
\hat x_i=\frac{x_i-\mu}{\sqrt{\sigma^2+\epsilon}},\qquad
y_i=\gamma_i\,\hat x_i+\beta_i
$$

要点：

- **两个统计量**：均值 $\mu$ 与方差 $\sigma^2$（有偏，除 $D$ 不除 $D-1$），需两遍归约（或 Welford 单遍同时估计两个矩）；
- **先中心化，再除标准差**：$\gamma=\mathbf 1,\beta=0$ 时输出严格零均值、单位方差；
- **两条不变性**：

$$
\mathcal N(x+c\,\mathbf 1)=\mathcal N(x)\quad(\text{平移不变}),\qquad
\mathcal N(\alpha x)=\mathcal N(x)\quad(\alpha>0,\ \text{缩放不变})
$$

- **零空间 2 维**：沿全 $\mathbf 1$ 方向的分量和径向（尺度）分量被丢弃，输出只依赖 $D-2$ 个自由度；
- **参数 $2D$**（$\gamma$ 与 $\beta$）；
- $\epsilon$ 在方差上开方前加入，除数下界 $\sqrt\epsilon$，即对接近常数的输入最多放大约 $1/\sqrt\epsilon$ 倍。

### 2.1 缩放与平移的几何图像

上面两条不变性里的"缩放"和"平移"是两种本质不同的操作，用二维向量 $(x_1, x_2)$ 可以把几何图像画得很直观：

![二维向量的几何图像：左图为向量=点=箭头及长度/方向角分解；右图为缩放（沿射线伸缩）与平移（挪出射线）的对比](./assets/vector-2d.png)

**向量本身**：$(x_1, x_2)$ 既是平面上横坐标 $x_1$、纵坐标 $x_2$ 的一个点，也是从原点指向该点的一支箭头，二者是同一对象。完整刻画它需要两个量：长度 $r=\sqrt{x_1^2+x_2^2}$ 与方向角 $\theta$。

**缩放 $x \to \alpha x$（$\alpha>0$）**：长度乘 $\alpha$、方向角不动。任意倍数的缩放都困在同一条**过原点的射线**上——缩放只控制"箭头画多长"，不改变"指向哪"。缩放不变 $\mathcal N(\alpha x)=\mathcal N(x)$ 的几何含义是：**Norm 的输出只认方向角，不认射线上的位置**，整条射线被坍缩成一个点。

**平移 $x \to x + b$（$b$ 为常向量）**：落点离开原射线，方向角和长度一般**同时**改变。平移不变 $\mathcal N(x+c\mathbf 1)=\mathcal N(x)$ 的几何含义是：沿全 $\mathbf 1$ 方向（二维即 $(1,1)/\sqrt2$ 这条对角线）滑动，输出不变。

两者对齐次性/不变性的意义完全不同：缩放沿射线走，是"改大小不改方向"；平移不沿任何过原点的射线，会破坏齐次结构。这也是第 3 节 RMSNorm 与 LayerNorm 分歧的几何根源——LayerNorm 的零空间里有两条方向（径向 $\hat x$ 与全 $\mathbf 1$ 方向），即"沿射线"和"沿对角线"滑动都被丢弃；RMSNorm 的零空间只剩径向一条，全 $\mathbf 1$ 方向的滑动会被当作信号计入 RMS。

用第 4 节的手算例子验证：$x=[1,3]$ 的方向角 $\theta=\arctan 3\approx71.6°$；缩放测试 $x\to[2,6]$ 是沿同一条射线走（$\theta$ 不变），所以两种 Norm 输出都不变；平移测试 $x\to[2,4]$ 的方向角变为 $\arctan 2\approx63.4°$、且偏离了原射线，LayerNorm 中心化后恰好把沿 $(1,1)$ 方向的滑动分量去掉所以仍输出 $[-1,1]$，RMSNorm 则把它保留了下来（输出变为 $[0.632, 1.265]$）。

---

## 3. RMSNorm 计算原理

Zhang & Sennrich（NeurIPS 2019）提出，只用均方根（RMS）一个统计量：

$$
\operatorname{RMS}(x)=\sqrt{\frac1D\sum_{i=1}^D x_i^2+\epsilon},\qquad
y_i=\gamma_i\,\frac{x_i}{\operatorname{RMS}(x)}
$$

要点：

- **一个统计量**：单次平方和归约，省掉求均值与中心化；
- **只缩放，不中心化**：输出 RMS 为 1（即范数 $\sqrt D$，与 $\gamma=\mathbf 1$ 的 LayerNorm 相同），但均值一般非零；
- **不变性只剩缩放**：$\operatorname{RMS}(\alpha x)=\alpha\operatorname{RMS}(x)$ 保证 $\mathcal N(\alpha x)=\mathcal N(x)$；对平移 $x+c\,\mathbf 1$ **不**不变——全 $\mathbf 1$ 分量会被当作信号的一部分参与归一化；
- **参数 $D$**：主流实现（LLaMA、T5 等）无 $\beta$；
- **与 LayerNorm 的恒等关系**：若输入已零均值，则 $\sigma^2=\operatorname{mean}(x^2)$，$\sigma=\operatorname{RMS}$，$\gamma=\mathbf 1,\beta=0$ 时两者**完全相等**——RMSNorm 恰是 LayerNorm 去掉中心化后的版本；
- **论文核心假设**：LayerNorm 成功的关键是 **re-scaling 不变性**，而 **re-centering 不变性是可省的**；实验显示 RMSNorm 性能与 LN 相当，且运行时间减少约 7%–64%（Transformer 机器翻译场景约 7%，其他结构更高）；
- **隐式学习率自适应**：论文的梯度分析表明，权重梯度的归一化项 $R=\frac{1}{\operatorname{RMS}(a)}\Big(I-\frac{(Wx)(Wx)^{\top}}{n\operatorname{RMS}(a)^2}\Big)$ 与输入/权重的整体缩放负相关，起到隐式稳定更新步长的作用。

---

## 4. 手算示例（说明性）

取 $x=[1,3]$，$\gamma=\mathbf 1$，无 $\beta$，忽略 $\epsilon$：

**LayerNorm**：$\mu=2$，$\sigma^2=1$，输出 $[-1,1]$（零均值）。

**RMSNorm**：$\operatorname{RMS}=\sqrt{(1+9)/2}=\sqrt 5$，输出 $[1/\sqrt 5,\ 3/\sqrt 5]\approx[0.447,\ 1.342]$，均值 $\approx0.895\neq0$（均值分量被保留）。

**缩放测试** $x\to[2,6]$：LayerNorm 仍 $[-1,1]$；RMSNorm 仍 $[0.447,1.342]$——两者都缩放不变。

**平移测试** $x\to[2,4]$：LayerNorm 仍 $[-1,1]$；RMSNorm 变为 $[0.632,\ 1.265]$——**平移敏感性是两者唯一的前向行为差异**。

---

## 5. 正向性质对比

| 维度 | LayerNorm | RMSNorm |
|---|---|---|
| 统计量 | $\mu$ 与 $\sigma^2$（两遍归约或 Welford） | 仅 $\operatorname{RMS}$（一遍归约） |
| 中心化 | 有（减均值） | 无 |
| 不变性 | 平移 + 正缩放 | 仅正缩放 |
| 输出统计（$\gamma=\mathbf 1$） | 零均值、单位方差（范数 $\sqrt D$） | RMS = 1（范数 $\sqrt D$），均值非零 |
| 零空间方向数 | 2（全 $\mathbf 1$、$\hat x$） | 1（$\hat x$） |
| 参数量 | $2D$（$\gamma,\beta$） | $D$（$\gamma$，主流无 $\beta$） |
| $\epsilon$ 位置 | $\sqrt{\sigma^2+\epsilon}$ | $\sqrt{\operatorname{mean}(x^2)+\epsilon}$ |
| 典型使用者 | 原始 Transformer、BERT、GPT-2 | T5、LLaMA / Mistral / Qwen / Gemma / DeepSeek（现代 LLM 主流） |

---

## 6. 反向传播对比

设上游梯度 $g=\partial\mathcal L/\partial y$。

**LayerNorm**（忽略 $\gamma$）：

$$
J_{\mathrm{LN}}^{\top}g=\frac{1}{\sigma}\Big(g-\bar g\,\mathbf 1-\hat x\cdot\overline{(g\odot\hat x)}\Big)
$$

正交投影去掉**两个方向**（均值方向、$\hat x$ 方向），再乘 $1/\sigma$。

**RMSNorm**（$r=\operatorname{RMS}(x)$，忽略 $\gamma$）：由 $y_i=x_i/r$ 求导 $\partial y_i/\partial x_j=\delta_{ij}/r-x_ix_j/r^3$，得

$$
J_{\mathrm{RMS}}^{\top}g=\frac{1}{r}\Big(g-\hat x\cdot\overline{(g\odot\hat x)}\Big)
$$

只投影掉**一个方向**（$\hat x$），再乘 $1/r$——**均值方向可以正常流过分支**。

两点衔接：

1. **梯度量级结论通用**：把 [PreNorm与PostNorm归一化位置详解](./PreNorm与PostNorm归一化位置详解.md) 第 10 节中的 $\sigma_l$ 换成 $r_l$，由于 $1/r=\sqrt D/\|x\|$ 与 $1/\sigma$ 同量级、投影范数同样 $\le 1$，"Pre-LN 各层参数梯度 $\Theta(\sqrt D)\cdot\Theta(\|g_L\|)$、与层号和深度无关"的结论对 RMSNorm 版 Pre-Norm **同样成立**，只差零空间少一维。
2. 这也解释了 Zhang & Sennrich 的 $R$ 矩阵结构（$I$ 减去一个秩一项）：秩一项正是 $\hat x$ 方向的自投影。

---

## 7. 在 Pre-Norm 中应用的区别

Pre-Norm 结构 $y=x+F(\mathcal N(x))$。先说相同点——**Pre-Norm 依赖的三件关键性质，两者都提供**：

1. **读入防火墙**：两者都缩放不变，残差流再"胖"，分支输入范数恒为 $\sqrt D$；
2. **写入端有界**：$F(\mathcal N(x))$ 的范数不随流增长，每层只能加性累加；
3. **反向不放大 + 恒等路径主导**：两者反向都是"投影 $\times\ 1/\text{尺度}$"，谱范数 $\le1$，流梯度由恒等项保底。

因此 Pre-Norm 的尺度可控性分析与梯度量级推导（PreNorm 文档第 9、10 节）对两种 Norm 通用。

**差异都围绕"均值/中心化"展开：**

1. **均值分量可见性**：LN 分支对残差流的全 $\mathbf 1$ 分量完全免疫；RMSNorm 分支会看到它并把它计入 RMS。实践中该差异有限：初始化时各写入近似零均值，训练后出现的离群主要是**个别通道的 massive activations**（个别维度幅值极大，参见 [Massive Activations in LLMs](https://arxiv.org/abs/2402.17762)），而非全 $\mathbf 1$ 方向的公共分量。
2. **$\beta$ 偏置**：LN 的 $\beta$ 给分支一个"注入任意常数分量"的通道；RMSNorm 主流实现无 $\beta$，写入更"干净"（LLaMA 系均无偏置）。
3. **对离群大通道的响应**：两种 Norm 的分母都会被极大通道抬高、压缩其余通道；LN 的中心化只去除全局均值，对逐通道离群几乎没有额外保护——这一问题上两者行为接近，专门的缓解手段是 QKNorm、logit softcap 等。
4. **计算与工程**：RMSNorm 少一次中心化归约、寄存器与中间量更少、kernel 更易与后续算子融合；论文实测提速约 7%（Transformer MT）到 25%–64%（RNN 等重归一化结构）。这是现代 LLM 全面转向 RMSNorm 的主要原因。
5. **理论定位**：re-scaling 是关键、re-centering 可省（Zhang & Sennrich 的假设与实验结论），所以 **Pre-Norm 布局下两者基本可互换**。

**实践选择参考**：

- 现代 LLM 主流配置 = Pre-LN 布局 + RMSNorm（无 $\beta$）+ 最终 Norm：LLaMA、Mistral、Qwen、Gemma、DeepSeek 等；
- 经典配置 = 原始 Transformer / BERT 为 Post-LN + LayerNorm；GPT-2 为 Pre-LN + LayerNorm（带 $\beta$）；
- T5 是 Pre-Norm + RMSNorm（无偏置）的早期先例；
- 经验：Norm 公式的选择带来的差异，通常**远小于** Pre/Post 布局、初始化与学习率策略的影响；但从 LN 迁移到 RMSNorm 时应同步审视 $\beta$ 的去除与训练配置的重新匹配（PreNorm 文档第 14 节误解 8）。

---

## 8. 常见误解

1. **"RMSNorm 就是 LayerNorm 去掉 $\beta$。"**不准确：核心是**去掉中心化**（$\mu$ 的计算与减法）；$\beta$ 只是伴随这一简化被一并去掉。
2. **"RMSNorm 输出范数不是 $\sqrt D$。"**$\operatorname{RMS}=1$ 意味着范数恰为 $\sqrt D$，与 $\gamma=\mathbf 1$ 的 LayerNorm 一致。
3. **"RMSNorm 对平移敏感，所以训练不稳定。"**残差流的均值分量在实践中很小；且分支权重可以自行学出重新中心化的线性组合，实验上 RMSNorm 与 LN 表现相当。
4. **"$\epsilon$ 位置不同导致显著行为差异。"**两者 $\epsilon$ 都只起防除零作用，仅在输入范数极小时限制最大放大倍数（约 $1/\sqrt\epsilon$）。
5. **"输入零均值时两者仍有差别。"**此时 $\sigma=\operatorname{RMS}$，$\gamma=\mathbf 1,\beta=0$ 下两者输出完全相等。

---

## 9. 参考

- Ba, Kiros, Hinton, *Layer Normalization*, arXiv:1607.06450, 2016。
- Zhang & Sennrich, *Root Mean Square Layer Normalization*, NeurIPS 2019, [arXiv:1910.07467](https://arxiv.org/abs/1910.07467)（re-centering 可省的假设与实验、提速数据、梯度 $R$ 项与隐式学习率自适应）。
- Sun, Chen, Kolter, Liu, *Massive Activations in Large Language Models*, [arXiv:2402.17762](https://arxiv.org/abs/2402.17762)。
- Xiong et al., *On Layer Normalization in the Transformer Architecture*, [arXiv:2002.04745](https://arxiv.org/abs/2002.04745)。
- 本地：[PreNorm与PostNorm归一化位置详解](./PreNorm与PostNorm归一化位置详解.md)（第 9 节残差流尺度分析、第 10 节 Pre-LN 梯度量级推导）。

> 说明：文中手算示例与"零均值时两者恒等"等条目为说明性推导；提速百分比等数字为原论文报告值，随模型结构与实现变化。
