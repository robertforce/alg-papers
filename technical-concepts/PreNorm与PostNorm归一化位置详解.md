# Pre-Norm 与 Post-Norm：Transformer 归一化位置详解

## 1. 二者究竟区别在哪里？

Pre-Norm 和 Post-Norm 描述的是：**归一化层放在子层变换之前，还是放在子层输出与残差相加之后。**

设输入为 $x$，子层变换为 $F$，归一化操作为 $\mathcal N$。

### Pre-Norm

$$
\boxed{y=x+F(\mathcal N(x))}
$$

```text
x ────────────────────────┐
  └── Norm ── F ──────────┤ 加法 → y
```

归一化位于残差分支的内部，先归一化输入，再送入 Attention 或 FFN。

### Post-Norm

$$
\boxed{y=\mathcal N(x+F(x))}
$$

```text
x ─────────────────┐
  └── F ───────────┤ 加法 ── Norm → y
```

先完成子层变换和残差相加，再归一化整个结果。

**Pre/Post 是相对于残差子层结构而言，不是只看 Norm 是否出现在某个线性层的前面或后面。**

本文讨论经典 Pre-Norm/Post-Norm；实际架构还可能使用额外归一化、残差缩放或混合布局。

## 2. 放入完整 Transformer 块

一个 Transformer 块通常包含 Attention 和 FFN 两个残差子层，二者一般各有自己的 Norm 参数。

### 2.1 Pre-Norm 块

$$
h=x+\operatorname{Attention}(\mathcal N_1(x))
$$

$$
y=h+\operatorname{FFN}(\mathcal N_2(h))
$$

```text
输入 x
  ├────────────── 残差 ──────────────┐
  └── Norm1 → Attention ──────────── 加法 → h
                                      ├──────── 残差 ────────┐
                                      └── Norm2 → FFN ───── 加法 → y
```

深层堆叠后通常还会在预测头之前设置一个最终 Norm，用来控制主干最终输出的尺度。这是常见做法，而非由 Pre-Norm 定义强制规定。

### 2.2 Post-Norm 块

$$
h=\mathcal N_1\left(x+\operatorname{Attention}(x)\right)
$$

$$
y=\mathcal N_2\left(h+\operatorname{FFN}(h)\right)
$$

每个残差子层相加后的结果都经过归一化。最初的 Transformer 使用这种典型布局。

## 3. 先理解 Norm：它通常沿哪个维度计算？

设输入：

$$
X\in\mathbb R^{B\times L\times D}
$$

典型 Transformer 的 LayerNorm 或 RMSNorm 沿最后的特征维 $D$ 计算：

```text
对每个 batch、每个 token，独立归一化它的 D 维表示。
```

它通常不跨 batch 统计，也不将整个序列混在一起归一化。因此不要将这里的 Norm 与 BatchNorm 混为一谈。

### 3.1 LayerNorm

对单个 token 的向量 $x\in\mathbb R^D$：

$$
\mu=\frac1D\sum_{i=1}^D x_i
$$

$$
\sigma^2=\frac1D\sum_{i=1}^D(x_i-\mu)^2
$$

$$
\operatorname{LN}(x)_i
=\gamma_i\frac{x_i-\mu}{\sqrt{\sigma^2+\epsilon}}+\beta_i
$$

归一化后再施加可训练缩放与偏置。所以“LayerNorm 输出始终严格零均值、单位方差”只适用于忽略 $\epsilon$ 且未施加一般仿射变换的理想化情况。

### 3.2 RMSNorm

$$
\operatorname{RMSNorm}(x)_i
=\gamma_i\frac{x_i}{\sqrt{\frac1D\sum_jx_j^2+\epsilon}}
$$

常见形式不减均值，也不带加性偏置。

### 3.3 两个相互独立的设计轴

- Pre-Norm/Post-Norm：归一化放在哪里；
- LayerNorm/RMSNorm：采用什么归一化公式。

因此 Pre-Norm 不等于 RMSNorm，Post-Norm 也不等于 LayerNorm。它们可以按架构需求组合。

两种 Norm 公式的完整计算原理、反向传播差异与在 Pre-Norm 中的选型对比，详见 [LayerNorm与RMSNorm计算原理详解](./LayerNorm与RMSNorm计算原理详解.md)。

## 4. 一个简单前向计算例子

为只观察位置差异，设：

$$
x=[1,3]
$$

取 $F(z)=z$，Norm 使用无仿射变换的 LayerNorm，并暂时忽略 $\epsilon$。

这只是教学例子，不代表真实 Attention/FFN 等于恒等映射。

输入的均值为 2，方差为 1，因此：

$$
\mathcal N(x)=[-1,1]
$$

### Pre-Norm

$$
y=x+F(\mathcal N(x))
=[1,3]+[-1,1]=[0,4]
$$

### Post-Norm

$$
y=\mathcal N(x+F(x))
=\mathcal N([2,6])=[-1,1]
$$

二者显然不是交换一下执行顺序而结果不变：

- Pre-Norm 归一化的是送入分支的输入，残差主干本身没有被该 Norm 直接归一化；
- Post-Norm 对残差相加后的整体结果归一化。

## 5. 为什么归一化位置会影响深层训练？

关键在于**残差主干的前向尺度和反向梯度路径**。

下面使用雅可比矩阵表示局部导数。为简洁起见，省略参数下标以及 dropout 等操作。

### 5.1 Pre-Norm：有一条不经过当前 Norm 的恒等路径

$$
x_{l+1}=x_l+F_l(\mathcal N_l(x_l))
$$

局部雅可比为：

$$
\frac{\partial x_{l+1}}{\partial x_l}
=I+J_{F_l}J_{\mathcal N_l}
$$

这里有明确的 $I$ 项。梯度可以经由直接残差路径传递，而不必通过当前子层的归一化变换。

从多层前向看：

$$
x_L=x_0+\sum_{l=0}^{L-1}F_l(\mathcal N_l(x_l))
$$

主干保留原始状态，并累加各层更新。

**这有利于深层优化，但不保证梯度永不爆炸或消失。**多个分支的雅可比、输出尺度、损失与优化器仍可能造成不稳定；最终 Norm 或输出头也仍会影响整体梯度。

### 5.2 Post-Norm：相加后的主干也经过 Norm

$$
x_{l+1}=\mathcal N_l(x_l+F_l(x_l))
$$

局部雅可比为：

$$
\frac{\partial x_{l+1}}{\partial x_l}
=J_{\mathcal N_l}(I+J_{F_l})
$$

注意 $J_{\mathcal N_l}$ 乘在整个残差结果外侧：即使走残差路径，也要经过这一层 Norm 的导数。

多层堆叠时，梯度反复受到这些归一化雅可比影响。相比典型 Pre-Norm，经典 Post-Norm 在深层或较大学习率下往往更依赖合适的初始化、warmup 和残差控制。

但不能将其简单说成“Post-Norm 的梯度必然消失”。归一化的导数会随方向和输入尺度变化，也可能放大某些分量；具体训练行为依赖完整配置。

## 6. Norm 的导数为什么不等于恒等映射？

LayerNorm 会消除输入整体平移的影响。忽略仿射参数时：

$$
\operatorname{LN}(x+c\mathbf 1)=\operatorname{LN}(x)
$$

所以沿全 1 向量的变化不改变输出，该方向不可能原样传递。

对输入尺度的变化，LayerNorm/RMSNorm 在忽略 $\epsilon$、正比例缩放时也具有尺度不变性。这意味着 Norm 会重新分配或压制某些变化方向，而不是仅做一个固定标量缩放。

这解释了为什么：

```text
I + 分支导数
```

与：

```text
Norm 导数 × (I + 分支导数)
```

是不同的梯度结构。

现实中还要考虑 $\epsilon$ 和可训练缩放参数，不能直接把所有方向都描述为严格投影。

## 7. Pre-Norm 的代价：主干尺度可能随深度增长

Pre-Norm 规范化的是分支输入，不是相加后的整个主干：

$$
x_{l+1}=x_l+\Delta_l
$$

若为说明而假设各层增量近似不相关、零均值且每层方差约为 $c$，则：

$$
\operatorname{Var}(x_L)\approx\operatorname{Var}(x_0)+Lc
$$

因此标准差可能按约 $\sqrt L$ 增长。这是简化分析，不是对任意训练模型的严格增长定律。

它可能带来：

- 深层主干尺度变大；
- 单层更新相对主干的比例变小；
- 后续层有时表现得更像小幅修正；
- 深度增加未必自动转化为等比例的有效表征增益。

应把这些看作可能出现的现象，而不是断言“Pre-Norm 后面的层都无用”。常见应对方式包括最终 Norm、残差缩放、合适的初始化，以及宽度/深度相关的参数化。这一增长为何可控、以及它对反向传播的影响，见第 9、10 节的深入分析。

## 8. 残差缩放如何与 Pre-Norm 配合？

可在分支前添加缩放系数：

$$
x_{l+1}=x_l+\alpha_lF_l(\mathcal N_l(x_l))
$$

此时梯度为：

$$
\frac{\partial x_{l+1}}{\partial x_l}
=I+\alpha_lJ_{F_l}J_{\mathcal N_l}
$$

保留恒等路径，同时控制分支增量。

例如，一个包含 $N$ 个 Transformer 块、每块两个残差分支的架构，可以使用：

$$
\alpha=\frac1{\sqrt{2N}}
$$

在理想化的独立增量分析下，该缩放有助于限制累积方差。实际需要与初始化、学习率和其他稳定化设计配合；这不是所有 Pre-Norm 模型的必选公式，也不能单独保证训练稳定。

[OneTrans-V2 原文](../../OneTransV2.2609.28589v1.pdf) §4.3 的 TransBlock 使用 pre-norm 布局、RMSNorm，以及该形式的分支残差乘数。其完整稳定化方案还包括 QKNorm、门控注意力和参数化/优化器设计，不能把效果全部归因于 Pre-Norm。

## 9. 深入：残差流的尺度增长为什么可控

第 7 节说明主干尺度可能随深度增长，这一节解释为什么 Pre-Norm 仍能稳定工作：**所有计算消费者都只通过 Norm 读取残差流，流本身的绝对尺度不进入任何可学习计算。**

### 9.1 增长到底有多快

以单一残差分支记号（每块的 Attention、FFN 各算一个分支）：

$$
x_{l+1}=x_l+F_l(\mathcal N_l(x_l)),\qquad \Delta_l:=F_l(\mathcal N_l(x_l))
$$

标准初始化时刻有三个量级事实：

1. **归一化输出范数被钉死**：$\|\mathcal N_l(x_l)\|=\sqrt D$（逐元素零均值、单位方差，$\gamma=\mathbf 1$ 时），与层号无关；
2. **分支写入有界**：$\|\Delta_l\|=\Theta(\sqrt D)$（分支内各线性层谱范数 $O(1)$，输出逐元素 $O(1)$）；
3. **残差流是求和结构**：

$$
x_L=x_0+\sum_{l}\Delta_l
$$

若各 $\Delta_l$ 方向近似随机（与流近似正交累加），则 $\|x_l\|^2\approx\|x_0\|^2+\sum_{k<l}\|\Delta_k\|^2$，即 $\|x_l\|\approx\sqrt{l+1}\cdot\sqrt D$；最坏情形（写入与流完全对齐）由三角不等式给出线性上界 $\|x_l\|\le\|x_0\|+\sum_k\|\Delta_k\|=O(l\sqrt D)$。无论哪种，都是**多项式的加性累加，结构上不存在乘性放大**——深度只能"累加"，不能"放大"。

训练后的真实模型中，由于权重学出与残差流对齐的放大方向，增长常表现为**温和的指数**：对 GPT2-XL 的实测约为每层 $1.045$ 倍（见文末参考的 LessWrong 测量），数十层累计也只有数倍。增长率由学到的权重尺度决定，而不是由 Pre-Norm 结构本身决定。

### 9.2 读入端 Norm 的三重防御

"输出爆炸"的担忧本质是：$\|x_l\|$ 变大后，会不会把下游计算一起放大？Pre-Norm 的答案是把"读"和"写"都钉死：

1. **读入端：尺度不变防火墙。**归一化对正尺度不变：

$$
\mathcal N(\alpha x)=\mathcal N(x)\quad(\alpha>0)
$$

分支（Attention、FFN）和标准设计中的最终输出头，都只通过 $\mathcal N$ 读取残差流。因此无论 $\|x_l\|$ 涨到多少，**分支实际看到的输入范数恒为 $\sqrt D$**，流尺度的放大无法传递进任何可学习计算。流尺度只存在于"残差流的坐标系内部"，对每个消费者不可见。

2. **写入端：有界增量。**分支输出 $\Delta_l=F_l(\mathcal N_l(x_l))$ 的输入被 Norm 钉死，输出范数于是也是 $\Theta(\sqrt D)$，与 $\|x_l\|$ 无关。每层对流的修改是加法而非乘法。

3. **封口：最终 Norm。**若没有最终 Norm，输出头直接读 $x_L$，logits 会继承 $\|x_L\|$ 的尺度，那才是真正的输出爆炸。标准 Pre-Norm 设计（如 GPT-2 的 `ln_f`）在预测头前放最终 Norm，恰好把这个口子封上。

一句话：**残差流的尺度增长被限制为一个"只有残差流自己知道"的坐标漂移；读入防火墙、写入端有界、最终 Norm 封口，三者合起来使增长无害。**

### 9.3 防御不到的部分

这套机制有明确的边界：

- **相对贡献递减**：$\|\Delta_l\|/\|x_l\|\approx 1/\sqrt l\to 0$，越靠后的层相对流的比例越小，行为趋近小幅修正甚至恒等。有实证工作报道深度 Pre-Norm 模型中相当比例的层接近可移除；[The Curse of Depth](https://arxiv.org/abs/2502.05795) 将其归因为 Pre-LN 的系统性问题，并提出 LayerNorm Scaling 修复。
- **数值精度**：大范数主干上累加小更新，低精度格式（如 FP16）可能把更新舍入掉；这是残差缩放、更高精度残差等设计的动机之一。
- **权重驱动的增长**：训练后的温和指数增长说明"写入有界"只对固定权重成立；权重自身学成放大器时，注意力 logit 的增长需要 QKNorm 这类专门机制（见第 12 节），与流尺度不变性正交。
- **零空间丢弃**：Norm 的反向投影会去掉全 1 方向与自身方向（见第 10.2 节），这些方向的信息在分支内不可见（只经恒等路径通过）。

## 10. 深入：深度 $L$ 的 Pre-LN 各层参数梯度量级

目标：说明初始化时刻，Pre-LN 每一层参数的梯度范数量级是多少、怎么算。结论先行：

$$
\boxed{\ \left\|\frac{\partial \mathcal L}{\partial W_l}\right\|_F=\Theta(\sqrt D)\cdot\Theta(\|g_L\|)\quad\text{与层号 } l \text{ 和总深度 } L \text{ 无关}\ }
$$

其中 $g_l:=\partial\mathcal L/\partial x_l$ 为残差流梯度（$\|g_L\|$ 由损失与输出头决定，视为给定常数），$D$ 为隐层宽度。直观原因：**参数梯度 = 流梯度与该层输入的外积**；恒等路径使流梯度逐层无损，Norm 使输入范数恒为 $\sqrt D$，两个因子都不随深度变化。

以下为推导。假设：逐 token 分析；$\gamma=\mathbf 1$、$\epsilon\to 0$；标准初始化（分支内线性层谱范数 $O(1)$、分支输出逐元素 $O(1)$）；结论为初始化时刻的量级，不是对训练后网络的保证。

### 10.1 前向量级事实

同第 9.1 节：

$$
\|\mathcal N_l(x_l)\|=\sqrt D,\qquad \|F_l(\mathcal N_l(x_l))\|=\Theta(\sqrt D),\qquad \|x_l\|\approx\sqrt{l+1}\,\sqrt D
$$

第三条是随机方向的说明性近似。记 $\sigma_l=\|x_l\|/\sqrt D\approx\sqrt{l+1}$。

### 10.2 关键引理：Norm 的反向 = 正交投影 × $1/\sigma$

对 $y=\mathcal N(x)=\hat x\odot\gamma+\beta$、$\hat x=(x-\mu\mathbf 1)/\sigma$，反向传播满足：

$$
J_{\mathcal N}(x)^{\top}g=\frac{1}{\sigma}\Big(g-\bar g\,\mathbf 1-\hat x\cdot\overline{(g\odot\hat x)}\Big)
$$

括号内是先去掉均值方向、再去掉 $\hat x$ 方向，即一个正交投影 $P$（$\|P\|_2\le 1$）。于是：

$$
\|J_{\mathcal N}^{\top}\|_2\le\frac{1}{\sigma_l}=\frac{\sqrt D}{\|x_l\|}\approx\frac{1}{\sqrt{l+1}}
$$

两个推论：

- Norm 的反向**从不放大**梯度（投影范数 $\le 1$，缩放因子 $1/\sigma_l<1$）；
- 残差流越"胖"（$\|x_l\|$ 越大），分支能分到的梯度越被压小——这正是第 9.2 节"读入防火墙"在反向的镜像。

### 10.3 流梯度：恒等路径保底，分支项被阻尼

对 $x_{l+1}=x_l+F_l(\mathcal N_l(x_l))$ 反向求导：

$$
g_l=g_{l+1}+\underbrace{J_{\mathcal N,l}^{\top}J_{F_l}^{\top}\,g_{l+1}}_{=:B_l}
$$

- **恒等项**：展开 $g_l=g_L+\sum_{k\ge l}B_k$，$g_L$ 原样出现在每一个 $g_l$ 中，损失梯度无损直达最底层，不存在连乘衰减；
- **分支项**：结合 10.2 与分支 Jacobian 谱范数 $O(1)$：

$$
\|B_l\|\le\frac{c}{\sqrt{l+1}}\,\|g_{l+1}\|,\qquad c=O(1)
$$

各分支项方向近似随机时，按 RMS 累加只贡献 $\|g_L\|\cdot O(\sqrt{\textstyle\sum_k c^2/k})=O(\sqrt{\log L})\cdot\|g_L\|$。因此：

$$
\|g_l\|=\Theta(\|g_L\|)\quad\text{（典型情形，与 } l,\ L \text{ 基本无关）}
$$

最坏情形的三角不等式上界 $\|g_L\|\prod_l(1+c/\sqrt l)$ 会随 $L$ 增大，但那是很松的上界，不是典型行为。

作为对照，Post-LN 的对应递推是 $g_l=J_{\mathcal N,l}^{\top}(I+J_{F_l})^{\top}g_{l+1}$：**没有恒等旁路**，梯度每层都要穿过 Norm 投影与分支 Jacobian 的乘积，逐层收缩随深度累积，底层梯度衰减、输出层附近参数梯度偏大，首尾失衡随 $L$ 扩大——这是 Post-LN 需要 warmup 的经典解释。[Xiong et al., 2020](https://arxiv.org/abs/2002.04745) 在初始化假设下证明了这两个定性结论（Post-LN 梯度失衡、Pre-LN 梯度良好，且 Pre-LN 各层梯度不随深度消失）。

### 10.4 参数梯度：外积结构的直接收益

分支内线性层参数梯度的通用形态是"$\delta$ 与该层输入的外积"（$\delta$ 为该层输出端的梯度）。

**输出投影**（$y=W_{\text{out}}h$，如注意力 $W_O$、FFN down）：残差加法 $x_{l+1}=x_l+y$ 直接给出

$$
\frac{\partial \mathcal L}{\partial y}=g_{l+1}
\quad\Rightarrow\quad
\frac{\partial \mathcal L}{\partial W_{\text{out}}}=g_{l+1}h^{\top},
\qquad
\left\|\frac{\partial \mathcal L}{\partial W_{\text{out}}}\right\|_F=\|g_{l+1}\|\cdot\|h\|=\Theta(\|g_L\|)\cdot\Theta(\sqrt D)
$$

**输入端投影**（从 $\mathcal N_l(x_l)$ 出发，如 $W_Q,W_K,W_V$、FFN up）：

$$
\left\|\frac{\partial \mathcal L}{\partial W_{\text{in}}}\right\|_F\approx\|\delta\|\cdot\|\mathcal N_l(x_l)\|=\Theta(\|g_L\|)\cdot\sqrt D
$$

其中 $\delta$ 由 $g_{l+1}$ 经分支内 Jacobian 回传，初始化时谱范数 $O(1)$，量级不变；$W_Q,W_K$ 还要穿过 softmax 的 Jacobian（初始化时注意力近似均匀，额外收缩），只会更小。

**Norm 增益 $\gamma_l$**：梯度形如 $\sum_{\text{token}}g\odot\hat x$，量级 $O(\|g\|)=O(1)$。

汇总（初始化时刻）：

| 量 | 量级 | 随 $l$ / $L$ |
|---|---|---|
| 流梯度 $\|g_l\|$ | $\Theta(\|g_L\|)$ | 基本无关 |
| 输出投影参数梯度（Frobenius） | $\Theta(\sqrt D)\cdot\Theta(\|g_L\|)$ | 无关 |
| 输入端投影参数梯度（Frobenius） | $\Theta(\sqrt D)\cdot\Theta(\|g_L\|)$（更小因子） | 无关 |
| $\gamma_l$ 梯度 | $O(1)$ | 无关 |

逐参数平均（Frobenius 除以参数个数 $D^2$）约为每元素 $\Theta(1/\sqrt D)$。各层梯度均匀，意味着**无需依赖 warmup 调和首尾失衡，也无需按层定制学习率**——这正是 Pre-LN 在极深网络中可训练性优势的梯度侧本源。

### 10.5 计算方法论小结

1. 写出每层前向映射，钉住三个前向量级：$\|\mathcal N_l(x_l)\|=\sqrt D$、$\|F_l\|=\Theta(\sqrt D)$、$\|x_l\|\approx\sqrt{l+1}\sqrt D$；
2. 写出 Norm 反向引理：投影 $\times\,1/\sigma$，得 $\|J_{\mathcal N}^{\top}\|\le 1/\sigma_l\approx1/\sqrt{l+1}$；
3. 写流梯度递推 $g_l=g_{l+1}+B_l$：恒等项保底、分支项按 $1/\sqrt l$ 阻尼，得 $\|g_l\|=\Theta(\|g_L\|)$；
4. 参数梯度写成外积：$\partial\mathcal L/\partial W=\delta\otimes(\text{该层输入})$，输出投影处 $\delta=g_{l+1}$（恒等加法免费给出）；
5. 乘出量级：$\Theta(\|g_L\|)\cdot\Theta(\sqrt D)$，与 $l$、$L$ 无关。

### 10.6 适用条件与边界

- 以上是**初始化时刻**、标准初始化、$\gamma=\mathbf 1$、$\epsilon\to0$ 下的量级分析（说明性推导）；训练后的网络中流增长转为温和指数、写入方向与流对齐，各层梯度会重新分布。
- 若使用残差缩放 $\alpha_l=1/\sqrt{2N}$（第 8 节、GPT-2 式初始化），分支参数梯度再整体乘 $\alpha_l$。
- 深度方向的"梯度均匀"也有代价：深层相对贡献递减与 [Curse of Depth](https://arxiv.org/abs/2502.05795) 现象；其提出的 LayerNorm Scaling 在 Norm 输出上乘 $1/\sqrt D$，同时缩小前向写入与反向分支梯度，重新拉开层间差异。
- 本节为逐 token 向量分析；跨 batch/序列的聚合只需再求和，不改变量级结论。

**本节参考**

- [On Layer Normalization in the Transformer Architecture（Xiong et al., ICML 2020）](https://arxiv.org/abs/2002.04745)：初始化时 Post-LN 梯度失衡、Pre-LN 梯度良好的均值场理论分析。
- [The Curse of Depth in Large Language Models（NeurIPS 2025）](https://arxiv.org/abs/2502.05795)：Pre-LN 深层趋恒等的系统分析与 LayerNorm Scaling。
- [Peri-LN: Revisiting Layer Normalization in the Transformer Architecture（2025）](https://arxiv.org/html/2502.02732v1)：Pre-LN 方差随深度增长与梯度稳定性的对比。
- [Residual stream norms grow exponentially over the forward pass（LessWrong）](https://www.lesswrong.com/posts/8mizBCm3dyc432nK8/residual-stream-norms-grow-exponentially-over-the-forward)：训练后残差流范数的实测增长（GPT2-XL 约 1.045/层）。
- [Pre-LN vs Post-LN Gradients（fanpu.io）](https://fanpu.io/artifacts/pre-ln-vs-post-ln-gradients/)：两种布局梯度结构的直观对比。

## 11. 哪一种更好？

| 维度 | 典型 Pre-Norm | 典型 Post-Norm |
|---|---|---|
| 子层公式 | $x+F(\mathcal N(x))$ | $\mathcal N(x+F(x))$ |
| Norm 作用对象 | 分支输入 | 残差相加后的整体结果 |
| 残差直通路径 | 存在不经过当前 Norm 的路径 | 相加后仍经过当前 Norm |
| 深层优化 | 通常更容易稳定训练 | 往往更依赖初始化、warmup 和残差设计 |
| 主干尺度 | 可能随深度增长 | 每个子层后受 Norm 调整 |
| 最终 Norm | 常见 | 取决于架构，一般末尾子层已有 Norm |
| 效果判断 | 依赖完整训练与模型设置 | 依赖完整训练与模型设置 |

实践上，深层大模型常用 Pre-Norm 作为稳定训练的基础，但不是“Post-Norm 永远较差”的定理。

对具体任务，应在合理匹配参数、训练预算和超参数的条件下比较。直接把一个布局换成另一个，沿用所有学习率、初始化和最终 Norm 设置，可能得到失真的结论。

## 12. 与 QKNorm、Gated Attention 的区别

### Pre-Norm / Post-Norm

描述 Transformer 残差子层中 Norm 的位置。

### QKNorm

对投影得到的 Query、Key 再做归一化，通常按头操作，以控制注意力 logit 的尺度。

即使分支输入已经经过 RMSNorm，Q/K 投影的范数仍会影响注意力分数，所以 QKNorm 不因 Pre-Norm 而自动多余。

### Gated Attention

对注意力输出施加输入相关门控，控制写回残差流的内容。这不是 Norm，也不是残差布局。

### SwiGLU

是 FFN 的内部门控结构，可以放入 Pre-Norm 或 Post-Norm 块。详见 [SwiGLU 门控前馈网络详解](./SwiGLU门控前馈网络详解.md)。

## 13. 概念代码

```python
# 概念伪代码：省略 dropout、位置编码、mask 和残差缩放

def pre_norm_block(x):
    h = x + attention(norm1(x))
    y = h + ffn(norm2(h))
    return y


def post_norm_block(x):
    h = norm1(x + attention(x))
    y = norm2(h + ffn(h))
    return y
```

实际识别时不要只搜索 `norm` 的调用位置，要检查它与加法、残差分支、最终输出归一化的完整数据流。

## 14. 常见误解

1. **“Pre-Norm 是在加残差之前做 Norm。”**这不够精确；经典 Pre-Norm 是对子层输入先做 Norm，随后运行子层，最后才加残差。
2. **“Pre-Norm 不会有梯度问题。”**它保留较直接的路径，但整体稳定性仍受分支和优化配置影响。
3. **“Post-Norm 的梯度一定消失。”**不是；关键是各层 Norm 改变梯度传递结构，实际可能放大也可能压缩不同方向。
4. **“Pre-Norm 就是 RMSNorm。”**一个是位置，一个是公式。
5. **“有 Pre-Norm 就不需要 QKNorm。”**两者作用在不同位置，控制不同尺度。
6. **“Norm 会把所有 token 混起来。”**典型 LayerNorm/RMSNorm 沿单 token 的特征维归一化。
7. **“Post-Norm 每层输出范数完全固定。”**可训练仿射参数、$\epsilon$ 和所用 Norm 形式都会影响这一说法。
8. **“换个位置，参数一样，所以训练配置也可以完全不变。”**布局改变了前向尺度和梯度结构，可能需要重新匹配训练配置。

## 总结

**Pre-Norm 先规范化分支输入，再把更新加回未直接归一化的残差主干；Post-Norm 则规范化整个残差相加结果。前者保留更直接的恒等梯度路径，通常更利于深层优化，但也需要处理主干尺度增长；后者逐层调整主干尺度，却让残差梯度同样经过 Norm。**
