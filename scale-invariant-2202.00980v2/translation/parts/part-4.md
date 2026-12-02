# 附录（第 17–22 页）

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

<!-- 注：本部分覆盖原文第 17–22 页。第 22 页末出现附录 E 标题及引理 E.1 的陈述（证明自第 23 页起，由下一分册继续）。 -->
