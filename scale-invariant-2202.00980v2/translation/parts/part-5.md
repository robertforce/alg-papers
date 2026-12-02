<!-- 本文件：arXiv:2202.00980v2《Robust Training of Neural Networks using Scale Invariant Architectures》全文翻译 第 5 部分（原文第 23–36 页） -->
<!-- 覆盖内容：附录 E（续，自引理 E.1 的证明起，至定理 4.5 证明完毕，原文第 23–28 页）、附录 F（带相对全局裁剪的 SGD 收敛的省略证明，原文第 28–34 页）、附录 G（多组尺度不变函数的 SGD 收敛，原文第 34–36 页） -->

## E SGD 收敛速率的省略证明（附录 E，续）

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
