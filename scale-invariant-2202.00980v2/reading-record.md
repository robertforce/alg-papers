---
title: "Robust Training of Neural Networks using Scale Invariant Architectures"
version: arXiv:2202.00980v2 (ICML 2022)
source_file: ./source/paper.pdf
translation_file: ./translation/paper.zh-CN.md
status: evidence_verified
---

# 阅读记录

## 问题与已有方法不足

- 问题：Transformer 类网络训练不稳定，通常依赖自适应优化器（ADAM 等）+ 精细调学习率才能稳定训练，但其原因缺乏形式化解释（§1，p1）。
- 论文假说：不稳定的主要根源是网络的 k 次齐次（k-homogeneous，k≥2）结构——参数整体放大 s 倍时输出放大 s^k 倍（§1，p1）。
- Example 1.1（p1–2）：把 1 维逻辑回归改写成 2k 次齐次参数化 $X=x_1\cdots x_{2k}$ 后，当 $\eta \ge \frac{2}{|\nabla\tilde L(X^{(0)})|}\,(X^{(0)})^{\frac{1}{k}-1}$ 且初值大于全局最优时，迭代单调爆掉；学习率必须按初始化尺度网格搜索。（公式已对照 p2 与 p19 渲染图核实）
- Example 1.2（p2）：低秩矩阵分解中 A、B 初始化尺度失衡（$\sigma_A^2 \gg \sigma_B^2$）时，光滑度由 $\lambda_{\max}(BB^\top)$、$\lambda_{\max}(AA^\top)$ 分别决定，学习率被迫取 $O(1/\sigma_A^2)$，导致 A 的梯度量级只有 $O(\sigma_B)$、学习几乎冻结。
- 已有方法的不足：自适应方法有效但多花约 2–3 倍优化器状态显存；ADAFACTOR 省显存但大模型仍需动量保稳定（§2，p3–4）。归一化带来的尺度不变性已有收敛分析（Arora et al. 2018：GD $O(T^{-1/2})$、SGD $e^O(T^{-1/4})$），但常数对初始化/损失尺度敏感（§2.2，p4；§3.2 末 p6）。

## 关键贡献

- 三件套配方（Abstract p1；§3 p5）：
  1. 架构改造为尺度不变（0 次齐次），参数范数不影响网络输出；
  2. SGD + 权重衰减（WD）训练；
  3. 可选的 Relative Global Clipping：全局梯度范数裁剪阈值取 $\sqrt{2C\lambda/\eta}\,\|x\|_2$，默认 $\sqrt C=2$。
- SIBERT：按该配方改造的 BERT。核心构件齐次性见 Table 2（p17）；SI-Attention 用 ReLU + 行归一化替换 Softmax：$\text{SI-Attention}(Q,K,V)=N(\text{ReLU}(QW^Q(KW^K)^\top)VW^V)$（§3.1 p5–6，Figure 7 p18）。GeLU 换成 ReLU 以保齐次（Appendix A，p17）。
- Relative Global Clipping 推导（§3.3 p7）：若随机梯度范数恒为 σ，齐次性给出 $\langle\nabla L_\gamma,x\rangle=0$，范数迭代 (1) 的平衡点满足 $\|\nabla L_\gamma(x)\|_2 = \sqrt{\lambda(2-\eta\lambda)/\eta}\,\|x\|_2$，故阈值至少 $\sqrt{2\lambda/\eta}\|x\|_2$；该阈值对缩放 $(L,\eta,\lambda)\to(cL,\eta/c,c\lambda)$ 与 $(x,\eta,\lambda)\to(cx,c^2\eta,\lambda/c^2)$ 不变（Lemma 2.4，p5）。脚注 1（p7）：推导中丢掉 $-\eta\lambda$ 项，实际 $\eta\lambda$ 通常 <1e-4。
- 理论（§4）：
  - Theorem 4.1（GD+WD，p8）：$\eta\lambda\le 1/2$ 时 $T_0=\lceil\frac{1}{2\eta\lambda}[\ln\frac{\|x^{(0)}\|_2^2}{\rho\pi^2\eta}+3]\rceil$ 步内 $\min_t\|\nabla L(x^{(t)})\|_2^2\le 8\pi^4\rho^2\lambda\eta$，匹配非凸 $O(1/\sqrt T)$ 率，对损失缩放/初始化尺度仅对数依赖。
  - 已知弱点（p8）：固定 $\eta\lambda$ 长训后 WD 使范数趋 0、sharpness 升到 2/η 以上会再次失稳（Li et al. 2020；Lobacheva et al. 2021；Edge of Stability 特例）。
  - Theorem 4.5（SGD+WD，p9–10）：Condition 4.4（本质要求梯度范数平方不超过其均值 × 约 $1/\sqrt{\eta\lambda}\approx 350$，实验 $\eta=8e{-4},\lambda=0.01$）下以概率 $1-5\delta$ 范数平方进入 $\frac{\bar\sigma^2}{2}\le\frac{2\lambda}{\eta}\|x^{(t)}\|_4^4\le 4\bar\sigma^2$，梯度方向达 $O(T^{-1/4})$ 率（式 (7)），对 (A1)–(A3) 缩放最多多花 $O(\frac{\ln c}{\eta\lambda})$ 步。
  - Theorem 4.8（√C-clipped SGD+WD，p11）：在 Assumption 4.7（C-裁剪均值下方集中）下范数收敛 (8)：$\frac{\mu_C}{2}\le\frac{2\lambda}{\eta}\|x^{(t)}\|_4^4\le 2\underline\mu_C$，且不需要最大梯度范数 M 的假设——把超过 $C\cdot\mu_{P_x,C}$ 的梯度改成无穷大也不影响结论；若裁剪引入的偏差小（实验中触发率约 1.5%）则收敛到近似驻点 (9)。

## 实验与收益归因

- 设置（§5 p11–12）：BERT-base 规模；SIBERT 尺度不变部分（编码器）用 SGD+WD，分段常数学习率 8e-4、无 warmup、600k/900k 步除以 10、共 1M 步、WD=1e-2；非尺度不变部分（embedding、CLS 头）用 LAMB。微调：BERT 用 ADAM，SIBERT 用 LAMB（因 ADAM 对尺度极敏感）。
- 预训练损失（Figure 3，p12）：SIBERT+2-clipped SGD+WD 最终损失 ≈1.5，接近 BERT+AdamW；BERT+SGD（小学习率）停在 ≈3.3。收益归因：尺度不变架构消除 k 齐次正反馈是稳定性的必要条件，WD+clipping 贡献速度与范数控制。
- 下游（Table 1，p13）：Base 上 BERT(ADAM) MNLI 84.4 / SQuAD1 90.3 / SQuAD2 78.8 / 预训练损失 1.479；SIBERT(SGD+WD) 81.1/88.1/74.8/1.672；+clipping 82.6/89.3/76.8/1.58；+2x 训练量 83.3/90.3/80.0/1.495（SQuAD 反超）。Large 同趋势：86.8/92.4/84.1/1.181 vs +2x 86.4/92.4/83.1/1.194。表注：ADAM 比 SGD 多用 3X 内存。
- 初始化鲁棒（Figure 1 p10，Figure 2 p12）：初始化标准差 0.002/0.02/0.2 跨两个数量级，SGD+WD 与 2-clipped 版本全部收敛；纯 SGD 即使在尺度不变架构上也有尖峰、大初始化时停滞（范数停在 1e7）。SGD+WD 把范数平方快速拉到 ≈1e4 的平衡区，clipping 消除范数尖峰（对应 Theorem 4.8）。
- 统计可信度边界：论文未报方差/多次运行置信区间；MNLI 差距（83.3 vs 84.4）与 SQuAD2 反超（80.0 vs 78.8）均无误差棒。

## 图片与表格资产

| Asset | 来源 | 状态 | 支持结论 | 本地文件 |
| --- | --- | --- | --- | --- |
| Figure 1 | p10 | ready | E12 初始化尺度鲁棒 | source/assets/fig-01.png |
| Figure 2 | p12 | ready | E13 范数动态与 clipping 作用 | source/assets/fig-02.png |
| Figure 3 | p12 | ready | E11 预训练损失对比 | source/assets/fig-03.png |
| Figure 4 | p18 | ready | SIBERT 总体结构 | source/assets/fig-04.png |
| Figure 5 | p18 | ready | (2;2)-齐次编码器层 | source/assets/fig-05.png |
| Figure 6 | p18 | ready | (0;2)-齐次 FF 层 | source/assets/fig-06.png |
| Figure 7 | p18 | ready | SI-Attention 设计 | source/assets/fig-07.png |
| Table 1 | p13 | ready | E10 下游性能 | source/assets/table-01.png |
| Table 2 | p17 | ready | 构件齐次性 | source/assets/table-02.png |

## 工程判断

- 显存收益是硬的：去掉一、二阶动量，优化器状态约为 ADAM 的 1/3（表注口径 3X）。
- 落地前提：模型可以整体改造成尺度不变（注意力和残差路径全部 0 齐次），Softmax 换 ReLU+行归一化会改变注意力分布形态，对既有关联结构（如位置偏置）的兼容性论文未讨论。
- 微调阶段仍离不开自适应类优化器（SIBERT 用 LAMB），"摆脱自适应"只对预训练主体成立。
- 收敛理论对超参的承诺是"对数依赖"而非"免调参"：$\eta\lambda$ 仍需小（<0.1、实际 8e-6），且固定 $\eta\lambda$ 长训存在二次失稳风险。
- 对推荐/生成式推荐场景的迁移价值：序列推荐里 Transformer + RQ-VAE 等模块若做尺度不变改造，可用 SGD 降显存；但论文证据仅覆盖 BERT 预训练。

## 局限与未回答问题

1. 实验只做 BERT-base/large 预训练 + 3 个 NLU 下游，无视觉/推荐/更大规模证据。
2. 下游差距未做显著性检验；SQuAD2 的反超可能是单次运行波动。
3. SI-Attention 的 ReLU 会使部分注意力权重为 0，长序列上的表达能力损失未量化。
4. clipping 触发率 1.5% 是实验观察，Assumption 4.7 在真实任务上无法直接验证。
5. Condition 4.4 依赖梯度范数分布不重尾；对损失尖峰频繁的任务（如 MoE、大 vocab）是否成立未知。
6. 论文未给 SIBERT 的训练吞吐（步时延）对比——只论证了显存。

## 证据索引

| ID | 类型 | 结论 | 原文位置 |
| --- | --- | --- | --- |
| E1 | 声明 | 三件套配方与 SIBERT 达到 ADAM 可比性能 | Abstract, p1 |
| E2 | 例子+证明（附录 B） | 2k 齐次参数化在 $\eta$ 过大时单调爆炸 | Example 1.1, p1–2; Appendix B p18–19 |
| E3 | 例子 | 初始化失衡迫使小 LR、A 冻结 | Example 1.2, p2 |
| E4 | 方法定义 | SI-Attention 公式（ReLU+行归一化替换 Softmax） | §3.1, p5–6; Figure 7, p18 |
| E5 | 引理 | 缩放等价性（A1–A3） | Lemma 2.4, p4–5 |
| E6 | 方法推导 | Relative Global Clipping 阈值 $\sqrt{2C\lambda/\eta}\|x\|_2$ 及不变性 | §3.3, p7 |
| E7 | 定理 | GD+WD 收敛界与 $T_0$ | Theorem 4.1, p8 |
| E8 | 定理 | SGD+WD 范数收敛 (6) 与 $O(T^{-1/4})$ 率 (7) | Theorem 4.5, p9–10; Condition 4.4, p9 |
| E9 | 定理 | √C-clipped SGD+WD 范数收敛 (8)，无需最大梯度假设 | Theorem 4.8, p11; Assumption 4.7, p11 |
| E10 | 实验设置 | LR/WD/步数/LAMB 使用细节 | §5 Experimental Setup, p11–12 |
| E11 | 表格 | Table 1 全部下游数值 | Table 1, p13 |
| E12 | 结果图 | 三种初始化尺度全部收敛 | Figure 1, p10 |
| E13 | 结果图 | 范数平方动态、clipping 去尖峰 | Figure 2, p12 |
| E14 | 结果图 | 预训练损失五线对比 | Figure 3, p12 |
| E15 | 结论 | 架构与优化器联合设计主张 | §6, p13 |
| E16 | 附录 | SIBERT 设计细节、GeLU→ReLU、构件齐次表 | Appendix A, p17–18; Table 2, p17 |
| E17 | 脚注 | 阈值推导忽略 $-\eta\lambda$，实际 <1e-4 | Footnote 1, p7 |
