# Robust Training of Neural Networks using Scale Invariant Architectures（arXiv:2202.00980v2）

ICML 2022 · Zhiyuan Li (Princeton) et al., Google Research

## 目录

| 文件 | 说明 | 状态 |
| --- | --- | --- |
| [source/paper.pdf](source/paper.pdf) | 原文（用户提供本地 PDF，36 页） | downloaded |
| [source/paper.extracted.txt](source/paper.extracted.txt) | 机器抽取文本（公式有乱码，以页面图为准） | ready |
| [source/assets/](source/assets/index.md) | 页面渲染 page-01..36 与 9 张图表裁剪资产 | ready |
| [translation/paper.zh-CN.md](translation/paper.zh-CN.md) | 完整中文译稿（含附录 A–G，公式经页面图逐项核对） | translation_complete |
| [translation/parts/](translation/parts/) | 分章翻译底稿 part-1..5 | merged |
| [reading-record.md](reading-record.md) | 结构化精读记录（E1–E17 证据索引） | evidence_verified |
| [article/draft.md](article/draft.md) | 知乎解读文章草稿 | in_review |
| [article/review.md](article/review.md) | 审稿报告（自动质检） | 送交人工 |
| [manifest.md](manifest.md) | 状态与校验信息 | - |

## 一句话总结

把网络改造成尺度不变（0 次齐次）后，SGD + 权重衰减 + 相对全局裁剪（阈值 $\sqrt{2C\lambda/\eta}\|x\|_2$）能以对数级代价容忍任意初始化/损失尺度，SIBERT 用纯 SGD 预训练拿到与 ADAM 训练 BERT 相当的下游性能，优化器显存约为 ADAM 的 1/3。

## 关键定位

- Example 1.1/1.2（p1–2）：k≥2 齐次结构破坏"存在与初始化无关的安全学习率"。
- Theorem 4.1/4.5/4.8（p8–11）：GD/SGD(+WD)(+裁剪) 收敛，对初始化尺度仅对数依赖。
- Table 1（p13）：Base 上 2× 训练量追平 SQuAD1（90.3）、反超 SQuAD2（80.0 vs 78.8），MNLI 差 1.1。
- 局限：无误差棒、无吞吐对比、Softmax→ReLU+行归一化的侵入式改造、微调仍需 LAMB。
