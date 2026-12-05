# HiRank：完整翻译与详细解读

论文：**Unified Heterogeneous Feature Interaction via Effective-Rank Scaling for Recommender Systems**（HiRank），Alibaba（淘宝）/ 中国人民大学 / 中科院自动化所，arXiv:2610.35318v4（2026-11-06），10 页。原文 PDF 已归档为 `source/paper.pdf`（SHA-256 bc38b155…481731）。

## 阅读入口

1. **[详细解读](article/draft.md)**：建议先读。涵盖统一骨干的四类令牌槽位、门控序列注意力、主序列引导 + 候选条件的双查询长期检索、Mix/Revert 头级令牌交互、场景感知压缩与 High-Rank Attention、解耦变体，以及主结果、消融归因排序、eRank 诊断、缩放与在线 A/B 的完整数字和证据边界。
2. **[完整中文译稿](translation/paper.zh-CN.md)**：按原文章节翻译正文，保留 13 组编号公式、4 幅图、4 张表与 35 条参考文献。
3. **[原文 PDF](source/paper.pdf)**：原样归档；[文本抽取](source/paper.full.txt) 与 8 张图表裁剪见 [source/assets/](source/assets/)。
4. **[证据与阅读记录](reading-record.md)**：E1–E14 证据索引（页码定位）、消融排序、工程判断与局限清单。
5. **[审查记录](article/review.md)** / **[文件清单与状态](manifest.md)**。

## 核心理解

HiRank 把行为序列建模与特征交互放进同一组 block：主序列状态持续更新，长期记忆只读、经双查询（兴趣查询 + 候选查询）检索，异构令牌按头混合，末级用场景令牌压缩出紧凑状态再投影成复合令牌做高阶注意力。离线 Homepage AUC 0.9163（对最强基线 +0.0009）、GAUC 0.7780（+0.0019）；在线首页 Orders/u +2.27%（p<0.01）、GMV/u +2.86%（p<0.05）。消融显示令牌交互 + High-Rank Attention 联合移除降幅最大（AUC −0.0020），eRank 诊断给出「混合与检索增秩、高秩注意力保秩」的谱对照。

## 注意

- 稠密参数 299.04M 不含 embedding 表；每候选 1.530 GFLOPs 约为生产 Base（0.043）的 36 倍，成本档位在解读中单列说明。
- 解耦变体（论文 Figure 2）只有设计、没有实验数字；互补检索的双查询通路未单独消融。
- 离线 AUC 增量未报显著性检验；在线实验仅首页场景。
- 本目录为本地学习稿；`draft.md` 表示解读尚未经过用户人工审核，未做任何发布操作。
