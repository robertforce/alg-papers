# 图表资产索引（HiRank.2610.35318v4）

来源：`../paper.pdf`（arXiv:2610.35318v4，共 10 页）。所有资产由原 PDF 页面按 3.2x 渲染后精确裁剪，未修改数据与图例。

| asset_id | source_label | source_page | 类型 | caption 摘要 | status | 本地文件 |
| --- | --- | --- | --- | --- | --- | --- |
| fig-01 | Figure 1 | 4 | method_diagram | HiRank 总览：门控主序列建模 + 长期记忆检索 + 头级令牌混合 + 场景感知压缩后的 High-Rank Attention | ready | fig-01-overview.png |
| fig-02 | Figure 2 | 5 | method_diagram | 用户-商品解耦变体：U/I 双流、M-FALCON 门控序列建模、掩码头级 SwiGLU 与方向矩阵 D | ready | fig-02-decoupled.png |
| fig-03 | Figure 3 | 8 | result_chart | 354 个对齐训练步上的池化 eRank 分布：(a)(b) 混合块、(c) 记忆检索、(d) High-Rank Attention | ready | fig-03-erank.png |
| fig-04 | Figure 4 | 8 | result_chart | 缩放实验：(a) HiRank Block 宽/长/深、(b) High-Rank Attention 复合令牌宽/数量/层数 | ready | fig-04-scaling.png |
| table-01 | Table 1 | 6 | table | 淘宝/首页近似日数据集统计 | ready | table-01-dataset.png |
| table-02 | Table 2 | 6 | table | 主性能对比（Homepage / Main Search 的 AUC/GAUC/PCOC/RI + 参数量/GFLOPs） | ready | table-02-performance.png |
| table-03 | Table 3 | 7 | ablation | 组件消融（门控注意力、互补检索、令牌交互、High-Rank Attention） | ready | table-03-ablation.png |
| table-04 | Table 4 | 8 | table | 线上 A/B：PV/Click UV/Orders/u/GMV/u/DAC 相对变化 | ready | table-04-online.png |

核对说明：所有表格数值均已与 PDF 页面渲染图逐项目视核对，与文本抽取一致（见 `paper.full.txt`）。图 3 各子图均值（96.51→112.80、128.36→134.80、24.52→54.88、228.58→224.09）已与图内标注核对。
