# Transformer 网络结构与计算原理详解

> 本文面向"想真正搞懂 Transformer 内部计算"的读者：从整体架构到每个子模块的公式、张量形状与设计动机。
> 全文配 6 张自制结构图（`assets/transformer/` 目录，SVG 矢量图，可无损缩放）。
> 原始论文：*Attention Is All You Need*，Vaswani et al.，NeurIPS 2017。

---

## 0. 30 秒总览

一句话概括：**Transformer = 「嵌入 + 位置编码 → N 层堆叠（注意力 + 前馈网络）→ 线性 + Softmax」**，完全基于注意力机制，不含任何循环（RNN）或卷积（CNN）。

三个核心机制各司其职：

| 机制 | 作用 | 一句话原理 |
|---|---|---|
| **自注意力** | 跨位置混合信息 | 每个位置对全序列做"软检索"，按相关度加权汇聚 |
| **前馈网络 FFN** | 逐位置非线性变换 | 每个位置独立过同一个两层 MLP（d→4d→d） |
| **残差 + LayerNorm** | 支撑深层堆叠 | 梯度高速公路 + 稳定每层分布 |

它相对 RNN 的两大优势：**训练完全并行**（整句一次性算完，无时间步依赖）、**任意距离一步直达**（任意两 token 间路径长度 O(1)，不存在长程依赖衰减）。

---

## 1. 整体架构：一图看懂

![Transformer 总体架构](assets/transformer/01_overall_architecture.svg)

原始 Transformer 是 **Encoder–Decoder** 结构，用于机器翻译（如 中→英）：

- **编码器（左）**：N=6 层堆叠。每层 = 多头自注意力 + FFN，每个子层都带残差连接和 LayerNorm。**双向**——每个位置能看到源句的全部 token，产出对整句的完整理解（"源序列记忆"）。
- **解码器（右）**：N=6 层堆叠。每层 = **带因果掩码的**自注意力 + **交叉注意力** + FFN。自注意力只允许看左边（生成不能偷看未来）；交叉注意力拿解码器当前序列当 Q，拿编码器输出当 K、V，决定"翻译到这个词时该盯着源句的哪几个词"。
- **输出头**：Linear（映射到词表维度 V）+ Softmax，得到下一个 token 的概率分布。

一次翻译的前向流程（"我爱 NLP" → "I love NLP"）：

1. 源句 4 个 token 嵌入 + 位置编码 → 编码器 6 层 → 输出源序列记忆 `(B, 4, d)`；
2. 解码器输入以 `<s>` 开头 → 掩码自注意力 → 交叉注意力对齐源句 → FFN；
3. 取最后一个位置的输出 → Linear+Softmax → 得到 `P("I"|<s>)` 等；
4. 采样出 "I"，拼回输入，重复 2–3，直到输出 `</s>`。

> 训练时第 2–4 步不是逐步做的：把完整正确答案右移一位整体喂入，**掩码保证并行计算时不偷看**（见第 7、8 节）。

---

## 2. 输入层：Token Embedding 与位置编码

### 2.1 Token Embedding

分词器（BPE / WordPiece 等）把文本切成 token 序列，每个 token 查一个可学习的嵌入表 `E ∈ R^{V×d}`，得到 `(B, L, d)`。原论文有个细节：**嵌入再乘以 √d_model**（512 时约 ×22.6），为了和位置编码的量级匹配。

### 2.2 为什么必须加位置编码

注意力本身是**置换等变**的：把输入序列打乱，输出也跟着同样打乱——对集合没问题，对语言（顺序即语义，"我打他"≠"他打我"）是致命缺陷。所以必须把位置信息显式注入。

原论文用固定正弦编码：对位置 `pos`、维度对 `2i`：

$$PE(pos, 2i) = \sin\left(\frac{pos}{10000^{2i/d_{model}}}\right), \qquad PE(pos, 2i+1) = \cos\left(\frac{pos}{10000^{2i/d_{model}}}\right)$$

每个维度是一条**不同频率**的正弦/余弦波：低维频率高（波长极短，编码精细位置），高维频率低（波长极长，编码粗粒度位置），类似"二进制计数器"的连续版。

![位置编码](assets/transformer/06_positional_encoding.svg)

三条关键性质：

1. **有界**：取值始终在 [-1, 1]，任意长的位置都有定义（可外推到训练没见过的长度）；
2. **相对位移 = 线性变换**：对固定维度对，`(sin θ, cos θ)` 旋转固定角 φ 后就是 `(sin(θ+φ), cos(θ+φ))`，因此 `PE(pos+k)` 可以表示为 `PE(pos)` 的线性函数——模型容易学到"相对位置"关系；
3. **确定性**：不占参数、不需要训练。

> **现代替代方案**：可学习绝对位置编码（BERT/GPT-2）、相对位置编码（T5 bias）、**RoPE 旋转位置编码**（LLaMA/Qwen 系列，把位置信息在注意力打分时以旋转形式注入，外推性更好）、ALiBi（线性偏置）。它们形式不同，目的相同：让注意力"知道顺序"。

---

## 3. 自注意力：Transformer 的心脏

### 3.1 直觉：每个词做一次"软检索"

理解"it"指代什么、"涨"说的是哪支股票，都需要**带着问题去全句找相关信息**。自注意力把这件事参数化：

- **Q（Query 查询）**：我想找什么；
- **K（Key 键）**：每个位置能提供什么信息的"标签"；
- **V（Value 值）**：每个位置携带的实际内容。

每个位置拿自己的 Q 去和**所有**位置的 K 算匹配度，匹配度经 Softmax 变成权重，再对所有 V 加权求和——输出就是"按需从全序列汇聚来的信息"。

### 3.2 计算四步

![缩放点积注意力](assets/transformer/02_scaled_dot_product_attention.svg)

$$\text{Attention}(Q, K, V) = \text{softmax}\left(\frac{QK^\top}{\sqrt{d_k}}\right)V$$

设 Q、K 为 `(L, d_k)`，V 为 `(L, d_v)`（批量和多头维度暂略）：

| 步骤 | 运算 | 形状 | 说明 |
|---|---|---|---|
| ① 打分 | $S = QK^\top$ | (L, L) | 第 (i,j) 元 = 位置 i 的 query 与位置 j 的 key 点积 |
| ② 缩放 | $S / \sqrt{d_k}$ | (L, L) | 稳定 Softmax，见 3.4 |
| ③ 掩码 | $S + M$（禁看处置 −∞） | (L, L) | 可选：因果掩码 / padding 掩码 |
| ④ 归一化 | 每行 Softmax | (L, L) | 每行变成和为 1 的注意力权重 |
| ⑤ 加权 | $\text{softmax}(S)V$ | (L, d_v) | 位置 i 的输出 = 全体 V 的动态加权和 |

### 3.3 手算一个数值例子

取 3 个 token、$d_k = 2$，令：

$$Q = K = \begin{pmatrix}1&0\\0&1\\1&1\end{pmatrix}, \qquad V = \begin{pmatrix}1&2\\3&4\\5&6\end{pmatrix}$$

**① 打分** $QK^\top = \begin{pmatrix}1&0&1\\0&1&1\\1&1&2\end{pmatrix}$（第 3 个 token 与自己点积最大，是 2）

**② 缩放**（$\sqrt{2} \approx 1.41$）：$\begin{pmatrix}0.71&0&0.71\\0&0.71&0.71\\0.71&0.71&1.41\end{pmatrix}$

**④ Softmax（逐行）**：$\begin{pmatrix}0.40&0.20&0.40\\0.20&0.40&0.40\\0.25&0.25&0.50\end{pmatrix}$

**⑤ 加权求和**：第 1 行输出 $= 0.40V_1 + 0.20V_2 + 0.40V_3 = (3.00,\ 4.00)$；三行合起来：

$$\text{Attention}(Q,K,V) \approx \begin{pmatrix}3.00&4.00\\3.41&4.41\\3.51&4.51\end{pmatrix}$$

每个输出行都是三个 value 的"混血"，混合比例由相关性决定——这就是"按相关度汇聚全序列信息"。

### 3.4 为什么要除以 √d_k

设 q、k 的分量是均值 0、方差 1 的独立随机值，则点积 $q \cdot k = \sum_{i=1}^{d_k} q_i k_i$ 的方差为 $d_k$——**维度越高，点积绝对值越大**。大数值进 Softmax 后会逼近 one-hot（胜者通吃），此时 Softmax 饱和、梯度趋近 0，训练就"卡死"了。除以 $\sqrt{d_k}$ 把方差拉回 ~1，保证 Softmax 工作在敏感区。$d_k = 512$ 时缩放前后差约 22.6 倍，不是小修正。

### 3.5 Mask：两种用途

- **Padding mask**：batch 内句子长短不一，填充位置不能被注意到（所有句子对齐处理）；
- **Causal mask（因果掩码）**：解码器专用，位置 i 只许注意 j ≤ i，防止训练时偷看未来。实现上是把禁看位置的分数置 −∞，Softmax 后权重恰好为 0。

### 3.6 复杂度

打分矩阵是 L×L 的：**时间/显存都是 O(L²·d)**。这是 Transformer 处理长文本/长行为序列的主要瓶颈，也是后来各种稀疏注意力、线性注意力、FlashAttention（工程上优化显存 IO，复杂度量级不变）的出发点。

---

## 4. 多头注意力：一次看多个"角度"

![多头注意力](assets/transformer/03_multi_head_attention.svg)

一个注意力头只能学一种"关注模式"。多头把 d_model 拆成 h 份，**每头在低维子空间里独立做注意力，再拼回来融合**：

$$\text{head}_i = \text{Attention}(QW_i^Q,\ KW_i^K,\ VW_i^V), \qquad \text{MultiHead} = \text{Concat}(\text{head}_1, \dots, \text{head}_h)\,W^O$$

- 每头独立的投影矩阵 $W_i^Q, W_i^K, W_i^V \in \mathbb{R}^{d_{model} \times d_k}$，$d_k = d_v = d_{model}/h = 64$（base 配置 h=8）；
- 输出投影 $W^O \in \mathbb{R}^{h \cdot d_v \times d_{model}}$ 把拼接结果混合回 d_model 维；
- **形状全程不变**：进出都是 `(B, L, d_model)`。

为什么有效：不同头可以分工——有的头盯句法关系（主语↔谓语），有的盯指代关系，有的盯相邻位置。类比 CNN 用多组卷积核提取多种特征。原论文消融显示：去掉多头（h=1）或只用低维单头，BLEU 都明显下降。

**参数量**：Q、K、V、O 四个 d×d 投影，共 **4·d²**（base：4×512² ≈ 105 万/层）。

---

## 5. 前馈网络 FFN：逐位置的两层 MLP

$$\text{FFN}(x) = \max(0,\ xW_1 + b_1)W_2 + b_2$$

- $W_1 \in \mathbb{R}^{d \times 4d}$，$W_2 \in \mathbb{R}^{4d \times d}$：**先放大 4 倍再压回**（512→2048→512）；
- **每个位置独立、共享同一组参数**——"我"字过 FFN 和"爱"字过 FFN 用的是同一张表；
- 参数量 **8·d²**（2048×512×2 ≈ 209 万/层），是注意力（4d²）的两倍，**全模型约 2/3 的参数在 FFN 里**。

分工视角：**注意力负责"跨位置搬运信息"，FFN 负责"逐位置加工信息"**。研究发现 FFN 很像 key-value 记忆库（Geva et al., 2021）：W1 的每列像一个"模式探测器"，检测到某种语义模式后，经 W2 写出对应的"知识条目"——大模型的很多事实知识（"巴黎是法国首都"）存储在 FFN 参数里。

> **现代变体**：ReLU → GELU（BERT/GPT）→ **SwiGLU**（LLaMA：门控线性单元，效果更好，常把中间维度改为 ~8d/3 保持参数量持平）。

---

## 6. 残差连接与 LayerNorm：深层可训练的保障

### 残差连接

每个子层的输出是 `x + Sublayer(x)` 而不是 `Sublayer(x)`。恒等通路让梯度可以**无衰减地直通浅层**（残差网络的核心思想），6 层乃至上百层的堆叠才训得动。类比：给梯度修了一条"高速公路"，子层只需学习"增量修正"。

### LayerNorm

对每个 token 的特征向量独立归一化（**沿特征维 d**，与 batch、序列长度无关）：

$$\text{LN}(x) = \gamma \odot \frac{x - \mu}{\sqrt{\sigma^2 + \epsilon}} + \beta$$

只关心"这个 token 自己的特征分布稳不稳"，因此天然适配变长序列；这与 BatchNorm（沿 batch 维统计，受 batch 大小和序列长度干扰）形成对比。

### Post-LN vs Pre-LN

- **原始论文（Post-LN）**：`LN(x + Sublayer(x))`——归一化在残差之后。效果随层数增加变得难训（需要 learning-rate warmup）；
- **现代标准（Pre-LN）**：`x + Sublayer(LN(x))`——归一化在子层内部，恒等通路完全畅通，深层训练稳定得多（GPT-2 之后的事实标准；LLaMA 用 **RMSNorm**——去掉均值中心化的轻量版）。

**单层参数合计 ≈ 12·d²**（注意力 4d² + FFN 8d²），N 层 ≈ 12·N·d²（base 约 6500 万，与论文报告的 65M 一致，其余为嵌入与输出层）。

---

## 7. 编码器与解码器：组装起来

### 7.1 编码器单层：数据流与形状

![编码器单层](assets/transformer/04_encoder_block.svg)

要点：**整层 "(B, L, d) 进、(B, L, d) 出"**——序列长度和 batch 全程不变，变化只发生在特征维内部。注意力先跨位置混合，FFN 再逐位置加工，每个子层都有残差。

### 7.2 解码器：掩码注意力 + 交叉注意力

![解码器](assets/transformer/05_decoder_masked_cross.svg)

解码器比编码器多两样东西：

**① 因果掩码自注意力**：注意力分数矩阵被下三角掩码约束（图中左上角），位置 i 只能看到 j ≤ i。配合"目标序列右移一位"的 teacher forcing，训练时**一次并行**算出所有位置的预测，同时保证每个位置只用"< i 的目标词"——并行高效与因果性兼得。

**② 交叉注意力（Encoder–Decoder Attention）**：

- Q 来自解码器当前序列（形状 L_t × d）；
- K、V 来自**编码器最终输出**（形状 L_s × d）；
- 注意力矩阵形状 **L_t × L_s**——源句和译句长度不必相同，这正是"对齐"的体现：翻译到某个英文词时，模型可以只关注对应的中文词。这也是 Transformer 论文里注意力权重可视化具有可解释性的来源。

---

## 8. 输出层与训练 / 推理

### 输出头

最后接 `Linear: d → V` + Softmax，得到每个位置在词表上的分布 `(B, L, V)`。参数量 d×V（base 约 512×37000 ≈ 1900 万）。常见技巧是**权重绑定**（weight tying）：输出投影直接复用嵌入表 E，省参数且同分布。

### 训练：teacher forcing + 交叉熵

- 输入 = 正确答案右移一位（`<s> 我 喜 欢`），标签 = 原答案（`我 喜 欢 </s>`）；
- 损失 = 所有位置预测的交叉熵平均：$\mathcal{L} = -\frac{1}{T}\sum_t \log P(y_t \mid y_{<t})$；
- 因果掩码保证并行计算等价于逐位生成；
- 原论文细节：Adam + 4000 步 warmup、label smoothing 0.1、dropout 0.1。

### 推理：自回归生成

生成一个 token → 拼回输入 → 再生成下一个，直到 `</s>` 或长度上限。解码策略：greedy（每步取最大）、beam search、top-k / top-p 采样（开放生成更常用）。由于每步都要对**全部历史**算注意力，工程上用 **KV Cache** 缓存历史各层的 K、V，使每步只需计算最新一个位置——这是推理加速的第一杠杆（进一步还有 MQA/GQA，见第 12 节）。

---

## 9. 端到端张量形状流水账

以 base 配置（d=512）、batch=B、句长=L 为例：

| # | 阶段 | 运算 | 输出形状 |
|---|---|---|---|
| 1 | 分词 | token ids | (B, L) |
| 2 | 嵌入 × √d | 查表 | (B, L, 512) |
| 3 | ＋ 位置编码 | 逐元素加 | (B, L, 512) |
| 4 | Q/K/V 投影（每头） | Linear d→64 | 各 (B, 8, L, 64) |
| 5 | 打分 | QKᵀ/√64 | (B, 8, L, L) |
| 6 | Softmax × V | 加权 | (B, 8, L, 64) |
| 7 | Concat ＋ Wᴼ | Linear 512→512 | (B, L, 512) |
| 8 | Add & Norm | 残差+LN | (B, L, 512) |
| 9 | FFN | 512→2048→512 | (B, L, 512) |
| 10 | Add & Norm | 残差+LN | (B, L, 512) |
| 11 | ×N 层堆叠 | — | (B, L, 512) |
| 12 | Linear → V ＋ Softmax | 输出头 | (B, L, 37000) |

记忆口诀：**进模型 (B,L)，进层 (B,L,d)，中间注意力多一维头 (B,h,L,dk)，出层不变 (B,L,d)，出模型 (B,L,V)**。

---

## 10. 复杂度对比：为什么赢的是注意力

| 模型 | 每层计算量 | 顺序操作数 | 最大依赖路径长度 |
|---|---|---|---|
| **自注意力** | O(n²·d) | **O(1)** | **O(1)** |
| 循环 RNN | O(n·d²) | O(n) | O(n) |
| 卷积 CNN | O(k·n·d²) | O(1) | O(log_k n) |

（n=序列长，d=维度，k=卷积窗宽，源自论文 Table 1）

- **顺序操作 O(1)**：整句并行，GPU 吃满——RNN 的 O(n) 串行是训练效率的天花板；
- **路径长度 O(1)**：任意两 token 一步直达，长程依赖不衰减——LSTM 的 O(n) 路径是"遗忘"的根源；
- 代价是 **O(n²)**：n 大时二次方爆炸（这正是长序列优化的主战场；而对常见句长 n=512、d=512，n²d 与 nd² 同量级，并不吃亏）。

---

## 11. 超参数速查

| 配置 | N 层数 | d_model | d_ff | h 头数 | d_k | 参数量 |
|---|---|---|---|---|---|---|
| Transformer **base** | 6 | 512 | 2048 | 8 | 64 | 65M |
| Transformer **big** | 6 | 1024 | 4096 | 16 | 64 | 213M |
| GPT-2 small | 12 | 768 | 3072 | 12 | 64 | 124M |
| LLaMA-7B | 32 | 4096 | 11008 | 32 | 128 | 6.7B |

通用设计规律：**d_model 治业务维度，d_ff ≈ 4d，h × d_k = d，d_k 保持 64~128**。层数与宽度按算力伸缩，结构骨架 8 年未变。

---

## 12. 从 2017 到今天：现代 LLM 改了什么

原始架构按使用方式分裂为三大范式：

| 范式 | 代表 | 结构 | 适用 |
|---|---|---|---|
| Encoder-only | BERT | 只要编码器（双向） | 理解类：分类、检索、匹配 |
| **Decoder-only** | GPT / LLaMA / Qwen | 只要解码器（因果） | 生成类：对话、写作、代码 |
| Encoder–Decoder | T5 / BART | 完整结构 | 翻译、摘要等 seq2seq |

Decoder-only 成为大模型主流（训练目标更简单：永远预测下一个 token，数据利用率高、scaling 特性好）。

模块层面的现代改造清单（结构图不变，零件升级）：

1. **Post-LN → Pre-LN / RMSNorm**：深层训练稳定性；
2. **绝对正弦 PE → RoPE**：旋转位置编码，相对位置建模 + 更好外推；
3. **ReLU → SwiGLU**：FFN 激活升级，同参数量下更优；
4. **MHA → GQA/MQA**：多个 Q 头共享一组 KV 头，KV Cache 显存大幅下降，推理吞吐提升（LLaMA-2 70B 起标配）；
5. **去掉 bias、更宽的 d_ff、RoPE 缓存**等工程微调；
6. **FlashAttention**：不改变数学，重排注意力计算以减少显存读写，O(L²) 量级不变但常数大幅优化。

> 结论：**今天的大模型 = 原始 Transformer 的直接后代**。学会原版，就掌握了理解一切变体的坐标系。

---

## 13. 与生成式推荐的连接（与本项目主题的衔接）

Transformer 进入推荐系统，核心映射是：**用户行为序列 = 句子，item = token**。

- **序列化理解**：SASRec 起就用自注意力替代 GRU 建模行为序列，双向/因果两种用法分别对应"理解当前兴趣"和"预测下一次交互"；
- **生成式推荐**：把 item 用语义 ID（RQ-VAE 码本，见 [Semantic_ID与RQ-VAE详解](../../Semantic_ID与RQ-VAE详解.md)）离散化后，推荐彻底变成"下一个 token 预测"——TIGER 用 encoder–decoder 做生成式检索，OneRec 系列做端到端生成式召回+排序，与 LLM 的 next-token 范式完全同构；
- **结构迁移**：工业界推荐骨干（HSTU、OneTrans、RankMixer 等，见 papers/ 下各论文解析目录）大多保留"注意力 + FFN + 残差 + 归一化"骨架，再针对推荐特点改造：超长行为序列（万级）要求把 O(L²) 打分改成采样/分桶/局部注意力，特征异构性要求把 token embedding 换成大规模稀疏特征嵌入；
- **一句话**：推荐里的 Transformer 和 LLM 里的 Transformer 是同一台机器，只是"词表"从语言换成了 item / 语义 ID，"语料"从文本换成了用户行为。

---

## 参考

1. Vaswani, A. et al. *Attention Is All You Need*. NeurIPS 2017.（arXiv:1706.03762）
2. Jay Alammar. *The Illustrated Transformer*. 2018.（经典图解）
3. Geva, M. et al. *Transformer Feed-Forward Layers Are Key-Value Memories*. EMNLP 2021.
4. Su, J. et al. *RoFormer: Enhanced Transformer with Rotary Position Embedding*. 2021.（arXiv:2104.09864）
5. Rajput, S. et al. *Recommender Systems with Generative Retrieval*（TIGER）. NeurIPS 2023.（[Tiger.2305.05065v3.pdf](../../Tiger.2305.05065v3.pdf)，位于项目根目录）
6. Zhai, J. et al. *Actions Speak Louder than Words*（HSTU）. ICML 2024.（[HSTU.2402.17152v3.pdf](../../HSTU.2402.17152v3.pdf)，位于项目根目录）
7. 项目根目录相关笔记：[生成式推荐系统讲解.md](../../生成式推荐系统讲解.md)、[Semantic_ID与RQ-VAE详解.md](../../Semantic_ID与RQ-VAE详解.md)
