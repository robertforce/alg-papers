# KVCache：自回归推理键值缓存的原理、正确性与边界

> 类型：技术概念解析（通用原理 + 论文事实 + 说明性示例）
> 相关概念：Decoder-only Transformer、多头自注意力、因果掩码、Prefill/Decode 两阶段、GQA/MQA/MLA、PagedAttention、KV 量化、生成式推荐

## 1. 一句话概括

KVCache（键值缓存）是 Transformer 自回归推理的标准加速技术：**把每个 token 在每一层注意力中算出的 Key、Value 存下来，生成后续 token 时直接复用，不再重算**。

需要先破除的一个误解是：KVCache 不是近似、不是有损压缩——缓存值与"每步全量重算"在数学上完全相等。它的正确性来自因果掩码保证的一个硬事实：**旧 token 的表示一旦算完，就永远不会再变**。谁会改变这个事实（双向注意力），KVCache 就在哪儿失效（见 §6.3、§7.4）。

## 2. 前置：decoder-only Transformer 的一层里发生了什么

生成式大模型（GPT/LLaMA/Qwen/DeepSeek 系）与生成式推荐序列模型普遍采用 decoder-only 结构（三大架构的对比见 [Transformer 三大架构详解](./Transformer三大架构详解.md)）：$L$ 个同构块堆叠，每块 = 多头自注意力 + FFN（现代形态见 [SwiGLU 门控前馈网络详解](./SwiGLU门控前馈网络详解.md)），配合残差与归一化（位置取舍见 [PreNorm 与 PostNorm 归一化位置详解](./PreNorm与PostNorm归一化位置详解.md)）。省略 Norm 与维度细节，一层可写为：

$$
h' = h + \operatorname{MHA}(h),\qquad h'' = h' + \operatorname{FFN}(h')
$$

注意力内部，位置 $t$ 的 token（隐状态 $h_t$，第 $l$ 层）先做三个投影：

$$
q_t = W_Q^{(l)} h_t^{(l-1)},\qquad
k_t = W_K^{(l)} h_t^{(l-1)},\qquad
v_t = W_V^{(l)} h_t^{(l-1)}
$$

然后 $q_t$ 对**全部可见位置**（因果掩码下 $j \le t$）的 $k_j, v_j$ 做加权读取：

$$
o_t^{(l)} = \sum_{j \le t} \operatorname{softmax}_j\!\Big(\frac{q_t^\top k_j}{\sqrt{d_h}}\Big)\, v_j
$$

### 2.1 每个中间量"被谁消费"：缓存对象为什么恰是 K/V

给一层里的每个中间量标注生命周期（通用原理）：

| 中间量 | 谁会读它 | 读几次 |
|---|---|---|
| $q_t$ | 只有第 $t$ 步自己的注意力 | **1 次，用完即弃** |
| $k_t,\ v_t$ | 第 $t$ 步，以及未来每一步 $t{+}1, t{+}2, \dots$ 的注意力 | **随生成长度无限次** |
| 注意力输出 $o_t$ | 只进入 token $t$ 自己的残差流 | 1 次 |
| FFN 输出 | 只改写 token $t$ 自己的表示（逐位置算子，见 §7.3） | 1 次 |
| 各层最终隐状态 $h_t^{(l)}$ | 用于产出下一层的 $k_t^{(l+1)}, v_t^{(l+1)}$，之后不再被需要 | 有限次 |

规律：**未来会反复读取的只有每层的 $K$ 和 $V$**——注意力的机制就是"未来的 $q$ 来查历史的 $K/V$"，而不是反过来。所以缓存对象选 $K/V$，既充分又（几乎）最小（§6.2 论证"最小"）。

### 2.2 FFN 在 Transformer 中的作用

块里的另一个子层 FFN（前馈网络）与注意力职责正交。原始形态是**逐位置**的两层 MLP：

$$
\operatorname{FFN}(h) = W_2\,\sigma(W_1 h + b_1) + b_2
$$

原始 Transformer 用 ReLU、隐层 $4d$；现代 LLM 普遍换成 SwiGLU 门控形态（见 [SwiGLU 门控前馈网络详解](./SwiGLU门控前馈网络详解.md)）；MoE 把单个 FFN 换成一组路由专家（见 [MoE 混合专家模型详解](./MoE混合专家模型详解.md)），但"逐位置加工"的角色不变。

它的作用可以概括为三条：

**① 跨位置通信 vs 逐位置计算（分工视角）。** 注意力负责 token 之间的通信：对各个位置的 value 做线性加权汇聚；FFN 负责每个 token 自己的加工：独立地过同一个非线性 MLP，且先升维再降维（$d \to 4d \to d$），在高维空间完成变换。注意力的 token 间混合是线性的（softmax 只决定权重），每层的逐位置非线性容量几乎全部由 FFN 提供——去掉 FFN 的纯注意力堆叠，表达力会大幅退化。

**② 参数化知识的载体（论文事实）。** FFN 占 Transformer 参数约 $2/3$（逐层算术：FFN $8d^2$ vs 注意力 $4d^2$）。Geva et al. (2021) 指出 FFN 本身就是一层 key-value 记忆：第一层 $W_1$ 的每行像"检测输入模式的 key"，第二层 $W_2$ 的每列像"取出对应记忆的 value"；ROME 的模型编辑实验（Meng et al., 2022）进一步把事实知识定位在 MLP 权重里。一句话：**注意力决定"这次输入里有什么"，FFN 决定"模型知道什么"**。

**③ 与 KVCache 的三点勾连**（放进本文档的原因）：

- **逐位置 ⇒ 缓存安全**：FFN 不读任何其他 token，永远不可能成为"新 token 影响旧 token"的通道——§7 论证"FFN 不会改写上层缓存"的算子层面依据就在这里；
- **参数大头 ⇒ 浪费大头**：无 KVCache 时被反复重算的主要是 FFN（§3）；有缓存后，decode 阶段 FFN 每步只算 1 个 token；
- **知识在权重，上下文在缓存**：FFN 承载的知识推理期冻结、与具体输入无关，所以永远不需要进 KVCache；缓存里存的 K/V 恰是"这一条上下文独有的信息"。一静一动，正好互补。

## 3. 没有 KVCache 时，浪费在哪

自回归生成第 $t$ 个 token 时，朴素做法是把序列 $x_1,\dots,x_t$ 整体过一遍全部 $L$ 层。但推理时权重是冻结的：旧 token 的输入没变、权重没变，其全部中间量与上一步**逐位相同**——第 $t$ 步对 $x_1..x_{t-1}$ 的所有计算都是纯重复（通用原理）。

计费视角（说明性示例）：单 token 前向约 $2P$ FLOPs（$P$ 为参数量）。

- 无缓存：第 $t$ 步要对 $t$ 个 token 做前向，$\approx 2Pt$ FLOPs；生成 $T$ 个 token 总量 $\approx PT^2$；
- 有缓存：每步只算 1 个新 token（外加读取历史 K/V 的注意力开销），总量 $\approx PT$；
- 比例约 $T$ 倍。7B 模型生成 1024 个 token：无缓存约 $10^{16}$ FLOPs 量级，有缓存约 $10^{13}$，**差三个数量级**。

FFN 是大头：Transformer 参数约 $2/3$ 在 FFN 中，无缓存时被反复重算的正是这些"算完即扔、永不改变"的结果。

## 4. KVCache 的工作流程：Prefill 与 Decode 两阶段

现代推理系统把一次生成请求分成两阶段（术语由 Pope et al., 2022 的推理系统分析推广）：

**Prefill（预填充）**：prompt 的 $P$ 个 token 一次性**并行**前向（训练同款矩阵乘效率），逐层把每个位置每颗 KV 头的 $k_i^{(l)}, v_i^{(l)}$ 写入缓存，取最后位置的隐状态出第一个新 token。

**Decode（解码）**：此后每步只处理 1 个新 token：算它自己的 $q_t, k_t, v_t$，把 $k_t, v_t$ 追加进缓存，$q_t$ 对 $[\text{缓存}; k_t]$ 做注意力；FFN 也只作用在这一个 token 上。循环直到终止符。

概念伪代码（省略 Norm、残差与多头拆分细节）：

```python
# prefill：prompt 并行前向，写入全部历史 K/V
h = embed(prompt)                              # [B, P, d]
for layer in layers:
    k, v = layer.kv_proj(h)                    # [B, H_kv, P, d_head]
    cache[layer].append(k, v)                  # 写入后只读
    h = layer.forward(h, cache[layer])
token = sample(lm_head(h[:, -1]))

# decode：每步只算 1 个新 token
while not done:
    h = embed(token)                           # [B, 1, d]
    for layer in layers:
        cache[layer].append(layer.kv_proj(h))  # 追加新 token 的 K/V
        h = layer.attn(layer.q_proj(h), cache[layer])
        h = h + layer.ffn(h)                   # FFN 只作用在当前 token 上
    token = sample(lm_head(h))
```

### 4.1 缓存有多大：显存账

每条序列的 KVCache 容量（fp16/bf16 每元素 2 字节）：

$$
\text{KVCache} = 2 \times L \times H_{kv} \times T \times d_{head} \times 2\ \text{字节}
$$

（$L$ 层数、$H_{kv}$ KV 头数、$T$ 序列长度、$d_{head}$ 头维度。）

数值例子（说明性示例，配置为论文事实：LLaMA 系公开配置）：

| 模型 | 配置 | 每 token KVCache | 4K/8K 上下文单序列 |
|---|---|---|---|
| Llama-2-7B（MHA，32 层 × 32 KV 头 × 128） | fp16 | 512 KiB | 4K 上下文 ≈ 2 GiB |
| Llama-3-70B（GQA，80 层 × 8 KV 头 × 128） | fp16 | 320 KiB | 8K 上下文 ≈ 2.5 GiB |
| 假想 70B 若用全 MHA（80 层 × 64 KV 头 × 128） | fp16 | ≈ 2.5 MiB | 8K 上下文 ≈ 20 GiB |

最后一行解释了 [GQA 分组查询注意力详解](./GQA分组查询注意力详解.md) 的动机：KV 头从 64 压到 8，缓存与读取量同比例缩小 8 倍。

### 4.2 Decode 的真正瓶颈：读 K/V 的带宽

生成一个新 token 的计算量是常数（$\approx 2P$ FLOPs），但注意力要把**整份历史 K/V 从显存读一遍**。单卡算力（数百 TFLOPs）远高于显存带宽（TB/s 量级），因此 decode 是**访存受限**（memory-bound）的——K/V 读取量直接决定解码吞吐（Pope et al., 2022；Shazeer, 2019）。这正是 GQA/MQA、MLA（DeepSeek 的低秩 KV 压缩）、KV 量化、缓存分页管理等优化全部"盯着 KVCache"做文章的原因（谱系见 §6.4）。

## 5. 为什么可行：正确性的三条根源

KVCache 用存储换计算，换来的必须是"一模一样"的注意力输出。它成立依赖三个前提，缺一不可（通用原理）：

1. **权重冻结**。推理时 $W_Q, W_K, W_V$ 等全部参数不变；若是训练（权重在变），旧 K/V 立即作废。
2. **因果可见性**。位置 $i$ 的任何计算都看不到 $j > i$ 的 token——新 token 只出现在所有旧位置的"盲区"里，无法反向影响历史。
3. **K/V 是旧 token 隐状态的确定函数**。$k_i^{(l)} = W_K^{(l)} h_i^{(l-1)}$，输入不变、权重不变，则输出不变——缓存的就是将来会被算出的那个值本身。

第 2、3 条可以写成一个小证明（通用原理）：

> **命题**：因果掩码下，位置 $i$ 在第 $l$ 层的隐状态 $h_i^{(l)}$（以及 $k_i^{(l)}, v_i^{(l)}$）只依赖 $x_1,\dots,x_i$。
>
> 归纳。$l=0$：$h_i^{(0)} = \operatorname{Emb}(x_i)$，只依赖 $x_i$。设对 $l-1$ 成立，则 $k_i^{(l)}, v_i^{(l)}$ 是 $h_i^{(l-1)}$ 的线性函数，只依赖 $x_{\le i}$；注意力输出 $o_i^{(l)} = \sum_{j\le i}\alpha_{ij} v_j^{(l)}$——掩码把 $j>i$ 的权重置为 0，求和只涉及 $j \le i$ 的位置，由归纳假设仍只依赖 $x_{\le i}$；FFN 是逐位置算子，不引入跨位置依赖。故 $h_i^{(l)}$ 只依赖 $x_{\le i}$。∎
>
> **推论**：固定前缀 $x_{1..t}$ 后，所有 $i \le t$、所有层的 $k_i^{(l)}, v_i^{(l)}$ 都是与"接下来生成什么"无关的**常量**。缓存它们并复用，得到的注意力输出与全量重算逐位一致。

补充两点边界说明：

- 这里的"不变"是数学意义上的精确等价。工程上由于浮点归约顺序不同（分块 softmax、kernel 融合，见 [FlashAttention 高效注意力计算详解](./FlashAttention高效注意力计算详解.md)），缓存路径与全量重算可能有 bit 级微差，属数值噪声而非正确性问题。
- "可行"还有效率含义：缓存量随序列**线性**增长，换掉的是随序列**平方**增长的重算；长上下文下这笔交换的收益持续放大（但线性增长的显存正是 §6.4 一系列优化的对象）。

## 6. 每一层的 KV 都可以 cache 吗？

### 6.1 可以，而且必须每层各存一份

$L$ 层注意力各自拥有独立的 $W_K^{(l)}, W_V^{(l)}$，各自的 K/V 从各自的输入（上一层输出）算出——$l$ 与 $l{+}1$ 层的 K/V 是**两份独立张量，不是同一数据的两个版本**，既不能互相替代，也不能只存某一层。所以完整缓存就是 $L$ 份，如 §4.1 的显存公式所示，它是长上下文推理显存的最大占用项之一。

### 6.2 只缓存 K/V 恰好是"最小充分集"

生成新 token 时，旧 token 需要被读取的只有每层的 K/V；其余一概不用（也不应）保存：

- **Q 不缓存**：$q_t$ 只服务第 $t$ 步，未来 token 用的是自己的 $q$，历史 $q$ 永远不会被再查询（注意力是"未来的 q 查历史的 K/V"，方向单一）；
- **FFN 输出、注意力输出、残差、Norm 中间量不缓存**：它们只影响"本 token 更上层的 K/V"，而更上层 K/V 在该 token 路过该层时已经算好入缓存；
- **embedding 与 lm_head 输出不缓存**。

换句话说：一旦每层的 K/V 都在缓存里，旧 token 的其他一切中间量都成了死数据。这是"最小充分"的含义。

### 6.3 边界：什么样的结构不能这样缓存

KVCache 的成立条件是 §5 的因果可见性。反例即失效场景：

- **双向注意力（encoder-only，如 BERT）**：每个位置可见全部位置，新增一个 token 会改变**所有**旧 token 的注意力输出和隐状态，进而改变它们每一层的 K/V——旧缓存全部作废。这就是 encoder 类模型不做增量 KVCache 的原因：要么输入固定一次性算完，要么整条序列重算。
- **训练/微调**：权重在更新，缓存前提 1 不成立。
- 交叉注意力（encoder-decoder）的 $K,V$ 来自编码器输出：它们也缓存，但只算一次、全程复用（见 [Transformer 三大架构详解](./Transformer三大架构详解.md) §2.3）。

### 6.4 "让缓存变小"的工程谱系（论文事实）

既然每层都必须存、总量线性涨，工程优化的方向就是压低 $H_{kv}$、$d_{head}$、精度或保留长度：

| 方法 | 思路 | 缓存/读取降幅 | 出处 |
|---|---|---|---|
| MQA | 所有 Q 头共享 1 套 K/V | $H_{kv}$ 降为 1，质量略降 | Shazeer, 2019 |
| GQA | 分组共享 K/V（见 [GQA 详解](./GQA分组查询注意力详解.md)） | 与组数成反比（如 64→8 头省 8×） | Ainslie et al., 2023 |
| MLA | K/V 联合低秩压缩，缓存潜向量 | 显著低于 MHA，需位置吸收技巧 | DeepSeek-V2, 2024 |
| 滑窗注意力 | 只保留最近窗口的 K/V | 上限从 $T$ 变为窗口长 $w$ | Longformer/Mistral, 2020/2023 |
| KV 量化 | 缓存放 fp8/int4 | 字节数 2–4× | KIVI, 2024 等 |
| 缓存驱逐 | 按注意力分数淘汰低价值 token | 牺牲少量质量换容量 | H2O, 2023 |
| PagedAttention | 分页管理缓存，消除显存碎片 | 提升并发吞吐（不减小单序列量） | vLLM, SOSP 2023 |
| Prefix caching | 多请求共享相同前缀的缓存 | 公共前缀只算一次 | 各推理引擎标配 |

## 7. 关键疑问：过了 FFN，再上一层的 KV 不会变吗？

这是理解 KVCache 的核心关卡。答案：**不会变，而且"变了才需要重算"的那个机制在因果模型里根本不存在**。把疑问拆成三个隐含的误解逐一澄清：

### 7.1 误解一："FFN 在注意力后面，它的结果要回填进注意力缓存"

实际的数据流是单向链：

$$
h^{(l-1)} \xrightarrow{W_K^{(l)}, W_V^{(l)}} k^{(l)}, v^{(l)} \quad\text{（此处入缓存，此后只读）}
$$

$$
h^{(l-1)} \xrightarrow{\ \operatorname{MHA}\ } \xrightarrow{\ \operatorname{FFN}\ } h^{(l)} \xrightarrow{W_K^{(l+1)}, W_V^{(l+1)}} k^{(l+1)}, v^{(l+1)}
$$

第 $l$ 层的 K/V 是**第 $l{-}1$ 层输出**的函数，FFN 根本不在它的来路上——FFN 输出进入的是第 $l{+}1$ 层，产出的是第 $l{+}1$ 层的 K/V。它不是"对第 $l$ 层缓存的更新"，而是"下一层缓存的原料"。

### 7.2 误解二："上一层（$l{+}1$）的 K/V 由 FFN 输出算出，FFN 输出以后会变，所以上层 K/V 要等着重算"

每个 token 对整个模型**只做一次前向**：prompt token 在 prefill 一次性穿过全部 $L$ 层，新 token 在它自己的 decode 步穿过全部 $L$ 层。token $i$ 路过第 $l{+}1$ 层的那一刻，它的输入里**已经包含**它自己的 FFN 输出，该层 K/V 当场算好写入缓存。此后这个 token 不再前向，权重冻结、没有任何算子会回头改写历史表示——"FFN 输出以后变了"这件事不会发生。

### 7.3 误解三："新 token 加入后，旧 token 的表示会不会被更新"

旧 token 表示被更新的唯一通道，是旧 token 的注意力"看到"新 token。因果掩码把这条通道封死了：位置 $i$ 的注意力求和中 $j > i$ 的权重恒为 0（§5 命题）。另外 FFN 是**逐位置**算子（§2.2）：token $i$ 的 FFN 输出只由 token $i$ 自己的隐状态决定，既不读别的 token，更不可能改写别的 token。所以新 token 的加入对旧 token 而言是"完全不可见事件"。

**write-once 视角**：把（层 $l$，位置 $i$）的 K/V 看作表格的一个 cell。生成过程沿"位置"一行行推进，每个 cell 只在 token 第一次路过该层时被写入一次，此后只读：

```text
             第 1 层         第 2 层         第 3 层
token x1   [K,V] 已写入    [K,V] 已写入    [K,V] 已写入      ← 冻结，只读
token x2   [K,V] 已写入    [K,V] 已写入    [K,V] 已写入      ← 冻结，只读
token x3   [K,V] 已写入    [K,V] 已写入    [K,V] 本步写入    ← 当前 decode 步
token x4   （尚未存在）    （尚未存在）    （尚未存在）       ← 下一步才追加
```

生成 $x_3$ 时：$x_1, x_2$ 的全部 K/V 只读复用；$x_3$ 自己从第 1 层算到第 3 层，逐层写入自己的 K/V。**没有任何已写入的 cell 会被第二次修改**——这是 KVCache 的全部秘密。

一个有用的推论：decode 阶段旧 token **永远不需要再过 FFN**。无缓存推理的巨额浪费（§3）主要就是反复重算这些"结果恒定、再也算不着"的 FFN。

### 7.4 什么情况下"会变"：反例帮理解

若把掩码换成双向（encoder-only），新增 token 会进入旧 token 的注意力视野，旧 token 的隐状态、每层 K/V 全部要重算——KVCache 立即失效（§6.3）。反过来看就更清楚：KVCache 的正确性不来自"层与层之间商量好了"，而来自**计算图的单向性**——生成第 $t$ 个 token 只是在计算图上追加新的一列节点，旧列一个依赖边都不会变，于是旧列的全部中间量天然是冻结的成品，K/V 只是其中恰好被未来需要的部分。

## 8. 在生成式推荐里的位置

生成式推荐（把用户行为序列当 token 流建模的路线，如 HSTU；本仓库的 OneTrans 系列解读见 `../onetrans-2510.26104v3/article/draft.md`）在推理形态上与 decoder 生成同构时，KVCache 的结论原样适用：

- **用户历史即前缀**：行为序列单向建模（看历史 → 预测下一个行为/对候选打分）满足因果可见性，同一用户历史的全部 K/V 可缓存复用——多次刷新请求、一次请求内的多个候选打分，都共享这份缓存；
- **多任务/多候选读同一份历史**：这正是 OneTrans-V2 采用 [GQA](./GQA分组查询注意力详解.md) 的动机——多个任务的 $q$ 反复查同一份用户历史 K/V，缓存读取量是共享瓶颈；
- **长历史 = 长上下文**：数千行为的历史序列让 §4.1 的显存与带宽账同样成立，滑窗/量化/驱逐等优化在此场景同样必要；
- **边界**：若候选/物品侧用双向编码器（各候选独立编码再拼接），那部分不适用增量 KVCache，与 §6.3 同理。

## 9. 适用条件与注意事项

- **仅推理、仅冻结权重**：训练、继续预训练、LoRA 更新生效瞬间，旧缓存作废；
- **仅因果/前缀可见结构**：双向注意力不适用（§6.3）；
- **缓存与位置绑定**：以 RoPE 为例，$K$ 在入缓存前已作用旋转位置编码（$q\cdot k$ 内积需要相对位置），所以缓存条目隐含"绝对位置"信息；做前缀复用、上下文外推（PI/YaRN 类）时必须保证位置对齐，否则同一份 K/V 会被"贴错位置"；
- **容量与并发的平衡**：显存公式（§4.1）是所有长上下文服务的第一约束，实际系统在 GQA/MLA、量化、滑窗、驱逐、分页之间组合取舍（§6.4）；
- **精确性**：缓存复用是精确等价（§5.3），浮点 bit 级微差不影响结论；
- **prefill 也吃算力**：首 token 延迟由 prompt 长度决定的并行前向构成，KVCache 只消除 decode 中的重复计算，不消除 prefill 本身。

## 参考

- Vaswani, A., et al. *Attention Is All You Need*. NeurIPS 2017.（decoder 自回归与因果掩码，KVCache 的结构前提）
- Geva, M., Schuster, R., Berant, J., Levy, O. *Transformer Feed-Forward Layers Are Key-Value Memories*. EMNLP 2021.（FFN = 逐位置 key-value 记忆层）
- Meng, K., Bau, D., Andonian, A., Belinkov, Y. *Locating and Editing Factual Associations in GPT*（ROME）. NeurIPS 2022.（事实知识存储于 MLP 权重的因果证据）
- Shazeer, N. *Fast Transformer Decoding: One Write-Head is All You Need*（MQA）. arXiv:1911.02150, 2019.（decode 访存受限分析与 KV 头压缩）
- Pope, R., et al. *Efficiently Scaling Transformer Inference*. MLSys 2023.（prefill/decode 两阶段、访存受限的系统分析）
- Dao, T., et al. *FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness*. NeurIPS 2022.
- Kwon, W., et al. *Efficient Memory Management for Large Language Model Serving with PagedAttention*. SOSP 2023.（vLLM）
- Ainslie, J., et al. *GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints*. EMNLP 2023.
- Li, J., et al. (DeepSeek-AI). *DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language Model*. arXiv:2405.04434, 2024.（MLA 低秩 KV 压缩）
- Beltagy, I., Peters, M., Cohan, A. *Longformer: The Long-Document Transformer*. arXiv:2004.05150, 2020.（滑窗注意力）
- Jiang, A., et al. *Mistral 7B*. arXiv:2310.06825, 2023.（滑窗注意力工程化）
- Zhang, Z., et al. *H2O: Heavy-Hitter Oracle for Efficient Generative Inference of Large Language Models*. NeurIPS 2023.（KV 驱逐）
- Liu, Y., et al. *KIVI: A Tuning-Free Asymmetric 2bit Quantization for KV Cache*. ICML 2024.（KV 量化）
- Katharopoulos, A., et al. *Transformers are RNNs: Fast Autoregressive Transformers with Linear Attention*. ICML 2020.（用固定大小状态替代线性增长缓存的另一路线）
- Touvron, H., et al. *Llama 2: Open Foundation and Fine-Tuned Chat Models*. arXiv:2307.09288, 2023；Grattafiori, A., et al. *The Llama 3 Herd of Models*. arXiv:2407.21783, 2024.（本文显存例子用的层数/头数配置）
- Pai, R., et al. *Actions Speak Louder than Words: Trillion-Parameter Sequential Transducers for Generative Recommendations*（HSTU）. ICML 2024.（生成式推荐的序列建模范式）

## 总结

**KVCache = 把每个 token 在每层注意力里的 K/V 算一次、存起来、永久只读复用。** 它之所以可行，是因为因果掩码让旧 token 的全部中间量成为"一次性成品"：权重冻结、旧位置看不见新 token、K/V 是旧隐状态的确定函数——三者合起来保证缓存值与全量重算精确相等。每一层的 K/V 都必须各存一份（$L$ 层互不可替代），而 Q、FFN 输出等其他中间量恰好不用存，K/V 是"最小充分"缓存集。**FFN 与注意力分工正交**：注意力做跨位置通信，FFN 做逐位置计算并承载参数化知识（"模型知道什么"在权重、"这次输入里有什么"在缓存）——这也是缓存里只放 K/V 的深层原因。"过了 FFN 上层 K/V 会不会变"的疑虑源于把不同层的 K/V 误当作同一数据的新旧版本——实际上每层 K/V 是独立张量、在 token 路过该层的当场一次写入，FFN 单向地"喂养"下一层而不是"改写"上一层，且 FFN 逐位置、因果掩码封死新对旧的任何影响，因此已写入的缓存 cell 永不修改。代价是显存随上下文线性增长、decode 受访存限制——这正是 MQA/GQA/MLA、滑窗、量化、驱逐、PagedAttention、prefix caching 整个工程谱系的存在理由；在生成式推荐里，同一套结论原样落在"用户行为历史"这份前缀缓存上。
