# Einsum：爱因斯坦求和约定的概念、原理与计算过程

Einsum（**Einstein summation，爱因斯坦求和约定**）是描述张量运算的一种记号体系：

> **用一条下标字符串声明一个张量运算：哪些轴配对相乘、沿哪些轴收缩求和、哪些轴原样保留——字符串写出来的是 shape 关系，底层执行的只有乘法和加法。**

它源于物理学中的爱因斯坦求和约定，在 NumPy、PyTorch、TensorFlow 中都有同名实现（`np.einsum` / `torch.einsum` / `tf.einsum`）。一旦掌握，可以更快地写出简洁、高效、自带 shape 文档的张量代码。Transformer 的论文公式和参考实现（包括本文配套的 [GQA分组查询注意力详解](GQA分组查询注意力详解.md)、[FlashAttention高效注意力计算详解](FlashAttention高效注意力计算详解.md)、[Transformer三大架构详解](Transformer三大架构详解.md) 中涉及的注意力变体）大量使用 einsum / einops 记号，因此它算是读懂这类代码的"门槛级"基础知识。

本文主体内容整理自 Rogerspy 的博客[《深入理解 einsum：实现多头注意力机制》](https://rogerspy.github.io/2021/09/12/einsum-mhsa/)（2021-09-12，最后更新 2022-01-12），并在此基础上补充了语法规则详解、逐轴读法、可复现的数值算例、一处原文勘误和工程使用边界。

## 1. 从矩阵乘法说起

一切从最熟悉的矩阵乘法开始。设有两个矩阵：

$$
A=\begin{bmatrix}1&2&3\\4&5&6\end{bmatrix},
\qquad
B=\begin{bmatrix}7&8\\9&10\\11&12\end{bmatrix}
$$

求 $C=AB$ 的过程，就是"行乘列再求和"，分四步：

```text
第一步：A 第 1 行 × B 第 1 列   C[0][0] = 1×7 + 2×9  + 3×11 = 58
第二步：A 第 1 行 × B 第 2 列   C[0][1] = 1×8 + 2×10 + 3×12 = 64
第三步：A 第 2 行 × B 第 1 列   C[1][0] = 4×7 + 5×9  + 6×11 = 139
第四步：A 第 2 行 × B 第 2 列   C[1][1] = 4×8 + 5×10 + 6×12 = 154
```

结果：

$$
C=\begin{bmatrix}58&64\\139&154\end{bmatrix}
$$

把这个过程抽象一下，矩阵乘法只做两件事：

1. **配对相乘**：$A$ 的列下标和 $B$ 的行下标是同一个东西（都是"中间维"），所以每个元素对沿这个维配对；
2. **遍历求和**：把配对的乘积沿这个中间维全部加起来。

einsum 做的事情，就是把"哪些下标配对、沿哪些下标求和、剩下哪些下标"直接写进一个字符串里。

## 2. Einstein Notation：省略求和号的数学写法

爱因斯坦标记法（Einstein summation convention）的基本内容是：

> 当两个变量具有相同的角标（下标）时，则遍历求和。在此情况下，求和号 $\sum$ 可以省略。

几个递进的例子：

**向量点积**，$a,b\in\mathbb{R}^{I}$：

$$
c=\sum_{i}a_i b_i = a_i b_i
$$

**矩阵乘法**，$A\in\mathbb{R}^{I\times K}$，$B\in\mathbb{R}^{K\times J}$：下标 $k$ 在两侧都出现，对它求和，省略 $\sum$：

$$
c_{ij}=\sum_{k}A_{ik}B_{kj}=A_{ik}B_{kj}
$$

**深度学习中的批量投影**：一个 batch 包含 $N$ 个样本，最大长度 $T$，词向量维度 $K$，即张量 $T\in\mathbb{R}^{N\times T\times K}$。想把它投影到 $Q$ 维，定义 $W\in\mathbb{R}^{K\times Q}$：

$$
C_{ntq}=\sum_{k}T_{ntk}W_{kq}=T_{ntk}W_{kq}
$$

**图像处理中的 4 维张量**：batch 里有 $N$ 张图片，每张高 $T$、宽 $K$、颜色通道 $M$，即 $T\in\mathbb{R}^{N\times T\times K\times M}$。如果想同时做三件事——把 $K$ 投影成 $Q$ 维、对 $T$ 求和、把 $M$ 和 $N$ 转置——一条式子就能写清楚：

$$
C_{mqn}=\sum_{t}\sum_{k}T_{ntkm}W_{kq}=T_{ntkm}W_{kq}
$$

注意其中 $n$ 和 $m$ 在输入里的顺序（$n$ 在前）与输出里的顺序（$m$ 在前）相反，这就顺便完成了转置。

**一个关键认识**：爱因斯坦标记法是一种**书写约定**，目的是把复杂公式写简洁。它本身不是某种运算符——具体怎么算，还是要回归到各种算子上。`einsum` 就是把这套约定变成可执行算子的框架接口。

## 3. einsum：把约定变成可执行的算子

三大框架的接口完全一致，都是 `einsum(equation, operands)`：

- NumPy：`np.einsum`
- PyTorch：`torch.einsum`
- TensorFlow：`tf.einsum`

- `equation`：字符串，爱因斯坦求和标记法的机器可读版本；
- `operands`：一列待运算的张量。

`equation` 的结构是 **"输入下标组 `->` 输出下标"**。例如：

```python
np.einsum('ij,jk->ik', A, B)
```

把 `'ij,jk->ik'` 拆成三段来读：

```text
ij    ,   jk    ->   ik
A 的下标   B 的下标    输出的下标
```

- `ij`：$A$ 的第 $i$ 维和第 $j$ 维；
- `jk`：$B$ 的第 $j$ 维和第 $k$ 维；
- `ik`：输出张量的第 $i$ 维和第 $k$ 维。

字母 $i,j,k$ 可以任选，但**同一个字母必须始终指同一个轴、同一个尺寸**——einsum 实际上是直接操作张量的维度（角标）。上例中 $j$ 同时出现在 $A$ 和 $B$ 中却不在输出里，含义就是：沿 $j$ 配对相乘再求和。这恰好就是矩阵乘法 $AB$。

### 3.1 三条核心规则（详解）

任意一条 equation 都可以按下面三条规则机械地解读：

1. **跨操作数重复的下标 → 收缩**。某字母出现在两个（或多个）输入里、且不在输出里，例如 `'ij,jk->ik'` 的 $j$：沿该轴做乘积求和，该维从输出中消失。
2. **出现在输出里的下标 → 保留**。例如 $i$ 和 $k$：这两个轴原样出现在输出中，尺寸不变。
3. **只出现一次又不在输出里的下标 → 求和掉**。例如 `'ij->'` 的 $i,j$：整张表被加成一个标量。

补充两个进阶行为（工程事实）：

- **同一操作数内重复同一字母**表示取该张量自身的对角或特殊结构，如 `'ii->i'` 是取矩阵对角线，`'ijij->'` 是对两个维度同时收缩；
- **省略 `->` 和输出（隐式模式）**：输出下标自动取"只出现一次的字母"，并**按字母表顺序**排列，收缩照常发生。例如 `np.einsum('ba', A)` 等价于 `np.einsum('ij->ji', A)`（转置），`np.einsum('ij,jk', A, B)` 输出 `(i,k)`。隐式模式能省字，但显式写出 `->` 可读性更好，也更不容易读错。

此外，equation 开头可以用 `...`（Ellipsis）表示"若干广播维"：`np.einsum('...id,...jd->...ij', x, y)` 会把前面的若干个维度整体当作 batch 维广播，常用于多头注意力的实现。

### 3.2 读一条 equation 的固定套路

拿到 `'bhid,bhjd->bhij'` 这种式子，按固定套路读：

```text
① 配对：哪些字母跨操作数重复？        d 重复 → 沿 d 相乘
② 收缩：哪些重复字母不在输出里？      d 不在输出 → 沿 d 求和
③ 保留：输出里写了什么？              b h i j → 输出 shape = (b, h, i, j)
```

一句话总结：**乘在重复的字母上，和在消失的字母上，剩下的字母就是输出 shape。**

## 4. 十二个基本运算速查（原文 §3 全收录）

下面是原文给出的 12 个基本操作，全部配备公式、代码和实测输出（本文档用 NumPy 2.3.5 逐条复算过，与原文 PyTorch 输出一致；随机数据的例子只核对 shape 与语义）。

### 4.1 矩阵转置

$$
B_{ji}=A_{ij}
$$

```python
a = torch.arange(6).reshape(2, 3)
torch.einsum('ij->ji', [a])
# tensor([[0., 3.],
#         [1., 4.],
#         [2., 5.]])
```

读法：$i,j$ 都保留，但输出里顺序对调 → 转置。

### 4.2 全体求和

$$
b=\sum_{i}\sum_{j}A_{ij}
$$

```python
a = torch.arange(6).reshape(2, 3)
torch.einsum('ij->', [a])
# tensor(15.)
```

读法：$i,j$ 都消失 → 两个维度全加光，剩一个标量。

### 4.3 列求和（沿行方向压缩）

$$
b_{j}=\sum_{i}A_{ij}
$$

```python
a = torch.arange(6).reshape(2, 3)
torch.einsum('ij->j', [a])
# tensor([3., 5., 7.])
```

读法：$i$ 消失 → 对 $i$ 求和，每列加成一个数。

### 4.4 行求和（沿列方向压缩）

$$
b_{i}=\sum_{j}A_{ij}
$$

```python
a = torch.arange(6).reshape(2, 3)
torch.einsum('ij->i', [a])
# tensor([ 3., 12.])
```

读法：$j$ 消失 → 对 $j$ 求和，每行加成一个数。

### 4.5 矩阵–向量乘积

$$
c_{i}=\sum_{k}A_{ik}b_{k}
$$

```python
a = torch.arange(6).reshape(2, 3)
b = torch.arange(3)
torch.einsum('ik,k->i', [a, b])
# tensor([ 5., 14.])
```

读法：$k$ 跨两个操作数重复且消失 → 沿 $k$ 收缩；手算验证：$0{\times}0+1{\times}1+2{\times}2=5$，$3{\times}0+4{\times}1+5{\times}2=14$。

### 4.6 矩阵–矩阵乘积

$$
C_{ij}=\sum_{k}A_{ik}B_{kj}
$$

```python
a = torch.arange(6).reshape(2, 3)
b = torch.arange(15).reshape(3, 5)
torch.einsum('ik,kj->ij', [a, b])
# tensor([[ 25.,  28.,  31.,  34.,  37.],
#         [ 70.,  82.,  94., 106., 118.]])
```

读法：$k$ 收缩、$i,j$ 保留 → 标准矩阵乘法。手算验证：$0{\times}0+1{\times}5+2{\times}10=25$，$3{\times}3+4{\times}8+5{\times}13=106$。

### 4.7 向量点积

$$
c=\sum_{i}a_{i}b_{i}
$$

```python
a = torch.arange(3)
b = torch.arange(3, 6)
torch.einsum('i,i->', [a, b])
# tensor(14.)
```

读法：$i$ 收缩且输出为空 → 标量。$0{\times}3+1{\times}4+2{\times}5=14$。

### 4.8 Hadamard 积（逐元素乘）

$$
C_{ij}=A_{ij}B_{ij}
$$

```python
a = torch.arange(6).reshape(2, 3)
b = torch.arange(6, 12).reshape(2, 3)
torch.einsum('ij,ij->ij', [a, b])
# tensor([[  0.,   7.,  16.],
#         [ 27.,  40.,  55.]])
```

读法：$i,j$ 在两个操作数中都出现**且被保留** → 不收缩，只逐元素配对相乘。这是规则 1 的反例：重复不等于一定求和，**关键看它是否出现在输出里**。

### 4.9 外积

$$
C_{ij}=a_{i}b_{j}
$$

```python
a = torch.arange(3)
b = torch.arange(3, 7)
torch.einsum('i,j->ij', [a, b])
# tensor([[ 0.,  0.,  0.,  0.],
#         [ 3.,  4.,  5.,  6.],
#         [ 6.,  8., 10., 12.]])
```

读法：没有任何共享字母、$i,j$ 都保留 → 不做任何收缩，只把两个向量"展开相乘"，$3\times4$ 的所有组合。

### 4.10 Batch 矩阵乘积（⚠️ 原文勘误）

原文此节写的是：

$$
C_{ijl}=\sum_{k}A_{ijk}B_{jkl}
\qquad\text{对应代码}\quad
\texttt{torch.einsum('ijk, jkl->ijl', [a, b])}
$$

**这条 equation 是原文的笔误**，实际执行会直接报错：$j$ 作为收缩轴，在 $a$（`torch.randn(3,2,5)`）里尺寸是 2，在 $b$（`torch.randn(3,5,3)`）里是 3，尺寸不一致。实测 NumPy 2.3.5 抛出：

```text
ValueError: operands could not be broadcast together with remapped shapes
(3,2,5)->(3,2,newaxis,5) (3,5,3)->(3,newaxis,newaxis,3)
```

正确的 batch 矩阵乘积应是 $j$ 保留为 batch 维、只收缩 $k$：

$$
C_{ijl}=\sum_{k}A_{ijk}B_{ikl}
\qquad\texttt{torch.einsum('ijk,ikl->ijl', [a, b])}
$$

```python
a = torch.randn(3, 2, 5)
b = torch.randn(3, 5, 3)
torch.einsum('ijk,ikl->ijl', [a, b]).shape
# torch.Size([3, 2, 3])，与 torch.bmm(a, b) 逐元素一致（已实测）
```

这个勘误本身就是一个很好的教学案例：**einsum 会在运行时严格校验同名下标的尺寸一致**，写错下标不是"算出错误结果"，而是当场报错。

### 4.11 张量收缩

设有张量 $A\in\mathbb{R}^{I_1\times\cdots\times I_n}$ 和 $B\in\mathbb{R}^{J_1\times\cdots\times J_m}$，比如 $n=4,m=5$，且 $I_2=J_3$、$I_3=J_5$。可以沿多个轴同时收缩，得到 $C\in\mathbb{R}^{I_1\times I_4\times J_1\times J_2\times J_4}$：

$$
C_{pstuv}=\sum_{q}\sum_{r}A_{pqrs}B_{tuqvr}
$$

```python
a = torch.randn(2, 3, 5, 7)
b = torch.randn(11, 13, 3, 17, 5)
torch.einsum('pqrs,tuqvr->pstuv', [a, b]).shape
# torch.Size([2, 7, 11, 13, 17])
```

读法：$q,r$ 是两个不同的收缩轴（分别对应 $A$ 的第 2、3 维和 $B$ 的第 3、5 维），同时收缩；其余 5 个轴按输出顺序保留。这是矩阵乘法思想在高维上的推广，也是 `tensordot` 的一般化。

### 4.12 双线性变换

$$
D_{ij}=\sum_{k}\sum_{l}A_{ik}B_{jkl}C_{il}
$$

```python
a = torch.randn(2, 3)
b = torch.randn(5, 3, 7)
c = torch.randn(2, 7)
torch.einsum('ik,jkl,il->ij', [a, b, c])
# 形状 (2, 5)
```

读法：三个操作数、两条收缩链——$k$ 连接 $A$ 和 $B$，$l$ 连接 $B$ 和 $C$，$i$ 横跨 $A$ 和 $C$ 保留。多操作数链式收缩是 einsum 相对 `@`/`matmul` 最能体现表达力的场景：一条式子替代若干次乘法与转置。

### 4.13 与标准 API 的对照表

| 运算 | einsum | 等价标准写法 |
| --- | --- | --- |
| 转置 | `'ij->ji'` | `a.T` / `a.transpose(1,0)` |
| 全体求和 | `'ij->'` | `a.sum()` |
| 列求和 | `'ij->j'` | `a.sum(dim=0)` |
| 行求和 | `'ij->i'` | `a.sum(dim=1)` |
| 矩阵×向量 | `'ik,k->i'` | `a @ b` |
| 矩阵乘 | `'ik,kj->ij'` | `a @ b` |
| 点积 | `'i,i->'` | `(a*b).sum()` / `a.dot(b)` |
| Hadamard 积 | `'ij,ij->ij'` | `a * b` |
| 外积 | `'i,j->ij'` | `torch.outer(a,b)` |
| batch 矩阵乘 | `'ijk,ikl->ijl'` | `torch.bmm(a,b)` |
| 多轴收缩 | `'pqrs,tuqvr->pstuv'` | 无直接等价（近似 `tensordot`） |
| 双线性 | `'ik,jkl,il->ij'` | 无直接等价 |

规律：**低维、常见运算，标准 API 更短；一旦涉及"任意两维相乘""高维收缩""多操作数链"，einsum 几乎是唯一顺手的写法。**

## 5. einops.rearrange：同门兄弟，参数顺序相反

`einops` 是一个通用张量重排库，这里只介绍它的 `rearrange`。与 `einsum` 一样，`rearrange` 也是操作张量的角标，只不过**函数参数的书写顺序正好相反**——einsum 是"下标在前、张量在后"，rearrange 是"张量在前、下标在后"：

```python
from einops import rearrange
rearrange(tensor, '输入下标 -> 输出下标')
```

`rearrange` 的强项不是收缩求和，而是 **拆轴、合轴、换轴**。括号 `(d n)` 表示把一个轴拆开：

```python
qkv = torch.rand(2, 128, 3 * 512)   # 形状 [batch, tokens, 3*dim] 的打包张量
# 拆成 n=3 个张量 q、k、v，重排为 [3, batch, tokens, dim] 并转成 tuple
q, k, v = tuple(rearrange(qkv, 'b t (d n) -> n b t d', n=3))
```

原文 NOTE：如果传给 `rearrange` 的参数是一个**张量列表**，那么输出字符串的第一维表示列表的长度。

### 5.1 拆轴顺序的精读（本文补充）

括号内多个字母的书写顺序有明确语义：**从外（慢变）到内（快变）**。`(k h d)` 表示先把轴切成 $k$ 大块，每块内再按 $h$ 切，最内层是 $d$——这与 `nn.Linear(dim, 3*dim)` 输出的列布局（`[Q 全部头 | K 全部头 | V 全部头]` 连续排布、块内 head-major）严格对应。

如果写成 `(d k h)`，得到的也是**一个合法的划分**（q/k/v 三组列互不重叠、合起来恰好是全部列），但每组抽到的是"交错"的列——实测对 12 列（$k{=}3,h{=}2,d{=}2$）的输出，两种写法分配给 $q$ 的列下标分别是：

```text
(k h d)：q 拿到列 [0, 1, 2, 3]     —— 连续块，与 [Q|K|V] 打包布局一致
(d k h)：q 拿到列 [0, 1, 6, 7]     —— 交错块
```

对**从零训练**的模型，两种写法都完全能训练（每组的列划分是确定性的，网络会把权重学在对应位置上）；但如果要**加载按标准 `[Q|K|V]` 连续块排布的预训练权重**，拆轴顺序写错会让 Q、K、V 静默错位，模型不报错但效果崩坏。这是复现论文代码时最隐蔽的一类 bug。

## 6. 用 einsum 写缩放点积自注意力（SDPA）

有了上面的基础，用 einsum 从零实现注意力就非常自然。原文按三步组织（Transformer 原始论文 [arXiv:1706.03762](https://arxiv.org/abs/1706.03762) 的单头版本）。

设输入 $X\in\mathbb{R}^{b\times t\times d}$，其中 $b$ 是 batch size，$t$ 是序列长度，$d$ 是词向量维度。

**第一步：线性投影得到 Q、K、V。** 原文的技巧是用一个 `nn.Linear` 一次性产出三份，再用 `rearrange` 拆开：

$$
Q=XW_Q,\qquad K=XW_K,\qquad V=XW_V
$$

```python
to_qvk = nn.Linear(dim, dim * 3, bias=False)
# Step 1
qkv = to_qvk(x)                       # [batch, tokens, dim*3]
# 拆解为 q, v, k
q, k, v = tuple(rearrange(qkv, 'b t (d k) -> k b t d', k=3))
```

**第二步：算点积、加 mask、做 softmax。**

$$
\operatorname{score}=\operatorname{softmax}\left(\frac{QK^{\top}}{\sqrt{d_k}}\right)
$$

```python
# Step 2，输出形状 [batch, tokens, tokens]
scaled_dot_prod = torch.einsum('b i d , b j d -> b i j', q, k) * self.scale_factor
if mask is not None:
    assert mask.shape == scaled_dot_prod.shape[1:]
    scaled_dot_prod = scaled_dot_prod.masked_fill(mask, -np.inf)
attention = torch.softmax(scaled_dot_prod, dim=-1)
```

核心 einsum 的逐轴解读：`'b i d, b j d -> b i j'`

- $d$ 跨 $q,k$ 重复且不在输出 → 沿词向量维收缩，这就是"查询向量与键向量做点积"；
- $i$ 是**查询方的位置**，$j$ 是**被查看方的位置**，两者都保留 → 输出是 $t\times t$ 的位置×位置打分矩阵；
- $b$ 在两边原样保留、不参与收缩 → 每个 batch 独立计算。

对比一下：这其实就是 $QK^{\top}$。用普通矩阵乘法写，需要先按 batch 拆循环或用 `torch.matmul` 的广播，而 einsum 把"哪个维参与收缩"直接写在了字符串里。

**第三步：注意力权重对 V 加权求和。**

$$
\operatorname{Attention}(Q,K,V)=\operatorname{softmax}\left(\frac{QK^{\top}}{\sqrt{d_k}}\right)V
$$

```python
torch.einsum('b i j , b j d -> b i d', attention, v)
```

逐轴解读：$j$（被查看的位置）收缩——每个查询位置 $i$ 把所有 $j$ 位置上的值向量按注意力权重加权平均，得到自己的新表示。

三步合起来的完整模块（原文代码，逐行注释为本文所加）：

```python
import numpy as np
import torch
from einops import rearrange
from torch import nn

class SelfAttention(nn.Module):
    """
    Implementation of plain self attention mechanism with einsum operations
    Paper: https://arxiv.org/abs/1706.03762
    Blog:  https://theaisummer.com/transformer/
    """
    def __init__(self, dim):
        super().__init__()
        # for Step 1
        self.to_qvk = nn.Linear(dim, dim * 3, bias=False)
        # for Step 2：缩放因子 1/sqrt(dim)
        self.scale_factor = dim ** -0.5

    def forward(self, x, mask=None):
        assert x.dim() == 3, '3D tensor must be provided'
        # Step 1
        qkv = self.to_qvk(x)                       # [batch, tokens, dim*3]
        # 拆解为 q, v, k：重排为 [3, batch, tokens, dim]
        q, k, v = tuple(rearrange(qkv, 'b t (d k) -> k b t d', k=3))
        # Step 2：输出形状 [batch, tokens, tokens]
        scaled_dot_prod = torch.einsum('b i d , b j d -> b i j', q, k) * self.scale_factor
        if mask is not None:
            assert mask.shape == scaled_dot_prod.shape[1:]
            scaled_dot_prod = scaled_dot_prod.masked_fill(mask, -np.inf)
        attention = torch.softmax(scaled_dot_prod, dim=-1)
        # Step 3
        return torch.einsum('b i j , b j d -> b i d', attention, v)
```

## 7. 用 einsum 写多头自注意力（MHSA）

多头版本只比单头多两件事：**拆头**和**合头**。而这两件事恰好分别由 `rearrange` 和输出投影 $W_0$ 完成，中间的打分与加权 einsum 只需多写一个 $h$ 轴。

原文按六步组织：

**第一步**：为所有头创建一份打包的线性投影 Q、K、V。

```python
to_qvk = nn.Linear(dim, dim_head * heads * 3, bias=False)
qkv = self.to_qvk(x)
```

**第二步**：把 Q、K、V 分解并分配给每个头。

```python
# Step 2：拆解为 q, v, k 并转成 tuple
# 输出形状 [3, batch, heads, tokens, dim_head]
q, k, v = tuple(rearrange(qkv, 'b t (d k h) -> k b h t d', k=3, h=self.heads))
```

**第三步**：逐头计算注意力得分。

```python
# Step 3：输出形状 [batch, heads, tokens, tokens]
scaled_dot_prod = torch.einsum('b h i d , b h j d -> b h i j', q, k) * self.scale_factor
if mask is not None:
    assert mask.shape == scaled_dot_prod.shape[2:]
    scaled_dot_prod = scaled_dot_prod.masked_fill(mask, -np.inf)
attention = torch.softmax(scaled_dot_prod, dim=-1)
```

与单头版唯一的区别：einsum 里多了 $h$，且 $h$ 与 $b$ 一样**只保留、不收缩**——每个头独立打分，互不可见。

**第四步**：注意力得分与 V 相乘（同样是逐头独立）。

```python
# Step 4：按 batch 和每个头 h 分别计算结果
out = torch.einsum('b h i j , b h j d -> b h i d', attention, v)
```

**第五步**：把所有头的输出合并回一个张量。

```python
# Step 5：合并 heads 与 dim_head
out = rearrange(out, 'b h t d -> b t (h d)')
```

**第六步**：输出线性变换 $W_0$（对应 Transformer 里的 $\operatorname{Concat}(\cdot)W^O$）。

```python
self.W_0 = nn.Linear(_dim, dim, bias=False)
# Step 6
return self.W_0(out)
```

完整模块（原文代码，逐行注释为本文所加）：

```python
import numpy as np
import torch
from einops import rearrange
from torch import nn

class MultiHeadSelfAttention(nn.Module):
    def __init__(self, dim, heads=8, dim_head=None):
        """
        用 einsum 与 einops.rearrange 实现原始 Transformer 的多头注意力层
        Args:
            dim: token 的维度，即词向量长度
            heads: 头数
            dim_head: 每个头的维度。一般 dim_head < dim，
                      但不必恰好等于 dim/heads
        """
        super().__init__()
        self.dim_head = (int(dim / heads)) if dim_head is None else dim_head
        _dim = self.dim_head * heads
        self.heads = heads
        self.to_qvk = nn.Linear(dim, _dim * 3, bias=False)
        self.W_0 = nn.Linear(_dim, dim, bias=False)
        self.scale_factor = self.dim_head ** -0.5

    def forward(self, x, mask=None):
        assert x.dim() == 3
        # Step 1
        qkv = self.to_qvk(x)                       # [batch, tokens, dim*3*heads]
        # Step 2：拆解为 q, v, k
        # 转成 tuple 前的形状：[3, batch, heads, tokens, dim_head]
        q, k, v = tuple(rearrange(qkv, 'b t (d k h) -> k b h t d', k=3, h=self.heads))
        # Step 3：输出形状 [batch, heads, tokens, tokens]
        scaled_dot_prod = torch.einsum('b h i d , b h j d -> b h i j', q, k) * self.scale_factor
        if mask is not None:
            assert mask.shape == scaled_dot_prod.shape[2:]
            scaled_dot_prod = scaled_dot_prod.masked_fill(mask, -np.inf)
        attention = torch.softmax(scaled_dot_prod, dim=-1)
        # Step 4：按 batch 和每个头 h 分别计算结果
        out = torch.einsum('b h i j , b h j d -> b h i d', attention, v)
        # Step 5：把 heads 与 dim_head 合并回来
        out = rearrange(out, 'b h t d -> b t (h d)')
        # Step 6：最后的线性变换层
        return self.W_0(out)
```

两个值得注意的实现细节：

- **缩放因子是 `dim_head ** -0.5`，不是 `dim ** -0.5`**（工程事实）：打分时收缩的是每个头自己的维度 $d_h$，方差归一化也应对 $d_h$ 做。原文代码处理正确。
- **拆轴写法 `(d k h)` 的含义**见 [5.1 节](#51-拆轴顺序的精读本文补充)：它与标准 `[Q|K|V]` 连续打包布局对应的是 `(k h d)`。原文照搬自 The AI Summer 的实现，从零训练没问题，加载外部权重时需核对列布局。

## 8. 逐数字走一遍：2 头 MHSA 完整算例（说明性示例）

上面的代码抽象，用一个最小的数值例子完整走一遍（本节为说明性示例，数字已用 NumPy 实算验证）。设置：$b=1$、$t=2$ 个 token、$h=2$ 个头、每头 $d_h=2$ 维。为了让数字可手算，取 $W_{qkv}=[I\,|\,I\,|\,I]$（单位阵拼三份），于是打包输出就是把 $x$ 原样抄三遍：

```text
x   = [[[1, 2, 3, 4],
        [5, 6, 7, 8]]]                    # b=1, t=2, dim=4 (=h*d=2*2, head-major)

qkv = x 拼三遍 = [[[1,2,3,4, 1,2,3,4, 1,2,3,4],
                  [5,6,7,8, 5,6,7,8, 5,6,7,8]]]
```

按 `'b t (k h d) -> k b h t d'` 拆分（$k{=}3,h{=}2,d{=}2$），每个头拿到连续的 2 列：

```text
q = k = v =  头 h0：[[1,2],[5,6]]     头 h1：[[3,4],[7,8]]
```

**打分与缩放** `einsum('bhid,bhjd->bhij') * dh^-0.5`（$d_h^{-0.5}=1/\sqrt{2}\approx0.7071$）：

```text
头 h0：[[1,2]·[1,2]=5,  [1,2]·[5,6]=17]      ÷√2 → [[ 3.5355,  7.7782],
        [[5,6]·[1,2]=17, [5,6]·[5,6]=61]            [ 7.7782, 17.6777]]
头 h1：[[3,4]·[3,4]=25,  [3,4]·[7,8]=53]     ÷√2 → [[43.1335, 58.6899],
        [[7,8]·[3,4]=53, [7,8]·[7,8]=113]           [58.6899, 79.9031]]
```

**softmax（沿最后一维 $j$）**：分数差距大，权重接近 one-hot——正好直观看到注意力在"选位置"：

```text
头 h0：[[0.0142, 0.9858],        头 h1：[[~0.0000, ~1.0000],
        [0.0001, 0.9999]]                [~0.0000, ~1.0000]]
```

**加权求和** `einsum('bhij,bhjd->bhid')`：每个位置几乎只取位置 1（第二个 token）的值向量：

```text
头 h0：[[2.9717, 3.9717],  ≈ v[1] = [5,6] 与 [1,2] 的加权    头 h1：[[7.0, 8.0],
        [3.0000, 4.0000]]                                            [7.0, 8.0]]
```

**合头 + $W_0$**：`'b h t d -> b t (h d)'` 后再乘 $W_0=0.1\times\operatorname{arange}(16)$ 重排的 $4\times4$ 矩阵：

```text
合并（b t (h d)）：[[2.9717, 3.9717, 7.0, 8.0],
                   [3.0000, 4.0000, 7.0, 8.0]]
最终输出：        [[16.7887, 18.9830, 21.1773, 23.3717],
                   [16.7999, 18.9999, 21.1999, 23.3999]]
```

这个例子能同时看清几件事：

1. **收缩发生在 $d$ 上、softmax 发生在 $j$ 上**——两个 einsum 各干一件事，轴的角色写得清清楚楚；
2. **多头 = 多份独立的打分**：h0 和 h1 各有自己的 $t\times t$ 注意力矩阵，彼此不知道对方的存在；
3. **合头只是 reshape 级操作**，真正的信息混合发生在 $W_0$ 这层线性变换上。

## 9. 工程视角：为什么用、什么时候不用

### 9.1 einsum 的三条好处

原作者在博客评论区对"为什么要用 einsum"的总结（引述）：

1. 矩阵乘法通常只作用于最后两个维度，想让**任意两个维度相乘**比较麻烦；
2. 处理**高维数组**时 einsum 更方便；
3. einsum 还有 **reshape 的功能**（转置、拆合轴可以和收缩写在同一条式子里）。

补充一条更根本的：equation 字符串本身就是 shape 文档。`'b h i d, b h j d -> b h i j'` 一眼能看出输入输出形状和收缩轴，比一串 `permute` + `matmul` + `view` 更不容易写错，code review 时也更好读。

### 9.2 什么时候不用（工程边界）

- **大规模训练/推理的注意力主干**：专用算子更快。`F.scaled_dot_product_attention`、FlashAttention 系列通过不物化 $t\times t$ 中间矩阵省显存提速度，见 [FlashAttention高效注意力计算详解](FlashAttention高效注意力计算详解.md)；KV 缓存层面的优化见 [GQA分组查询注意力详解](GQA分组查询注意力详解.md)。einsum 写法可能物化大的中间张量，不等于这类优化。
- **框架执行路径**：NumPy 的 `einsum` 默认不做收缩路径优化（有 `optimize=True/‘greedy’/‘optimal’` 参数可选）；PyTorch 的 `einsum` 会拆解为 permute/reshape + bmm 等基础算子执行。也就是说 einsum 是**表达层**的优雅，性能上通常不优于（也不应明显劣于）手写等价算子，但在超大张量、多操作数场景值得先想清楚收缩顺序。
- **教学与原型**：einsum 版 MHSA 是最好的练习材料；生产代码里更常见的是把 einsum 用在"形状诡异"的辅助计算上（打分偏置、相对位置、按头混合等），主干仍走专用算子。

### 9.3 常见错误清单

1. **同名下标尺寸不一致**：如 `'ijk,jkl->ijl'` 配 `(3,2,5)` 与 `(3,5,3)`，直接报错（见 [4.10 节](#410-batch-矩阵乘积原文勘误)）。报错是好事，说明下标写错了。
2. **忘了写 `->`**：进入隐式模式，输出按"出现一次的字母按字母序"排列，可能不是你想要的顺序。
3. **把 batch 维写进收缩**：`'bid,bjd->bij'`（少写了 `b`）会把不同样本的错误地混在一起算；多头版本漏写 `h` 同理会串头。
4. **拆轴顺序想当然**：`(d k h)` 与 `(k h d)` 都合法但布局不同，加载预训练权重前务必核对（见 [5.1 节](#51-拆轴顺序的精读本文补充)）。
5. **mask 尺寸断言**：单头 mask 对齐 `[t, t]`，多头对齐 `[h, t, t]`——原文代码里两个 `assert mask.shape == ...` 的下标不同（`[1:]` vs `[2:]`），就是这个原因。

## 10. 适用条件与小结

- **通用原理**：爱因斯坦求和约定（同名下标求和、省略 $\sum$）与 einsum 三条规则（收缩、保留、求和掉）是纯数学记号，与框架无关。
- **实现事实**：`einsum(equation, operands)` 在 NumPy/PyTorch/TensorFlow 中接口一致；隐式模式、`...` 广播维、尺寸校验行为已实测确认；einops.rearrange 拆轴从外到内，`(k h d)` 对应标准 QKV 打包布局。
- **说明性示例**：第 8 节的 2 头 MHSA 数值走查是为教学构造的最小算例，$W_{qkv}=[I|I|I]$ 是特设的简化，不代表真实训练配置。

一句话总结：**einsum 把张量运算写成 shape 层面的声明式语言——重复即乘、消失即和、输出即留。先用它把公式写对，再考虑换专用算子把计算做快。**

## 参考资料

1. Rogerspy，[深入理解 einsum：实现多头注意力机制](https://rogerspy.github.io/2021/09/12/einsum-mhsa/)（本文主体内容来源，2021-09-12 发布、2022-01-12 最后更新；第 4.10 节勘误与第 5.1、8、9 节为本文扩充）
2. Olexa Bilaniuk，[Einstein Summation in Numpy](https://obilaniu6266h16.wordpress.com/2016/02/04/einstein-summation-in-numpy/)
3. Alex Riley，[A basic introduction to NumPy's einsum](https://ajcr.net/Basic-guide-to-einsum/)
4. Tim Rocktäschel，[EINSUM IS ALL YOU NEED - EINSTEIN SUMMATION IN DEEP LEARNING](https://rockt.github.io/2018/04/30/einsum)
5. Nikolas Adaloglou，[Understanding einsum for Deep learning: implement a transformer with multi-head self-attention from scratch](https://theaisummer.com/einsum-attention/)（原文 MHSA 代码的最初出处）
6. 本地相关文档：[GQA分组查询注意力详解](GQA分组查询注意力详解.md)、[FlashAttention高效注意力计算详解](FlashAttention高效注意力计算详解.md)、[Transformer三大架构详解](Transformer三大架构详解.md)
