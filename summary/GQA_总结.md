# GQA（分组查询注意力）层完整知识总结

> 本文档基于本项目 [`model/model.py`](../model/model.py) 中的 `Attention` 类及相关辅助函数整理，涵盖 **GQA 原理、完整数学公式推导、张量形状变化追踪、全部参数说明，以及涉及的所有 PyTorch 框架 API 与 Python 语法用法**。

---

## 一、什么是 GQA（Grouped-Query Attention）？

### 1.1 从 MHA、MQA 到 GQA 的演进

在大语言模型自回归生成（一个词接一个词生成）时，**KV Cache（键值缓存）** 会占用大量显存。为了在“模型表达能力”和“推理显存/速度”之间取得平衡，注意力机制经历了三种形态：

| 机制 | 全称 | 头数关系 | 优缺点 | 代表模型 |
| :--- | :--- | :--- | :--- | :--- |
| **MHA** | Multi-Head Attention（多头注意力） | $H_Q = H_K = H_V$（一对一） | 表达能力最强，但 **KV Cache 显存占用最大**，长文本推理受限 | GPT-2/3, LLaMA-1 |
| **MQA** | Multi-Query Attention（多查询注意力） | $H_Q$ 个 Q 头共享 **1 个** K/V 头 | KV Cache 省到极致，但压缩太狠会导致**模型质量明显下降** | PaLM, Falcon |
| **GQA** | Grouped-Query Attention（分组查询注意力） | 将 $H_Q$ 个 Q 头分成 $G$ 组（$G = H_{KV}$），**每组共享 1 个 K/V 头** | **折中最优解**：效果几乎与 MHA 持平，同时将 KV Cache 缩小为原来的 $\frac{H_{KV}}{H_Q}$ | LLaMA-2/3, Qwen, Mistral, MiniMind |

### 1.2 分组示意图（以 `MokioMindConfig` 默认参数为例）

默认配置：`hidden_size = 512`，`num_attention_heads = 8`，`num_key_value_heads = 2`，则：
- 单头维度：`head_dim = 512 // 8 = 64`
- 每组复制倍数：`n_rep = 8 // 2 = 4`

```text
Query 头 (8个):   [ Q0   Q1   Q2   Q3 ]    [ Q4   Q5   Q6   Q7 ]
                     \   |    |   /           \   |    |   /
                      ▼  ▼    ▼  ▼             ▼  ▼    ▼  ▼
Key/Value 头 (2个):  [    KV 头 0    ]        [    KV 头 1    ]
```

- **存储与投影时**：只计算并缓存 **2 个** K/V 头（维度 $2 \times 64 = 128$），相比 8 个头直接**节省 75% 的 KV 投影参数量与 KV Cache 显存**。
- **计算注意力前**：通过 `repeat_kv` 把 `KV0` 连续复制 4 份、把 `KV1` 连续复制 4 份，对齐成 8 个头：`[KV0, KV0, KV0, KV0, KV1, KV1, KV1, KV1]`，再与 `[Q0..Q7]` 并行点积。

---

## 二、核心数学公式与推导

### 2.1 线性投影（Q / K / V 映射）

给定输入特征张量 $X \in \mathbb{R}^{B \times L \times D}$（其中 $B$ 为 `bsz`，$L$ 为 `seq_len`，$D$ 为 `hidden_size`），通过三个无偏置（`bias=False`）的可训练权重矩阵投影出三种角色：

$$Q = X W_Q^T, \quad K = X W_K^T, \quad V = X W_V^T$$

其中各权重矩阵的形状为：
- $W_Q \in \mathbb{R}^{(H_Q \cdot d_k) \times D}$：负责生成**查询（Query，我想找什么信息）**
- $W_K \in \mathbb{R}^{(H_{KV} \cdot d_k) \times D}$：负责生成**键（Key，我有什么特征供匹配）**
- $W_V \in \mathbb{R}^{(H_{KV} \cdot d_k) \times D}$：负责生成**值（Value，匹配上后我能提供什么内容）**

> **为什么要做线性投影？**
> 如果直接令 $Q=K=V=X$，则点积 $x_i \cdot x_j$ 没有任何可学习参数，且每个词最关注的永远是它自己（$x_i \cdot x_i$ 最大），更无法区分“查询 / 被匹配 / 提供内容”三种角色，也无法为 GQA 压缩 K/V 维度。

---

### 2.2 RoPE（旋转位置编码）公式推导

#### （1）设计目标
对位置 $m$ 的 $\mathbf{q}$ 和位置 $n$ 的 $\mathbf{k}$ 施加绝对位置编码函数 $f(\cdot)$，使得它们做内积后的结果**仅依赖于词向量本身和相对距离 $(m - n)$**：

$$\langle f(\mathbf{q}, m),\; f(\mathbf{k}, n) \rangle = g(\mathbf{q}, \mathbf{k},\; m - n)$$

#### （2）二维复数平面推导
先看 2 维情形，将二维向量 $\mathbf{x} = (x_1, x_2)$ 视为复数 $x_1 + i x_2$。利用复数内积性质 $\langle \mathbf{q}, \mathbf{k} \rangle = \text{Re}(\mathbf{q} \cdot \mathbf{k}^*)$，定义位置编码为乘上单位复数（逆时针旋转角 $m\theta$）：

$$f(\mathbf{q}, m) = \mathbf{q} e^{i m \theta}, \qquad f(\mathbf{k}, n) = \mathbf{k} e^{i n \theta}$$

代入内积：

$$\langle f(\mathbf{q}, m),\; f(\mathbf{k}, n) \rangle = \text{Re}\left((\mathbf{q} e^{i m \theta})(\mathbf{k} e^{i n \theta})^*\right) = \text{Re}\left(\mathbf{q}\mathbf{k}^* e^{i (m - n) \theta}\right)$$

绝对位置 $m, n$ 在指数上自然相减变为相对位置 $(m - n)$，且 $|e^{im\theta}| = 1$ 保持向量模长不变，数值极其稳定。

#### （3）展开为实数向量运算（`apply_rotary_pos_emb`）
由欧拉公式 $e^{i\alpha} = \cos\alpha + i\sin\alpha$（记 $\alpha = m\theta$）：

$$(x_1 + i x_2)(\cos\alpha + i\sin\alpha) = (x_1\cos\alpha - x_2\sin\alpha) + i(x_2\cos\alpha + x_1\sin\alpha)$$

写成旋转矩阵并拆解为逐元素乘法（Hadamard 积 $\odot$）：

$$\begin{pmatrix} x_1' \\ x_2' \end{pmatrix} = \begin{pmatrix} \cos\alpha & -\sin\alpha \\ \sin\alpha & \cos\alpha \end{pmatrix} \begin{pmatrix} x_1 \\ x_2 \end{pmatrix} = \underbrace{\begin{pmatrix} x_1 \\ x_2 \end{pmatrix}}_{\mathbf{x}} \odot \begin{pmatrix} \cos\alpha \\ \cos\alpha \end{pmatrix} + \underbrace{\begin{pmatrix} -x_2 \\ x_1 \end{pmatrix}}_{\text{rotate\_half}(\mathbf{x})} \odot \begin{pmatrix} \sin\alpha \\ \sin\alpha \end{pmatrix}$$

#### （4）推广到高维 $d_k$（`precompute_freqs_cis`）
将单头维度 $d_k$ 拆成 $d_k / 2$ 对二维子平面（代码里采用 LLaMA 风格，将前半段 $0 \dots \frac{d_k}{2}-1$ 与后半段 $\frac{d_k}{2} \dots d_k-1$ 配对，由加法交换律知与相邻配对数学完全等价），第 $j$ 对维度的基础频率为：

$$\theta_j = \text{rope\_base}^{-\frac{2j}{d_k}}, \quad j \in \left\{0, 1, \dots, \frac{d_k}{2}-1\right\}$$

> **YaRN 长度外推（当开启 `inference_rope_scaling` 且推断长度 $L > L_{\text{orig}}$ 时）**：
> 高频维度保持原频率不变（$\gamma = 0$），低频维度除以扩展倍数 $s$（$\gamma = 1$），中间维度线性过渡：
> $$\theta_j' = \theta_j \cdot \left((1 - \gamma_j) + \frac{\gamma_j}{s}\right)$$

---

### 2.3 KV Cache 拼接与 GQA 头复制

1. **KV Cache 拼接**（在序列维度 `dim=1` 上拼接历史缓存与当前新词，总长度记为 $S = L_{\text{past}} + L$）：
   $$K_{\text{all}} = \text{Concat}(K_{\text{past}}, K_{\text{cur}}), \quad V_{\text{all}} = \text{Concat}(V_{\text{past}}, V_{\text{cur}})$$
   - **只缓存 K 和 V，不缓存 Q**：因为生成新词时只需用当前新词的 Q 去查询历史至今所有的 K 和 V，历史词的 Q 不再需要。
   - **在 `repeat_kv` 之前缓存**：此时 K/V 仍只有 $H_{KV}$ 个头，显存最省。

2. **GQA 头复制（`repeat_kv`）**：
   对于第 $h \in \{0, \dots, H_Q - 1\}$ 个查询头，它所对应的键值头索引为 $\lfloor h / n_{\text{rep}} \rfloor$：
   $$\tilde{K}_h = K_{\lfloor h / n_{\text{rep}} \rfloor}, \quad \tilde{V}_h = V_{\lfloor h / n_{\text{rep}} \rfloor}$$

---

### 2.4 缩放点积注意力与双掩码公式

对每个头独立并行计算：

$$\text{Attention}(Q, \tilde{K}, \tilde{V}) = \text{Softmax}\left(\frac{Q \tilde{K}^T}{\sqrt{d_k}} + M_{\text{causal}} + M_{\text{pad}}\right) \tilde{V}$$

1. **除以缩放因子 $\sqrt{d_k}$**：若 $q, k$ 各分量均值为 0、方差为 1，则点积 $q \cdot k$ 的方差会放大为 $d_k$。除以 $\sqrt{d_k}$ 可将方差拉回 $1$，防止数值过大导致 Softmax 落入饱和区、梯度趋近于 0（梯度消失）。
2. **因果掩码 $M_{\text{causal}} \in \{0, -\infty\}^{L \times S}$（右下对齐）**：
   每个词只能看到历史缓存词、前面的新词以及它自己，未来位置加 $-\infty$（经 Softmax 中 $e^{-\infty} = 0$ 被彻底屏蔽）：
   $$M_{\text{causal}}[i, j] = \begin{cases} 0, & j \le L_{\text{past}} + i \\ -\infty, & j > L_{\text{past}} + i \end{cases}$$
3. **Padding 掩码 $M_{\text{pad}}$**：
   设 `attention_mask` 中有效词为 $1$、填充词 `<pad>` 为 $0$，则：
   $$M_{\text{pad}} = (1.0 - \text{attention\_mask}) \times (-10^9)$$

---

### 2.5 多头合并、输出投影与 Pre-Norm 残差连接

将 $H_Q$ 个头的输出沿特征维拼接，经输出矩阵 $W_O \in \mathbb{R}^{D \times (H_Q \cdot d_k)}$ 融合各头信息：

$$\text{MHA\_Out} = \text{Dropout}\Big(\text{Concat}(\text{head}_0, \dots, \text{head}_{H_Q-1}) W_O^T\Big)$$

在外层 `MokioMindBlock` 中采用 **Pre-Norm（先归一化再进子层，最后加残差）** 结构：

$$H_{\text{mid}} = H_{\text{in}} + \text{Attention}(\text{RMSNorm}(H_{\text{in}}))$$

---

## 三、张量形状（Shape）全流程变化追踪表

以默认配置（`bsz = 2`，`hidden_size = 512`，`n_local_heads = 8`，`num_key_value_heads = 2`，`n_rep = 4`，`head_dim = 64`）为例，假设已有缓存长度 `past_len = 6`，本次新输入 `seq_len = 4`（总长 `total_len = 10`；若无缓存则 `past_len = 0, seq_len = 10`）：

| 步骤 | 代码操作 | `xq` 形状 | `xk` / `xv` 形状 | 说明 |
| :--- | :--- | :--- | :--- | :--- |
| **0. 输入 `x`** | 传入 `forward` | `(2, 4, 512)` *(输入 x)* | — | `(bsz, seq_len, hidden_size)` |
| **1. 线性投影** | `q_proj / k_proj / v_proj` | `(2, 4, 512)` | `(2, 4, 128)` | GQA 中 K/V 输出维度仅 $2 \times 64 = 128$ |
| **2. 拆分多头** | `.view(bsz, seq_len, 头数, 64)` | `(2, 4, 8, 64)` | `(2, 4, 2, 64)` | 将最后一维拆成 `(头数, head_dim)` |
| **3. 旋转编码** | `apply_rotary_pos_emb` | `(2, 4, 8, 64)` | `xk`: `(2, 4, 2, 64)`<br>`xv`: 不变 | `cos/sin` 切片为 `(4, 64)`，插维成 `(4, 1, 64)` 广播 |
| **4. 拼接缓存** | `torch.cat([past, cur], dim=1)` | `(2, 4, 8, 64)` | `(2, 10, 2, 64)` | 沿 `dim=1` 拼上 6 个历史词；`past_kv` 在此步保存 |
| **5. 复制与转置** | `repeat_kv` + `.transpose(1, 2)` | `(2, 8, 4, 64)` | `(2, 8, 10, 64)` | K/V 头 2→8；头维度换到第 1 维以便并行矩阵乘 |
| **6. 注意力分数** | `xq @ xk.transpose(-2, -1)` | `scores`: `(2, 8, 4, 10)` | — | `(2,8,4,64) @ (2,8,64,10)` → 每个新词对 10 个词打分 |
| **7. 加权求和** | `scores @ xv` | `output`: `(2, 8, 4, 64)` | — | `(2,8,4,10) @ (2,8,10,64)` |
| **8. 拼回多头** | `.transpose(1, 2)` → `.reshape` | `(2, 4, 512)` | — | 先换回 `(2, 4, 8, 64)`，再合并最后两维 `8*64=512` |
| **9. 输出投影** | `resid_dropout(o_proj(output))` | `(2, 4, 512)` | — | 融合 8 个头的信息，返回 `(output, past_kv)` |

---

## 四、配置参数与方法参数详解

### 4.1 `MokioMindConfig` 与 `Attention.__init__` 参数对照

| 参数 / 属性名 | 默认值 | 含义与作用 |
| :--- | :--- | :--- |
| `hidden_size` | `512` | 模型隐藏层总维度 $D$（必须能被 `num_attention_heads` 整除） |
| `num_attention_heads` / `self.n_local_heads` | `8` | Query 的注意力头数 $H_Q$（`n_local_heads` 沿用自 LLaMA 分布式源码命名，意为单卡本地头数） |
| `num_key_value_heads` | `2` | Key 和 Value 的头数 $H_{KV}$；若设为 `None` 则默认等于 $H_Q$（退化为标准 MHA） |
| `self.n_rep` | `4` | GQA 复制倍数，计算方式为 `n_local_heads // num_key_value_heads` |
| `self.head_dim` | `64` | 单个注意力头的特征维度 $d_k$，计算方式为 `hidden_size // num_attention_heads` |
| `dropout` | `0.0` | 随机失活概率；预训练通常为 `0.0`，小数据集微调可设为 `0.1` |
| `self.attn_dropout` | `Dropout(0.0)` | 加在 Softmax 注意力概率矩阵上，随机掐断部分词间连接 |
| `self.resid_dropout` | `Dropout(0.0)` | 加在 `o_proj` 输出后、并入残差主干前，防止破坏残差恒等映射高速公路 |
| `rope_theta` | `1000000` | RoPE 旋转频率底数 `rope_base` |
| `inference_rope_scaling` | `False` | 推理时是否启用 YaRN 频率缩放（从 `2048` 扩展 16 倍至 `32768`） |
| `flash_attention` | `True` | 是否允许启用 PyTorch 2.0+ 的 `scaled_dot_product_attention` 融合加速 |

### 4.2 `Attention.forward` 参数与返回值

```python
def forward(
    self,
    x: torch.Tensor,
    position_embedding: Tuple[torch.Tensor, torch.Tensor],
    past_key_value: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    use_cache: bool = False,
    attention_mask: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, Optional[Tuple[torch.Tensor, torch.Tensor]]]:
```

- **`x`**：当前层的输入特征张量，形状 `(bsz, seq_len, hidden_size)`。
- **`position_embedding`**：二元组 `(cos, sin)`，支持传入已按当前位置切好的 `(seq_len, head_dim)`，或传入整张预计算大表 `(max_pos, head_dim)`（函数内部会自动根据 `past_len` 切片）。
- **`past_key_value`**：可选二元组 `(k_cache, v_cache)`，首轮或训练时为 `None`，增量解码时传入上一轮返回的缓存。
- **`use_cache`**：布尔开关；推理时设为 `True` 会返回最新拼接后的 `(xk, xv)`，训练时设为 `False` 返回 `None` 以省显存。
- **`attention_mask`**：可选 Padding 掩码，形状 `(bsz, total_len)`，`1` 代表真实词，`0` 代表 `<pad>` 空白符。

### 4.3 Flash Attention 快速通道的 4 个进入条件

```python
if (
    self.flash_attention
    and seq_len > 1
    and past_key_value is None
    and (attention_mask is None or torch.all(attention_mask == 1))
):
```
1. **`self.flash_attention`**：PyTorch 版本 `>= 2.0` 支持算子，且配置开启。
2. **`seq_len > 1`**：单步解码（`seq_len == 1`）时无需遮挡未来词，手写分支同样极快。
3. **`past_key_value is None`**：无历史缓存。因为 PyTorch 的 `is_causal=True` 默认生成**左上对齐**掩码；若有历史缓存导致 `xk` 比 `xq` 长，左上对齐会把历史词错误遮住（我们需要的是**右下对齐**掩码）。
4. **`attention_mask is None or torch.all(attention_mask == 1)`**：整批数据里没有任何 `0`（无 Padding 填充词）。因为 PyTorch 不允许同时传自定义 `attn_mask` 和 `is_causal=True`。

---

## 五、PyTorch 框架核心用法与 Python 语法速查

### 5.1 核心基础概念

| 概念 / 模块 | 说明与用法 |
| :--- | :--- |
| **`torch`** | PyTorch 深度学习框架库名，相当于“支持 GPU 并行加速 + 自动求导”的超级 NumPy。 |
| **`torch.Tensor`** | PyTorch 最核心的多维数组数据结构（0维标量、1维向量、2维矩阵、3/4维高阶张量），可放上 GPU 并记录梯度。 |
| **`nn.Module`** | 所有神经网络层与模型的**父类**。继承它必须遵守两条铁律：<br>1. `__init__` 第一行必须写 `super().__init__()`，否则内部子层权重无法被自动追踪管理；<br>2. 必须实现 `forward` 方法定义前向计算（调用 `layer(x)` 时会自动触发 `forward`）。 |
| **`torch.nn` vs `torch.nn.functional` (`F`)** | • **`nn.XXX`（类）**：**有状态/有参数**（如 `nn.Linear` 存着权重矩阵 $W$），需先在 `__init__` 实例化，再在 `forward` 调用。<br>• **`F.xxx`（纯函数）**：**无状态/无权重**（如 `F.softmax`、`F.scaled_dot_product_attention`），无需提前定义，直接在 `forward` 里调用计算。 |

---

### 5.2 神经网络层 API

#### 1. `nn.Linear(in_features, out_features, bias=True, device=None, dtype=None)`
- **作用**：对输入张量**最后一维**做矩阵乘法线性变换 $y = x W^T + b$（前面维度保持不变）。
- **关键参数**：
  - `in_features`：输入最后一维长度。
  - `out_features`：输出最后一维长度（内部权重 `weight` 形状为 `(out_features, in_features)`）。
  - `bias=False`：关闭偏置项 $+b$，现代大模型标配。

#### 2. `nn.Dropout(p=0.5)`
- **作用**：防过拟合正则化层。
  - **训练模式（`model.train()`）**：以概率 `p` 随机将元素置 `0`，其余元素放大 $\frac{1}{1-p}$ 倍保持期望不变。
  - **推理模式（`model.eval()`）**：自动关闭，原样透传。

---

### 5.3 张量形状查询与维度变换 API

| 方法 / 语法 | 代码示例 | 作用与核心注意点 |
| :--- | :--- | :--- |
| **`.shape`** | `bsz, seq_len, _ = x.shape` | 属性（不加括号），查看各维长度。配合元组解包提取尺寸，不需要的维度用占位符 `_` 忽略。 |
| **`.unsqueeze(dim)`** | `cos.unsqueeze(1)`<br>`.unsqueeze(0).unsqueeze(0)` | 在指定位置 `dim` 插入一个**长度为 `1` 的新维度**，用于凑齐维度数以触发广播（Broadcast）。 |
| **切片插维 `None`** | `x[:, :, :, None, :]` | `:` 表示该维全取，`None` 等价于在该位置 `unsqueeze` 插一维 `1`（例如在 `num_key_value_heads` 后插 `1`）。 |
| **`.expand(*sizes)`** | `x.expand(bs, slen, 2, 4, 64)` | 将长度为 `1` 的维度**零内存拷贝**地逻辑放大（不复制底层数据，仅修改步长视图；只能放大长度为 `1` 的维）。 |
| **`.view(*shape)`** | `xq.view(bsz, seq_len, 8, 64)` | 零拷贝重塑张量形状（总元素数不变），**要求底层内存必须连续**，速度快。 |
| **`.reshape(*shape)`** | `out.reshape(bsz, seq_len, -1)` | 安全重塑形状（支持用 `-1` 让 PyTorch 自动推算该维大小）。内存连续时等价于 `view`；不连续时（如刚做完 `expand` 或 `transpose`）会自动复制整理内存再变形，不会报错。 |
| **`.transpose(d0, d1)`** | `xq.transpose(1, 2)`<br>`xk.transpose(-2, -1)` | 交换两个维度的位置（支持负数索引，`-1` 最后一维，`-2` 倒数第二维）。交换后底层内存会变为**非连续**。 |
| **`torch.cat(tensors, dim)`** | `torch.cat([past_k, xk], dim=1)` | 沿已有维度 `dim` 首尾拼接多个张量（总维度数不变，仅 `dim` 这一维变长；其余维度大小必须一致）。 |

---

### 5.4 矩阵运算、掩码构造与混合精度安全技巧

1. **批量矩阵乘法 `@`**
   - `A @ B` **只对最后两个维度做矩阵乘法**，前面的维度全部作为批处理维度并行计算：
     `(bsz, n_heads, seq_len, head_dim) @ (bsz, n_heads, head_dim, total_len) -> (bsz, n_heads, seq_len, total_len)`。
2. **上三角因果掩码与负索引原地叠加**
   - `torch.full((L, L), float("-inf"), device=scores.device)`：在同设备上创建全 $-\infty$ 矩阵。
   - `torch.triu(..., diagonal=1)`：保留主对角线往右上挪 1 格的**严格上三角**（未来位置为 $-\infty$），对角线及左下角置 `0`。
   - `scores[:, :, :, -seq_len:] += mask`：`-seq_len:` 选中最后 `seq_len` 列；用 `+=` 使得左下角 `+ 0` 保留原相似度分数，右上角 `+ (-inf)` 变为 $-\infty$。
3. **全元素条件判断 `torch.all(...)`**
   - `torch.all(attention_mask == 1)`：所有元素都等于 `1` 才返回 `True`，只要含有一个 `0`（Padding）就返回 `False`。
4. **混合精度（`fp16` / `bf16`）防溢出与类型对齐**
   - `.float()`：将张量临时转为 32 位浮点数 `float32`（例如 `RMSNorm` 中的平方、`Softmax` 计算以及 `-1e9` 掩码相加，防止 `fp16` 超过最大范围 `65504` 溢出产生 `NaN`）。
   - `.type_as(target)`：计算完成后转回与 `target` 完全相同的精度（例如 `apply_rotary_pos_emb` 末尾的 `q_embed.type_as(q)`，防止与 `float32` 的 `cos/sin` 相乘后类型被提升导致与 `xv` 类型不一致报错）。

---

### 5.5 本模块涉及的 Python 语法小贴士

- **缩进语法**：冒号 `:` 下一行必须缩进（统一 4 个空格，禁混用 Tab），同级对齐；圆括号 `()` / 方括号 `[]` 内部换行属于隐式续行，可自由折行排版。
- **`hasattr(obj, "name")`**：Python 内置反射函数，安全探测模块或对象是否包含某函数/属性（如探测 `torch.nn.functional` 是否有 `"scaled_dot_product_attention"`），实现跨 PyTorch 版本的平滑兼容。
- **类型注解（`Optional`, `Tuple`, `->`）**：仅作代码可读性与 IDE 静态提示，不影响实际运行：
  - `Tuple[A, B]`：固定二元组 `(a, b)`。
  - `Optional[T]`：等价于“`T` 类型或 `None`”。
