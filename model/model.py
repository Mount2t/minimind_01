import math
from typing import List, Optional, Tuple, Union

import torch
import torch.nn as nn
from torch.nn import functional as F
from transformers import GenerationMixin, PretrainedConfig, PreTrainedModel
from transformers.modeling_outputs import CausalLMOutputWithPast
from transformers.activations import ACT2FN


class MokioMindConfig(PretrainedConfig):
    model_type = "mokiomind"

    def __init__(
        self,
        dropout: float = 0.0,
        bos_token_id: int = 1,
        eos_token_id: int = 2,
        hidden_act: str = "silu",
        hidden_size: int = 512,
        intermediate_size: int = None,
        max_position_embeddings: int = 32768,
        num_attention_heads: int = 8,
        num_hidden_layers: int = 8,
        num_key_value_heads: int = 2,
        vocab_size: int = 6400,
        rms_norm_eps: float = 1e-05,
        rope_theta: int = 1000000,
        inference_rope_scaling: bool = False,
        flash_attention: bool = True,
        ############ MoE ############
        use_moe: bool = False,
        num_experts_per_tok: int = 2,
        n_routed_experts: int = 4,
        n_shared_experts: int = 1,
        scoring_func: str = "softmax",
        aux_loss_alpha: float = 0.01,
        seq_aux: bool = True,
        norm_topk_prob: bool = True,
        **kwargs,
    ):
        super().__init__(**kwargs)

        self.dropout = dropout
        self.bos_token_id = bos_token_id
        self.eos_token_id = eos_token_id
        self.hidden_act = hidden_act
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.max_position_embeddings = max_position_embeddings
        self.num_attention_heads = num_attention_heads
        self.num_hidden_layers = num_hidden_layers
        self.num_key_value_heads = num_key_value_heads
        self.vocab_size = vocab_size
        self.rms_norm_eps = rms_norm_eps
        self.rope_theta = rope_theta
        self.inference_rope_scaling = inference_rope_scaling
        self.flash_attention = flash_attention
        self.use_moe = use_moe
        self.num_experts_per_tok = num_experts_per_tok
        self.n_routed_experts = n_routed_experts
        self.n_shared_experts = n_shared_experts
        self.seq_aux = seq_aux
        self.norm_topk_prob = norm_topk_prob
        self.aux_loss_alpha = aux_loss_alpha
        self.scoring_func = scoring_func

        self.rope_scaling = (
            {
                "beta_fast": 32,
                "beta_slow": 1,
                "factor": 16,
                "original_max_position_embeddings": 2048,
                "attention_factor": 1.0,
                "type": "yarn",
            }
            if self.inference_rope_scaling
            else None
        )


# 继承nn.Module类
class RMSNorm(nn.Module):
    # __init__方法初始化参数
    def __init__(self, dim: int, eps: float = 1e-5):
        super().__init__()
        self.dim = dim
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def _norm(self, x: torch.Tensor) -> torch.Tensor:
        # 计算均方根归一化，keepdim保证维度不变
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # 先转为float32计算避免半精度(fp16)下pow(2)溢出，再转回原dtype
        return self.weight * self._norm(x.float()).type_as(x)


def precompute_freqs_cis(
    dim: int,
    end: int = int(32 * 1024),
    rope_base: float = 1e6,
    rope_scaling: Optional[dict] = None,
):
    # 1.初始化RoPE频率 实现论文中的公式
    # arange就是等差数列从0开始最大为dim 公差为2
    freqs, attn_factor = (
        1.0 / (rope_base ** (torch.arange(0, dim, 2)[: (dim // 2)].float() / dim)),
        1.0,
    )

    if rope_scaling is not None:
        # 2. 从配置字典中提取 YaRN 的超参数
        # orig_max: 模型预训练时的原始最大长度（例如 Llama-2 是 2048 或 4096）
        # factor: 要扩展的倍数 s (比如从 2k 扩展到 32k，factor 就是 16)
        # beta_fast (对应论文中的 α): 高频边界，波长比例大于此值的维度不缩放
        # beta_slow (对应论文中的 β): 低频边界，波长比例小于此值的维度全量缩放
        # attn_factor: 注意力温度补偿，由于距离拉长导致注意力分布发散（变平缓），需要乘上一个系数让注意力重新“聚焦”
        orig_max, factor, beta_fast, beta_slow, attn_factor = (
            rope_scaling.get("original_max_position_embeddings", 2048),
            rope_scaling.get("factor", 16),
            rope_scaling.get("beta_fast", 32.0),
            rope_scaling.get("beta_slow", 1.0),
            rope_scaling.get("attention_factor", 1.0),
        )

        # 只有当要推断的长度大于原始训练长度时，才应用缩放
        if end / orig_max > 1.0:
            # 3. 使用前文推导的公式，定义波长比例 b 到维度索引 i 的映射函数
            inv_dim = lambda b: (
                (dim * math.log(orig_max / (b * 2 * math.pi)))
                / (2 * math.log(rope_base))
            )
            # 4. 计算高频区和低频区的维度切分点
            # low: 不需要缩放的高频部分的最高索引
            # high: 需要完全缩放的低频部分的最低索引
            # math.floor(...) 向下取整，把 low 往小了取；
            # math.ceil(...) 向上取整，把 high 往大了取。
            low, high = (
                max(math.floor(inv_dim(beta_fast)), 0),
                min(math.ceil(inv_dim(beta_slow)), dim // 2 - 1),
            )
            # 5. 计算混合因子 γ (Ramp)
            # 在 low 之前，ramp 为 0；在 high 之后，ramp 为 1；在 low 和 high 之间，线性过渡。
            # clamp 函数限制了数值只能在 [0, 1] 之间。
            ramp = torch.clamp(
                (torch.arange(dim // 2, device=freqs.device).float() - low)
                / max(high - low, 0.001),
                0,
                1,
            )
            # 6. 频率融合公式：f'(i) = f(i) * ((1-γ) + γ/s)
            # 当 ramp=0 时（高频）：系数为 1，保持原频率不变。
            # 当 ramp=1 时（低频）：系数为 1/factor，即对频率进行线性插值缩放。
            # ramp在0-1之间时：平滑过渡。
            freqs = freqs * (1 - ramp + ramp / factor)

    # 7. 根据目标长度 end，生成位置索引向量
    t = torch.arange(end, device=freqs.device)

    # 8. 计算外积：将位置 t 与处理好的频率 freqs 相乘，得到每个位置的旋转角度 θ
    # torch.outer(t, freqs) 计算的是两个一维向量的外积（Outer Product），作用是把每个位置 m 和每个频率 θᵢ
    # 两两相乘，一次性算出所有位置在所有维度上的旋转角度 m · θᵢ。
    freqs = torch.outer(t, freqs).float()

    # 9. 计算 Cos 和 Sin，并应用注意力补偿系数 (attn_factor)
    freqs_cos = torch.cat([torch.cos(freqs), torch.cos(freqs)], dim=-1) * attn_factor
    freqs_sin = torch.cat([torch.sin(freqs), torch.sin(freqs)], dim=-1) * attn_factor

    return freqs_cos, freqs_sin


def apply_rotary_pos_emb(q, k, cos, sin, unsqueeze_dim=1):
    """
    对 Query 和 Key 张量应用旋转位置编码 (RoPE)。

    实际作用:
        通过将 q 和 k 的特征维度两两配对并在二维平面上进行角度旋转，将 token 的绝对位置
        转化为注意力内积中的相对位置信息，同时保持向量模长不变。

    函数用法:
        q_embed, k_embed = apply_rotary_pos_emb(q, k, cos, sin, unsqueeze_dim=1)
        - q, k: 形状通常为 (bsz, seq_len, num_heads, head_dim)
        - cos, sin: 预计算的旋转余弦/正弦表，形状为 (seq_len, head_dim)
        - unsqueeze_dim: 用于在 cos/sin 中插入长度为 1 的维度以对齐注意力头维度进行广播；
          当 q/k 为 (bsz, seq_len, n_heads, head_dim) 时取 1，若先 transpose 成
          (bsz, n_heads, seq_len, head_dim) 则应取 2。
        - 返回: 旋转后且与原输入 dtype 一致的 (q_embed, k_embed)。
    """

    def rotate_half(x):
        # x.shape[-1] 获取最后一维 (head_dim) 长度；
        # 切片成后半段取负与前半段，再用 torch.cat 沿最后一维 (dim=-1) 拼接，构造 [-x2, x1]
        return torch.cat(
            (-x[..., x.shape[-1] // 2 :], x[..., : x.shape[-1] // 2]), dim=-1
        )

    # cos.unsqueeze(unsqueeze_dim) 插入长度为 1 的维度，变为 (seq_len, 1, head_dim) 以广播对齐多头维度
    q_embed = (q * cos.unsqueeze(unsqueeze_dim)) + (
        rotate_half(q) * sin.unsqueeze(unsqueeze_dim)
    )
    k_embed = (k * cos.unsqueeze(unsqueeze_dim)) + (
        rotate_half(k) * sin.unsqueeze(unsqueeze_dim)
    )
    # .type_as(...) 将结果转回与原 q/k 相同的精度 (如 fp16/bf16)，防止与 float32 的 cos/sin 相乘后类型提升
    return q_embed.type_as(q), k_embed.type_as(k)


def repeat_kv(x: torch.Tensor, n_rep: int) -> torch.Tensor:
    """
    对分组查询注意力 (GQA) 中的 Key 或 Value 张量进行头维度复制，使其头数与 Query 对齐。

    实际作用:
        在 GQA 中，Key/Value 的头数 (num_key_value_heads) 通常少于 Query 的头数 (n_local_heads)，
        计算注意力点积前需要将每个 K/V 头连续复制 n_rep 份，使同一组内的多个 Q 头共享对应的 K/V 头。

    函数用法:
        k_or_v = repeat_kv(x, n_rep)
        - x: 形状为 (bs, slen, num_key_value_heads, head_dim) 的 4 维 torch.Tensor
        - n_rep: 复制倍数，等于 num_attention_heads // num_key_value_heads
        - 返回: 形状为 (bs, slen, num_key_value_heads * n_rep, head_dim) 的张量；
          当 n_rep == 1（标准 MHA）时直接原样返回，无额外开销。
    """

    # 这里就是把x的4个维度的大小分别赋值给bs, slen, num_key_value_heads, head_dim
    #  bs = batch size 批次大小
    #  slen = sequence length 序列长度
    #  num_key_value_heads = Key/Value 注意力头数
    # head_dim = 每个注意力头的维度大小
    bs, slen, num_key_value_heads, head_dim = x.shape
    if n_rep == 1:
        return x

    # 1. x[:, :, :, None, :] 在 num_key_value_heads 后插入长度为 1 的新维度 -> (bs, slen, n_kv_heads, 1, head_dim)
    # 2. .expand(...) 零内存拷贝地将该维度从 1 放大到 n_rep，且保证同头的复制品相邻排列
    # 3. .reshape(...) 将 n_kv_heads 与 n_rep 合并为一维；expand 后内存不连续，直接用 .view() 会报错，.reshape() 会自动整理内存
    return (
        x[:, :, :, None, :]
        .expand(bs, slen, num_key_value_heads, n_rep, head_dim)
        .reshape(bs, slen, num_key_value_heads * n_rep, head_dim)
    )


class Attention(nn.Module):
    def __init__(self, args: MokioMindConfig):
        # 调用父类 nn.Module 的 __init__()：必须先执行这一步，PyTorch 才能自动登记和管理下面定义的各层可训练参数
        super().__init__()

        # 确定 K/V 注意力头数：若配置中未指定 (None)，则默认等于 Q 的头数（退化为标准 MHA）；否则使用 GQA 的较小头数
        self.num_key_value_heads = (
            args.num_attention_heads
            if args.num_key_value_heads is None
            else args.num_key_value_heads
        )

        # assert 条件, "报错提示"：断言校验，条件为 False 时直接中断并抛出 AssertionError
        assert args.hidden_size % args.num_attention_heads == 0, (
            "hidden_size must be divisible by num_attention_heads"
        )
        assert args.num_attention_heads % self.num_key_value_heads == 0, (
            "num_attention_heads must be divisible by num_key_value_heads"
        )

        # n_local_heads: Query（Q）的注意力头数（沿用 LLaMA 分布式命名，单卡时即总 Q 头数）
        self.n_local_heads = args.num_attention_heads
        # n_rep: 每个 K/V 头需要复制的倍数（Q 头数 // K/V 头数），用于 GQA 广播对齐
        self.n_rep = self.n_local_heads // self.num_key_value_heads
        # head_dim: 每个注意力头的特征维度大小（隐藏层总维度 // Q 头数）
        self.head_dim = args.hidden_size // args.num_attention_heads

        # nn.Linear(in_features, out_features, bias=True)：创建线性变换层 (y = xW^T + b)
        # - 第1个参数 in_features: 输入向量最后一维的大小
        # - 第2个参数 out_features: 输出向量最后一维的大小（决定内部权重矩阵形状为 out x in）
        # - bias=False: 不使用偏置项 +b，减少参数量且训练更稳定
        # q_proj: 将输入 x (hidden_size) 投影为 Query（n_heads * head_dim）
        self.q_proj = nn.Linear(
            args.hidden_size, args.num_attention_heads * self.head_dim, bias=False
        )
        # k_proj: 将输入 x (hidden_size) 投影为 Key（n_kv_heads * head_dim，GQA 下维度更小以省显存）
        self.k_proj = nn.Linear(
            args.hidden_size, self.num_key_value_heads * self.head_dim, bias=False
        )
        # v_proj: 将输入 x (hidden_size) 投影为 Value（n_kv_heads * head_dim）
        self.v_proj = nn.Linear(
            args.hidden_size, self.num_key_value_heads * self.head_dim, bias=False
        )
        # o_proj: 将多头拼接后的输出 (n_heads * head_dim) 融合投影回 hidden_size
        self.o_proj = nn.Linear(
            args.num_attention_heads * self.head_dim, args.hidden_size, bias=False
        )

        # nn.Dropout(p)：创建随机失活层，仅在 model.train() 训练模式生效，推理模式 model.eval() 自动关闭
        # - 参数 p (args.dropout): 每个元素被随机置 0 的概率，其余元素按 1/(1-p) 放大以保持期望不变
        # attn_dropout: 作用在 Softmax 之后的注意力权重矩阵上，随机遮蔽部分词元连接，防止过拟合
        self.attn_dropout = nn.Dropout(args.dropout)
        # resid_dropout: 作用在 o_proj 输出之后、残差相加之前，正则化分支输出且不破坏主干残差信息流
        self.resid_dropout = nn.Dropout(args.dropout)
        # 保存 dropout 概率值，供 Flash Attention 算子的 dropout_p 参数直接传入使用
        self.dropout = args.dropout

        # hasattr(obj, name)：Python 内置函数，检查对象/模块 obj 是否存在名为 name 的属性或方法，返回 True/False
        # torch.nn.functional 是 PyTorch 的无状态纯函数模块；此处探测 PyTorch>=2.0 是否支持 scaled_dot_product_attention，
        # 并结合配置开关 args.flash_attention 决定是否走 Flash Attention 加速路径（否则退回手写矩阵乘法）
        self.flash_attention = (
            hasattr(torch.nn.functional, "scaled_dot_product_attention")
            and args.flash_attention
        )

    def forward(
        self,
        x: torch.Tensor,
        position_embedding: Tuple[torch.Tensor, torch.Tensor],
        past_key_value: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        use_cache: bool = False,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Optional[Tuple[torch.Tensor, torch.Tensor]]]:
        # 投影，计算QKV
        bsz, seq_len, _ = x.shape
        xq, xk, xv = self.q_proj(x), self.k_proj(x), self.v_proj(x)
        # 把输入拆分为多个头，用View
        xq = xq.view(bsz, seq_len, self.n_local_heads, self.head_dim)
        xk = xk.view(bsz, seq_len, self.num_key_value_heads, self.head_dim)
        xv = xv.view(bsz, seq_len, self.num_key_value_heads, self.head_dim)

        # q和k，使用RoPE（兼容外层已按 start_pos 切片或直接传入完整预计算表两种方式）
        cos, sin = position_embedding
        if cos.shape[0] != seq_len:
            past_len = past_key_value[0].shape[1] if past_key_value is not None else 0
            cos = cos[past_len : past_len + seq_len]
            sin = sin[past_len : past_len + seq_len]
        xq, xk = apply_rotary_pos_emb(xq, xk, cos, sin)

        # 对于k和v，拼接历史缓存并使用repeat(注意kv cache)
        if past_key_value is not None:
            xk = torch.cat([past_key_value[0], xk], dim=1)
            xv = torch.cat([past_key_value[1], xv], dim=1)
        past_kv = (xk, xv) if use_cache else None

        xq, xk, xv = (
            xq.transpose(1, 2),
            repeat_kv(xk, self.n_rep).transpose(1, 2),
            repeat_kv(xv, self.n_rep).transpose(1, 2),
        )

        # 进行attention计算，q@k^T/sqrt(d)
        if (
            self.flash_attention
            and seq_len > 1
            and past_key_value is None
            and (attention_mask is None or torch.all(attention_mask == 1))
        ):
            output = F.scaled_dot_product_attention(
                xq,
                xk,
                xv,
                attn_mask=None,
                dropout_p=self.dropout if self.training else 0.0,
                is_causal=True,
            )
        else:
            scores = (xq @ xk.transpose(-2, -1)) / math.sqrt(self.head_dim)
            scores[:, :, :, -seq_len:] += (
                torch.triu(
                    torch.full((seq_len, seq_len), float("-inf"), device=scores.device),
                    diagonal=1,
                )
                .unsqueeze(0)
                .unsqueeze(0)
            )

            if attention_mask is not None:
                extended_attention_mask = attention_mask.unsqueeze(1).unsqueeze(2)
                extended_attention_mask = (1.0 - extended_attention_mask.float()) * -1e9
                scores = scores.float() + extended_attention_mask

            scores = F.softmax(scores.float(), dim=-1).type_as(xq)
            scores = self.attn_dropout(scores)
            output = scores @ xv

        # 最后拼接头，输出投影，返回
        output = output.transpose(1, 2).reshape(bsz, seq_len, -1)
        output = self.resid_dropout(self.o_proj(output))
        return output, past_kv


class FeedForward(nn.Module):
    # 初始化
    # 升维
    # 降维
    # 门控
    # dropout
    # 激活函数
    def __init__(self, args: MokioMindConfig):
        super().__init__()
        if args.intermediate_size is None:
            intermediate_size = int(args.hidden_size * 8 / 3)
            args.intermediate_size = 64 * ((intermediate_size + 64 - 1) // 64)

        self.up_proj = nn.Linear(args.hidden_size, args.intermediate_size, bias=False)
        self.down_proj = nn.Linear(args.intermediate_size, args.hidden_size, bias=False)
        self.gate_proj = nn.Linear(args.hidden_size, args.intermediate_size, bias=False)
        self.dropout = nn.Dropout(args.dropout)
        self.act_fn = ACT2FN[args.hidden_act]

    def forward(self, x):
        return self.dropout(
            self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
        )


class MokioMindBlock(nn.Module):
    def __init__(self, Layer_id: int, config: MokioMindConfig):
        super().__init__()
        self.num_attention_heads = config.num_attention_heads
        self.hidden_size = config.hidden_size
        self.head_dim = self.hidden_size // self.num_attention_heads
        self.self_attn = Attention(config)
        self.layer_id = Layer_id
        self.input_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = RMSNorm(
            config.hidden_size, eps=config.rms_norm_eps
        )
        self.mlp = FeedForward(config)

    def forward(
        self,
        hidden_states,
        position_embedding,
        past_key_value=None,
        use_cache=False,
        attention_mask=None,
    ):
        residual = hidden_states
        hidden_states, present_key_value = self.self_attn(
            self.input_layernorm(hidden_states),
            position_embedding,
            past_key_value,
            use_cache,
            attention_mask,
        )

        hidden_states = residual + hidden_states
        hidden_states = hidden_states + self.mlp(
            self.post_attention_layernorm(hidden_states)
        )
        return hidden_states, present_key_value


class MokioMindModel(nn.Module):
    def __init__(self, config: MokioMindConfig):
        super().__init__()
        self.config = config
        self.vocab_size, self.num_hidden_layers = (
            config.vocab_size,
            config.num_hidden_layers,
        )

        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        self.dropout = nn.Dropout(config.dropout)
        self.layers = nn.ModuleList(
            [MokioMindBlock(i, config) for i in range(config.num_hidden_layers)]
        )

        self.norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

        # RoPE预计算
        freqs_cos, freqs_sin = precompute_freqs_cis(
            dim=config.hidden_size // config.num_attention_heads,
            end=config.max_position_embeddings,
            rope_base=config.rope_theta,
            rope_scaling=config.rope_scaling,
        )

        self.register_buffer("freqs_cos", freqs_cos, persistent=False)
        self.register_buffer("freqs_sin", freqs_sin, persistent=False)

    def forward(
        self,
        input_ids: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        past_key_values: Optional[
            List[Optional[Tuple[torch.Tensor, torch.Tensor]]]
        ] = None,
        use_cache: bool = False,
        **kwargs,
    ):
        batch_size, seq_len = input_ids.shape

        if hasattr(past_key_values, "layers"):
            past_key_values = None

        past_key_values = past_key_values or [None] * len(self.layers)

        start_pos = (
            past_key_values[0][0].shape[1] if past_key_values[0] is not None else 0
        )

        hidden_states = self.dropout(self.embed_tokens(input_ids))

        position_embedding = (
            self.freqs_cos[start_pos : start_pos + seq_len],
            self.freqs_sin[start_pos : start_pos + seq_len],
        )

        presents = []

        for layer_idx, (layer, past_key_value) in enumerate(
            zip(self.layers, past_key_values)
        ):
            hidden_states, present = layer(
                hidden_states,
                position_embedding,
                past_key_value=past_key_value,
                use_cache=use_cache,
                attention_mask=attention_mask,
            )

            presents.append(present)

        hidden_states = self.norm(hidden_states)

        return hidden_states, presents


class MokioMindForCausalLM(PreTrainedModel, GenerationMixin):
    config_class = MokioMindConfig

    def __init__(self, config: MokioMindConfig):
        self.config = config
        super().__init__(config)
        self.model = MokioMindModel(config)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        # 权重共享
        # 输出层的权重与嵌入层的权重共享，这样可以减少模型参数量，并且在训练过程中，嵌入层和输出层的权重会同时更新，从而提高模型的泛化能力。
        self.model.embed_tokens.weight = self.lm_head.weight

    def forward(
        self,
        input_ids: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        past_key_values: Optional[
            List[Optional[Tuple[torch.Tensor, torch.Tensor]]]
        ] = None,
        use_cache: bool = False,
        logits_to_keep: Union[int, torch.Tensor] = 0,
        labels: Optional[torch.Tensor] = None,
        **args,
    ):
        hidden_states, past_key_values = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            past_key_values=past_key_values,
            use_cache=use_cache,
            **args,
        )

        # logits_to_keep 为整数 k 时只对最后 k 个位置计算 lm_head（节省显存；k=0 时 -0==0 保留全部位置）
        slice_indices = (
            slice(-logits_to_keep, None)
            if isinstance(logits_to_keep, int)
            else logits_to_keep
        )
        logits = self.lm_head(hidden_states[:, slice_indices, :])

        loss = None
        if labels is not None:
            # 自回归错位对齐：用前 T-1 个位置的预测 logits[..., :-1, :] 对齐后 T-1 个目标 token labels[..., 1:]
            shift_logits = logits[..., :-1, :].contiguous()
            shift_labels = labels[..., 1:].contiguous()
            loss = F.cross_entropy(
                shift_logits.view(-1, shift_logits.size(-1)),
                shift_labels.view(-1),
                ignore_index=-100,
            )

        return CausalLMOutputWithPast(
            loss=loss,
            logits=logits,
            past_key_values=past_key_values,
            hidden_states=hidden_states,
        )
