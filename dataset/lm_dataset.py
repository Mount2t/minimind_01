# 导入 PyTorch 数据集基类 Dataset，所有自定义数据集都必须继承它并实现 __len__ 和 __getitem__
from torch.utils.data import Dataset
# 导入 PyTorch 核心库，用于将列表转换为张量 (torch.tensor) 及指定数据类型 (torch.long)
import torch
# 导入操作系统接口模块，用于设置环境变量
import os
# 导入随机数模块（供后续数据增强或随机采样扩展使用）
import random
# 从 HuggingFace datasets 库导入 load_dataset，支持基于 Arrow 内存映射的大文件惰性加载
from datasets import load_dataset

# 设置环境变量禁用 HuggingFace Rust 分词器的内部多线程并行，防止与 PyTorch DataLoader(num_workers>0) 多进程冲突产生死锁
os.environ["TOKENIZERS_PARALLELISM"] = "false"


# 定义预训练数据集类，继承自 torch.utils.data.Dataset
class PretrainDataset(Dataset):
    def __init__(self, data_path, tokenizer, max_length=512):
        """
        初始化预训练数据集。
        - data_path: JSON/JSONL 数据集文件路径（支持单个路径字符串或路径列表）
        - tokenizer: HuggingFace 分词器实例，需包含 bos_token_id、eos_token_id、pad_token_id
        - max_length: 每条样本最终输出的固定 token 序列总长度（默认 512，含首尾特殊 token 与 padding）
        """
        # 调用父类 Dataset 的初始化方法
        super().__init__()
        # 保存分词器实例，供 __getitem__ 中将文本编码为 token ID 使用
        self.tokenizer = tokenizer
        # 保存单条样本的最大序列长度上限
        self.max_length = max_length
        # 调用 load_dataset 按 JSON/JSONL 格式惰性加载数据：
        # - "json": 指定数据格式解析器（兼容 .json 和每行一条 JSON 的 .jsonl 文件）
        # - data_files=data_path: 指定本地数据文件路径
        # - split="train": 直接返回 Dataset 对象而非 DatasetDict 字典，底层按需读取磁盘不撑爆内存
        self.samples = load_dataset("json", data_files=data_path, split="train")

    def __len__(self):
        # Dataset 必须实现的方法：返回数据集样本总条数，供 DataLoader 计算每个 epoch 的总步数
        return len(self.samples)

    def __getitem__(self, index):
        # Dataset 必须实现的方法：根据整数索引 index 取出单条原始样本字典（例如 {"text": "..."}）
        sample = self.samples[index]

        # 调用 tokenizer 将文本字符串转换为 token ID 列表：
        # - str(sample["text"]): 取出 "text" 字段并强转为 str，防止遇到数字或空值报错
        # - add_special_tokens=False: 禁止分词器自动添加特殊符号（注意是复数 tokens），后面手动统一拼接 BOS 和 EOS
        # - max_length=self.max_length - 2: 预留首尾 2 个位置给 bos_token_id 和 eos_token_id，确保拼完总长不超过 self.max_length
        # - truncation=True: 当文本超过 max_length - 2 时自动截断，防止序列超长导致组 batch 失败
        # - .input_ids: 从分词器返回的 BatchEncoding 对象中提取纯整数列表 List[int]
        tokens = self.tokenizer(
            str(sample["text"]),
            add_special_tokens=False,
            max_length=self.max_length - 2,
            truncation=True,
        ).input_ids

        # 在序列开头拼上句子起始符 [BOS]，在末尾拼上句子结束符 [EOS]，让模型学会句子的开始与停止时机
        tokens = [self.tokenizer.bos_token_id] + tokens + [self.tokenizer.eos_token_id]

        # 右侧补齐 (Right Padding)：若当前长度不足 self.max_length，则在末尾补足 (max_length - len(tokens)) 个 pad_token_id
        input_ids = tokens + [self.tokenizer.pad_token_id] * (
            self.max_length - len(tokens)
        )

        # 将 Python 整数列表转为 1 维 PyTorch 长整型张量 (dtype=torch.long / int64)，nn.Embedding 和交叉熵损失均要求输入为 long 类型
        input_ids = torch.tensor(input_ids, dtype=torch.long)

        # 深拷贝一份 input_ids 作为训练目标标签 labels（必须用 .clone() 开辟新内存，否则下面原地修改会把 input_ids 一起改掉）
        labels = input_ids.clone()

        # 将所有填充位置 (pad_token_id) 的标签值设为 -100：
        # PyTorch 的 CrossEntropyLoss 默认 ignore_index=-100，计算 loss 时会自动跳过 -100 的位置，避免模型在无意义的填充符上产生梯度
        labels[labels == self.tokenizer.pad_token_id] = -100

        # 生成注意力掩码 attention_mask：非 pad 位置为 True，pad 位置为 False，再用 .long() 转为 1（真实词）和 0（填充词）的长整型张量
        attention_mask = (input_ids != self.tokenizer.pad_token_id).long()

        # 返回包含固定长度张量的字典，DataLoader 会自动将多条样本堆叠为形状 (batch_size, max_length) 的批次字典
        return {
            "input_ids": input_ids,            # 模型输入 token ID，形状: (max_length,)
            "attention_mask": attention_mask,  # Padding 掩码 (1=有效, 0=填充)，形状: (max_length,)
            "labels": labels,                  # 监督标签 (填充处为 -100)，形状: (max_length,)
        }
