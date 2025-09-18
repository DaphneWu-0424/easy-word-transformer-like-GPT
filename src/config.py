from dataclasses import dataclass

@dataclass
class Config:
    # data
    data_path:str = 'data/corpus.txt'
    tokenizer:str = 'byte' # 分词器类型：byte or bpe
    tok_path:str = 'tokenizer.json' # BPE分词器保存路径

    # model
    d_model: int = 512  # 词向量特征维度
    n_layers: int = 6  # transformer层数
    n_heads: int = 8  # 注意力头数
    expansion: int = 4  # FFN扩展因子
    dropout: float = 0.1  # dropout率
    ctx_len: int = 256 # 上下文长度
    weight_tie: bool = True # 是否共享embedding和输出的权重，True代表词汇表中第 i 个词的输入嵌入向量，就是输出层中预测该词概率的权重向量

    # train
    seed :int = 1337
    batch_size: int = 32
    steps: int = 50000
    lr:float = 3e-4
    weight_decay:float = 0.01 # 权重衰减
    warmup_steps:int = 2500 # 预热步数
    max_grad_norm:float = 1.0
    eval_every:int = 500
    device: str = 'cuda'

    # BPE
    bpe_vocab_size: int = 16000 # BPE词汇表（频繁出现的字节对）大小
    bpe_min_freq: int = 2 # BPE最小词频(只有出现次数超过此阈值的字节对才会被考虑合并)

    # generation
    temperature: float = 0.7  # 温度参数
    top_k: int = 50 # top-k采样参数
    top_p: float = 0.95 # top-p采样参数
    repeat_penalty: float = 1.1 # 重复惩罚因子
    no_repeat_ngram_size: int = 4 # 完全禁止特定长度的 n-gram 重复出现

    # beam search
    use_beam:bool = False
    beam_size: int = 5
    beam_length_penalty: float = 0.6 # α，越大越鼓励长句
    

