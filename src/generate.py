import torch
import torch.nn.functional as F
from pathlib import Path
from typing import List, Tuple, Dict, Optional
from .config import Config
from .tokenizers_bpe import BPETokenizer
from .tokenizers_byte import ByteTokenizer
from .model import GPTLM
from glob import glob
import argparse

'''
如何开始对话：
    python -m src.generate --prompt "The future of world" --max_new_tokens 120
    可以随意更换prompt里面的内容，其他部分不变
'''


def _find_ckpt(explicit: str | None = None) -> Path:
    if explicit:
        p = Path(explicit); assert p.exists(), f"ckpt not found: {p}"; return p
    # 1) 先找 last.ckpt
    paths = glob("lightning_logs/**/checkpoints/last.ckpt", recursive=True)
    if paths:
        return Path(sorted(paths, key=lambda p: Path(p).stat().st_mtime)[-1])
    # 2) 再找任意 .ckpt（best-*等）
    any_ckpt = glob("lightning_logs/**/checkpoints/*.ckpt", recursive=True)
    assert any_ckpt, "No checkpoint found under lightning_logs/**/checkpoints/*.ckpt"
    return Path(sorted(any_ckpt, key=lambda p: Path(p).stat().st_mtime)[-1])







# ---------- 重复控制：重复惩罚 & no-repeat n-gram ----------
def apply_repeat_pentalty(logits:torch.Tensor, recent_ids:List[int], penalty:float):
    if penalty is None or penalty == 1.0 or not recent_ids:
        return logits
    uniq = set(int(t) for t in recent_ids)
    for tid in uniq:
        logits[tid] = logits[tid] / penalty # 对每个出现过的 token，将其 logits 除以惩罚因子,以降低该token的评分，也就是概率

    return logits

def banned_tokens_for_ngram(history:List[int], n:int) -> Dict[Tuple[int,...], List[int]]:
    banned = {}
    if n <= 1 or len(history) < n:
        return banned
    # 以滑动窗口的方式遍历所有可能的n-gram 
    for i in range(len(history) - n + 1):
        prev = tuple(history[i: i+n-1]) # n-gram的前n-1个token作为键
        nxt = history[i+n-1] # n-gram的第n个token作为值
        banned.setdefault(prev, []).append(nxt)
    return banned # 字典，键是 (n-1)-gram，值是禁止跟随的 token 列表

def apply_no_repeat_ngram(logits:torch.Tensor, history:List[int], n:int):
    '''
    禁止特定长度的n-gram重复出现
    不是检测已经存在的重复，而是防止未来可能发生的重复
    '''
    if n is None or n <= 1 or len(history) < n-1:
        return logits
    prev = tuple(history[-(n-1):]) # 获取最近的前n-1个token作为前文
    banned = banned_tokens_for_ngram(history, n).get(prev, []) # 查找曾经跟随这个前缀的token
    if not banned:
        return logits
    
    logits = logits.clone()
    logits[banned] = float('-inf') # 禁止这些 token，就是把这些token在预测表里的得分置为负无穷
    return logits

# ---------- 采样 ----------
@torch.no_grad()
def sample_next(logits, temperature = 0.8, top_k = 40, top_p = 0.0):
    x = logits.float()
    if temperature <= 0: # 退化为贪心
        return int(torch.argmax(x))
    
    x = x / temperature # 调节概率分布的尖锐程度
    if top_k and top_k > 0:
        v, _ = torch.topk(x, k = min(top_k, x.size(0)))
        x = torch.where(x < v[-1], torch.full_like(x, float('-inf')), x) # 如果小于第k大的值，使用-inf，如果为假，保持原值x
    
    if top_p and top_p > 0:
        probs = F.softmax(x, dim = -1)
        sprob, sidx = torch.sort(probs, descending=True)
        cdf = torch.cumsum(sprob, dim = -1)
        cut = torch.nonzero(cdf > top_p, as_tuple=False)
        if cut.numel():
            drop = sidx[cut[0,0]+1:]
            x[drop] = float('-inf')
    
    probs = F.softmax(x, dim=-1)
    return int(torch.multinomial(probs, 1))

# ---------- Beam Search ----------
@torch.no_grad()
def beam_search(model, start_ids:List[int], max_new_tokens:int, beam_size:int, alpha:float,
                repeat_penalty:float, ngram_size:int, ctx_len:int) -> List[int]:
    '''
    使用beam search算法生成文本，维护多个候选序列
    每次只对当前序列的最后一个位置进行预测(只取最后一个位置的logits)
    最后一个位置的logits是模型对序列中下一个token的预测分数，一列logits的每一行数值都代表对vocab_size内这个词的评分
    '''
    device = next(model.parameters()).device
    beams = [(start_ids[:]), 0.0] # 初始化beam列表，每个元素是以恶搞元组(Sequence, log_probability)

    for _ in range(max_new_tokens):
        new_beams = [] # 创建新的候选序列列表
        for seq, lp in beams:
            x = torch.tensor([seq[-ctx_len:]], dtype=torch.long, device=device)
            logits = model(x)[0, -1, :] # model(x):输入形状(1, context_length)，输出形状(1, context_length, vocab_size)
                                        # 0:批次中的第一个（也是唯一一个）样本
                                        # -1:序列中的最后一个位置
                                        # ::所有词汇表维度
                                        # 结果形状：(vocab_size,)
            logits = apply_repeat_pentalty(logits, seq[-50:], repeat_penalty) # 对最近出现的token进行惩罚
            logits = apply_no_repeat_ngram(logits, seq, ngram_size) # 防止生成与历史中相同的 n-gram 序列
            logprobs = F.log_softmax(logits, dim = -1)
            topk = torch.topk(logprobs, k = min(beam_size, logprobs.numel()))
            for tid, l in zip(topk.indices.tolist(), topk.values.tolist()):
                new_seq = seq + [tid] # seq是由单词的数字索引构成的，所以tid作为索引可以直接加在末尾
                new_lp = lp + l # 对k条序列的每一条都累积概率
                new_beams.append((new_seq, new_lp))
            
        def score(item):
            s, lp = item
            return lp / (len(s) ** alpha)
        beams = sorted(new_beams, key=score, reverse=True)[:beam_size]
    return beams[0][0] # beams[0] 是得分最高的 (sequence, score) 元组
                       # beams[0][0] 是该元组中的序列部分

@torch.no_grad()
def generate(prompt: str = "The future of world",
             max_new_tokens: int = 80,
             ckpt_path: Optional[str] = None,
             temperature: Optional[float] = None,
             top_k: Optional[int] = None,
             top_p: Optional[float] = None,
             use_beam: Optional[bool] = None,
             beam_size: Optional[int] = None,
             beam_length_penalty: Optional[float] = None,
             repeat_penalty: Optional[float] = None,
             no_repeat_ngram_size: Optional[int] = None) -> str:
    cfg = Config()

    # 允许命令行覆盖 Config
    temperature = cfg.temperature if temperature is None else temperature
    top_k = cfg.top_k if top_k is None else top_k
    top_p = cfg.top_p if top_p is None else top_p
    use_beam = cfg.use_beam if use_beam is None else use_beam
    beam_size = cfg.beam_size if beam_size is None else beam_size
    beam_length_penalty = cfg.beam_length_penalty if beam_length_penalty is None else beam_length_penalty
    repeat_penalty = cfg.repeat_penalty if repeat_penalty is None else repeat_penalty
    no_repeat_ngram_size = cfg.no_repeat_ngram_size if no_repeat_ngram_size is None else no_repeat_ngram_size

    device = "cuda" if (cfg.device == "cuda" and torch.cuda.is_available()) else "cpu"

    # tokenizer
    if cfg.tokenizer == "byte":
        tok = ByteTokenizer()
        vocab_size = tok.vocab_size
    else:
        tok = BPETokenizer(cfg.tok_path)
        vocab_size = tok.vocab_size

    # model & ckpt
    ckpt = _find_ckpt(ckpt_path)
    model = GPTLM(vocab_size, cfg.d_model, cfg.n_layers, cfg.n_heads, cfg.ctx_len,
                  lr=cfg.lr, weight_decay=cfg.weight_decay,
                  warmup_steps=cfg.warmup_steps, max_steps=cfg.steps,
                  weight_tie=cfg.weight_tie, dropout=cfg.dropout).to(device)
    try:
        sd = torch.load(ckpt, map_location=device, weights_only=True)["state_dict"]
    except TypeError:
        sd = torch.load(ckpt, map_location=device)["state_dict"]
        
    model.load_state_dict(sd, strict=True)
    model.eval()

    # encode
    ids = tok.encode(prompt)
    ids = ids[-cfg.ctx_len:]

    # decode
    if use_beam:
        out = beam_search(model, ids, max_new_tokens, beam_size, beam_length_penalty,
                          repeat_penalty, no_repeat_ngram_size, cfg.ctx_len)
        return tok.decode(out)

    out = list(ids)
    for _ in range(max_new_tokens):
        x = torch.tensor([out[-cfg.ctx_len:]], dtype=torch.long, device=device)
        logits = model(x)[0, -1, :]
        logits = apply_repeat_pentalty(logits, out[-50:], repeat_penalty)
        logits = apply_no_repeat_ngram(logits, out, no_repeat_ngram_size)
        nid = sample_next(logits, temperature=temperature, top_k=top_k, top_p=top_p)
        out.append(nid)
    return tok.decode(out)


# ------------------------------ CLI ------------------------------

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=str, default=None, help="Path to .ckpt; if omitted, auto-discover.")
    ap.add_argument("--prompt", type=str, default="The future of AI")
    ap.add_argument("--max_new_tokens", type=int, default=80)

    # 可选覆盖
    ap.add_argument("--temperature", type=float, default=None)
    ap.add_argument("--top_k", type=int, default=None)
    ap.add_argument("--top_p", type=float, default=None)
    ap.add_argument("--use_beam", action="store_true")
    ap.add_argument("--beam_size", type=int, default=None)
    ap.add_argument("--beam_lp", type=float, default=None, help="length penalty alpha")
    ap.add_argument("--repeat_penalty", type=float, default=None)
    ap.add_argument("--no_repeat_ngram_size", type=int, default=None)

    args = ap.parse_args()

    txt = generate(
        prompt=args.prompt,
        max_new_tokens=args.max_new_tokens,
        ckpt_path=args.ckpt,
        temperature=args.temperature,
        top_k=args.top_k,
        top_p=args.top_p,
        use_beam=args.use_beam,
        beam_size=args.beam_size,
        beam_length_penalty=args.beam_lp,
        repeat_penalty=args.repeat_penalty,
        no_repeat_ngram_size=args.no_repeat_ngram_size,
    )
    print(txt)






