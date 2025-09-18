import math
import torch
import torch.nn as nn
import pytorch_lightning as pl
import torch.nn.functional as F

class GPTBlock(nn.Module):
    def __init__(self, d_model, n_heads, expansion = 4, dropout = 0.1):
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.ln2 = nn.LayerNorm(d_model)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, expansion * d_model),
            nn.GELU(),
            nn.Linear(expansion * d_model, d_model),
        )
        self.drop = nn.Dropout(dropout)

    def forward(self, x, attn_mask):
        h = self.ln1(x)
        a, _ = self.attn(h, h, h, need_weights = False ,attn_mask = attn_mask)
        x = x + self.drop(a) # 残差连接，将自注意力机制的输出和原始输入相加
        h2 = self.ln2(x)
        m = self.mlp(h2)
        x = x + self.drop(m)
        return x
    
class GPTLM(pl.LightningModule):
    def __init__(self, vocab_size, d_model, n_layers, n_heads,
                 ctex_len, lr, weight_decay, warmup_steps, max_steps,
                 weight_tie = True, dropout = 0.1):
        super().__init__()
        self.save_hyperparameters()
        self.vocab_size = vocab_size
        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Embedding(ctex_len, d_model)
        self.blocks = nn.ModuleList(
            [GPTBlock(d_model, n_heads, expansion=4, dropout = dropout) for _ in range(n_layers)]
        )
        self.ln_f = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size, bias=False)

        self.weight_tie = weight_tie
        if weight_tie:
            assert self.head.weight.shape == self.tok_emb.weight.shape
    
    def causal_mask(self, T, device):
        m = torch.full((T, T), float("-inf"), device=device)
        m = torch.triu(m, diagonal=1)
        m[m != float("-inf")] = 0.0
        return m
    
    def forward(self, idx):
        batch_size, time_step = idx.shape
        pos = torch.arange(time_step, device=idx.device)
        x = self.tok_emb(idx) + self.pos_emb(pos)[None, :, :]
        attn_mask = self.causal_mask(time_step, idx.device)
        for blk in self.blocks:
            x = blk(x, attn_mask)
        x = self.ln_f(x)
        if self.weight_tie:
            logits = F.linear(x, self.tok_emb.weight)
        else:
            logits = self.head(x) # head也是线性层
        
        return logits
        
    def training_step(self, batch, _):
        x, y = batch # 从批次数据中提取输入和目标,x 是输入序列,y 是目标序列，形状与 x 相同，但内容是 x 向右移动一位
        # x, y一开始形状都是(batch_size, time_step)
        # x经过embedding层之后变成了(batch_size, time_step, d_model)为每个时间步，每条语句上的词都变成了词向量
        logits =self(x) # logits 是未经过 softmax 的原始输出，表示每个位置上每个词汇的得分
                        # logits 的形状是 (batch_size, sequence_length, vocab_size)
        loss = F.cross_entropy(logits.view(-1, logits.size(-1)), y.view(-1)) # y的形状(batch_size, time_step)被重塑为(batch_size * time_step)
        self.log("train_loss", loss, prog_bar=True, on_step=True, on_epoch=False)
        return loss
    
    def validation_step(self, batch, _):
        x, y = batch
        logits = self(x)
        loss = F.cross_entropy(logits.view(-1, logits.size(-1)), y.view(-1))
        self.log("val_loss", loss, prog_bar=True)
    
    def configure_optimizers(self):
        opt = torch.optim.AdamW(self.parameters(), lr = self.hparams.lr, weight_decay=self.hparams.weight_decay)
        # 线性预热和余弦退火
        def lr_lambda(step):
            if step < self.hparams.warmup_steps:
                return (step + 1) / max(1, self.hparams.warmup_steps) # 学习率从0线性增加到基础学习率
            p = (step - self.hparams.warmup_steps) / max(1, self.hparams.max_steps - self.hparams.warmup_steps)
            p = min(1.0, max(0.0, p))
            return 0.5 * (1.0 + math.cos(math.pi * p)) # 学习率从基础学习率缓慢降低到接近 0
        
        sch = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
        return {"optimizer": opt, "lr_scheduler": {"scheduler": sch, "interval": "step"}}
        
        

        
