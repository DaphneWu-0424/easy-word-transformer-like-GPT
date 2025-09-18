import pytorch_lightning as pl
from pathlib import Path
from .config import Config
from .tokenizers_bpe import BPETokenizer, train_bpe
from .tokenizers_byte import ByteTokenizer
from .data import LMDataModule
from .model import GPTLM
import torch
from pytorch_lightning.callbacks import ModelCheckpoint

def main():
    cfg = Config()
    torch.manual_seed(cfg.seed)
    text = Path(cfg.data_path).read_text(encoding="utf-8")

    ckpt_cb = ModelCheckpoint(
        save_last=True,
        save_top_k=1,
        monitor="val_loss",
        mode = "min",
        filename="best-{val_loss:.3f}-{step}"
    )

    if cfg.tokenizer == 'byte':
        tok = ByteTokenizer()
        ids = tok.encode(text)
        vocab_size = tok.vocab_size
    
    else:
        if not Path(cfg.tok_path).exists():
            print("[BPE] training tokenizer...")
            train_bpe(cfg.data_path, cfg.tok_path, cfg.bpe_vocab_size, cfg.bpe_min_freq)
        tok = BPETokenizer(cfg.tok_path)
        ids = tok.encode(text)
        vocab_size = tok.vocab_size
    
    dm = LMDataModule(ids, cfg.ctx_len, cfg.batch_size)
    model = GPTLM(vocab_size, cfg.d_model, cfg.n_layers, cfg.n_heads,
                  cfg.ctx_len, cfg.lr, cfg.weight_decay,
                  cfg.warmup_steps, cfg.steps, cfg.weight_tie, cfg.dropout)
    trainer = pl.Trainer(
        max_steps=cfg.steps,
        accelerator="gpu" if(cfg.device == "cuda" and torch.cuda.is_available()) else "cpu",
        devices=1,
        precision="16-mixed" if torch.cuda.is_available() else None,
        gradient_clip_val=cfg.max_grad_norm,
        log_every_n_steps=10,
        val_check_interval=cfg.eval_every,
        num_sanity_val_steps=0,
        limit_val_batches=200,
        callbacks=[ckpt_cb]

    )
    trainer.fit(model, 
                datamodule=dm,
                ckpt_path=r"lightning_logs\version_3\checkpoints\last.ckpt")


if __name__ == "__main__":
    main()