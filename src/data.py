import torch
from torch.utils.data import Dataset, DataLoader
import pytorch_lightning as pl
from typing import Sequence

class LMBlockDataset(Dataset):
    '''
    将一整段已经编码的token序列切成固定长度的(x, y)训练样本
    这里不做padding 
    '''
    def __init__(self, ids:Sequence[int], ctx:int):
        super().__init__()
        self.ids = torch.tensor(ids, dtype=torch.long)
        self.ctx = int(ctx)
        assert self.ctx > 0, "ctx must be > 0"
    
    def __len__(self): # 返回这段序列开始位置的索引
        return max(0, self.ids.numel() - self.ctx - 1)
    
    def __getitem__(self, i):
        x = self.ids[i : i + self.ctx]
        y = self.ids[i+1 : i + self.ctx + 1]
        return x, y


class LMDataModule(pl.LightningDataModule):
    '''
    DataModule:按9:1切分训练集和验证集，并且各自构造dataloader
    '''
    def __init__(self, ids:Sequence[int], ctx_len:int, batch_size:int, num_workers:int = 0):
        super().__init__()
        self.ctx_len = ctx_len
        self.batch_size = batch_size
        self.num_workers = num_workers

        n = int(0.9 * len(ids))
        self.train_ids = list(ids[:n])
        self.val_ids = list(ids[n:])
    
    def train_dataloader(self):
        ds = LMBlockDataset(self.train_ids, self.ctx_len)
        return DataLoader(
            ds,
            batch_size=self.batch_size,
            shuffle=True,
            drop_last=True,
            num_workers=self.num_workers,
            pin_memory=True,
        )
    
    def val_dataloader(self):
        ds = LMBlockDataset(self.val_ids, self.ctx_len)
        return DataLoader(
            ds,
            batch_size=self.batch_size,
            shuffle=False,
            drop_last=False,
            num_workers=self.num_workers,
            pin_memory=True,
        )