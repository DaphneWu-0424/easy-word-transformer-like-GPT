from typing import List

SPECIALS = ["<pad>", "<bos>", "<eos>"] # 特殊标记
PAD, BOS, EOS = range(3) # 特殊标记对应的索引

class ByteTokenizer:
    def __init__(self):
        self.offset = len(SPECIALS)
        self.vocab_size = self.offset + 256
        self.id_bos = 1
        self.id_eos = 2
    
    def encode(self, text:str, add_bos = False, add_eos = False) -> List[int]:
        b = text.encode("utf-8", errors="replace")
        ids = [self.offset + x for x in b]
        if add_bos:
            ids = [self.id_bos] + ids # 在序列最前面加bos
        
        if add_eos:
            ids = ids + [self.id_eos] # 在序列最后面加eos
        return ids
    
    def decode(self, ids:List[int]) -> str:
        out = bytearray()
        for i in ids:
            if i >= self.offset:
                out.append(i - self.offset)
        
        return bytes(out).decode("utf-8", errors="replace")
        
