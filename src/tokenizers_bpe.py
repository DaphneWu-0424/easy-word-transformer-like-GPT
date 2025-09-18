from tokenizers import Tokenizer
from tokenizers.models import BPE
from tokenizers.trainers import BpeTrainer
from tokenizers.pre_tokenizers import ByteLevel
from tokenizers.decoders import ByteLevel as ByteLevelDecoder
from tokenizers.normalizers import NFKC

def train_bpe(corpus_path:str, save_json:str, vocab_size :int = 16000, min_freq:int = 2):
    # tok是一个Tokenizer实例
    tok = Tokenizer(BPE(unk_token="<unk>")) # 任何无法被分词器识别的 token 都会被替换为unk_token对应的ID
    tok.normalizer = NFKC()
    tok.pre_tokenizer = ByteLevel()
    tok.decoder = ByteLevelDecoder()
    trainer = BpeTrainer(
        vocab_size = vocab_size,
        min_frequency = min_freq,
        special_tokens = ["<pad>", "<unk>", "<bos>", "<eos>"]
    )
    tok.train(files=[corpus_path], trainer=trainer)
    tok.save(save_json)

class BPETokenizer:
    def __init__(self, json_path:str):
        # 从json文件加载训练好的分词器
        self.tok = Tokenizer.from_file(json_path)

        # 获取特殊标记的ID
        self.id_pad = self.tok.token_to_id("<pad>")
        self.id_bos = self.tok.token_to_id("<bos>")
        self.id_eos = self.tok.token_to_id("<eos>")

        # 获取词汇表大小
        self.vocab_size = self.tok.get_vocab_size()
    
    def encode(self, text:str, add_bos = False, add_eos = False):
        # 使用分词器编码文本
        ids = self.tok.encode(text).ids

        if add_bos:
            ids = [self.id_bos] + ids
        
        if add_eos:
            ids = ids + [self.id_eos]

        return ids
    
    def decode(self, ids):
        return self.tok.decode(ids, skip_special_tokens = True)
