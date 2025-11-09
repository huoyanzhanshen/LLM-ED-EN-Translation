from collections import Counter
import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader, Dataset
import spacy
from tqdm import tqdm
import os  # 确保导入 os


# 确保 spacy 模型已下载:
# python -m spacy download de_core_news_sm
# python -m spacy download en_core_web_sm

def my_tokenizer():
    tokenizer = {}
    try:
        de_tokenizer = spacy.load('de_core_news_sm')
        en_tokenizer = spacy.load('en_core_web_sm')
    except IOError:
        print("错误: 找不到 Spacy 模型。")
        print("请运行 'python -m spacy download de_core_news_sm' 和 'python -m spacy download en_core_web_sm'")
        exit()
    tokenizer['de'] = (lambda s: [token.text for token in de_tokenizer(s)])
    tokenizer['en'] = (lambda s: [token.text for token in en_tokenizer(s)])
    return tokenizer


class Vocab():
    def __init__(self, counter=None, specials=None, min_freq=1):
        if specials is None:
            specials = ['<unk>', '<pad>', '<bos>', '<eos>']
        self.specials = specials
        self.stoi = {k: v for k, v in zip(specials, range(len(specials)))}
        self.itos = specials[:]

        for c in counter.most_common():
            if c[1] >= min_freq:
                self.itos.append(c[0])
                self.stoi[c[0]] = len(self.itos) - 1

    def __getitem__(self, token):
        return self.stoi.get(token, self.stoi.get(self.itos[0]))  # 默认为 <unk>

    def __len__(self):
        return len(self.itos)


def build_vocab(tokenizer, filepath, specials=None, min_freq=1):
    counter = Counter()
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"找不到词汇表构建文件: {filepath}。请确保 data 目录正确，并已运行 data.py 脚本。")
    with open(filepath, 'r', encoding='utf-8') as f:
        pbar = tqdm(f, desc=f"  -> 逐行读取 {os.path.basename(filepath)}")
        i = 0
        for string_ in f:
            print(i)
            i += 1
            counter.update(tokenizer(string_))
    print(f"--- 词汇表 {os.path.basename(filepath)} 构建完成。")
    return Vocab(counter, specials, min_freq)


class EnglishGermanDataset(Dataset):
    def __init__(self, filepaths, de_vocab, en_vocab, tokenizer, cache_path):
        self.tokenizer = tokenizer
        self.de_vocab = de_vocab
        self.en_vocab = en_vocab

        # 1. 检查缓存是否存在
        if os.path.exists(cache_path):
            print(f"  -> 正在从缓存加载已处理数据: {os.path.basename(cache_path)}")
            try:
                self.data = torch.load(cache_path)
                print("  -> 数据加载成功。")
            except Exception as e:
                print(f"  -> 加载数据缓存失败 ({e})。将重新处理...")
                os.remove(cache_path)  # 删除损坏的缓存
                self._create_and_cache_data(filepaths, cache_path)
        else:
            # 2. 如果不存在，创建并缓存
            print(f"  -> 数据缓存未找到: {os.path.basename(cache_path)}。正在处理新数据")
            self._create_and_cache_data(filepaths, cache_path)


    def _create_and_cache_data(self, filepaths, cache_path):
        # (这就是你原来的 _data_process)
        self.data = self._data_process(filepaths)
        print(f"  -> 正在保存数据到缓存: {cache_path}")
        try:
            torch.save(self.data, cache_path)
            print("  -> 数据保存成功。")
        except Exception as e:
            print(f"  -> 警告：保存数据缓存失败 ({e})")

    def _data_process(self, filepaths):
        raw_de_iter = iter(open(filepaths[0], 'r', encoding='utf-8'))
        raw_en_iter = iter(open(filepaths[1], 'r', encoding='utf-8'))
        data = []


        pbar_desc = f"  -> 预处理 {os.path.basename(filepaths[0])}/{os.path.basename(filepaths[1])}"
        pbar = tqdm(zip(raw_de_iter, raw_en_iter), desc=pbar_desc)

        for (raw_de, raw_en) in pbar:
            de_tensor_ = torch.tensor([self.de_vocab[token] for token
                                       in self.tokenizer['de'](raw_de.rstrip("\n"))], dtype=torch.long)
            en_tensor_ = torch.tensor([self.en_vocab[token] for token
                                       in self.tokenizer['en'](raw_en.rstrip("\n"))], dtype=torch.long)
            data.append((de_tensor_, en_tensor_))
        return data


    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        return self.data[idx]


class DataLoaderHelper:
    def __init__(self, train_file_paths, tokenizer, min_freq, vocab_cache_path, specials=None):
        """
        初始化 DataLoaderHelper，包含词汇表缓存逻辑。
        """
        if specials is None:
            specials = ['<unk>', '<pad>', '<bos>', '<eos>']
        self.tokenizer = tokenizer

        print("--- 步骤 2: 检查/加载词汇表 ---")

        # 检查缓存文件是否存在
        if os.path.exists(vocab_cache_path):
            # 1. 如果存在，直接加载 (速度快)
            print(f"  -> 正在从缓存加载词汇表: {vocab_cache_path}")
            try:
                vocab_data = torch.load(vocab_cache_path)
                self.de_vocab = vocab_data['de_vocab']
                self.en_vocab = vocab_data['en_vocab']
                print("  -> 词汇表加载成功。")
            except Exception as e:
                print(f"  -> 加载缓存失败 ({e})。将重新构建...")
                os.remove(vocab_cache_path)  # 删除损坏的缓存
                self._build_and_cache_vocab(train_file_paths, specials, min_freq, vocab_cache_path)

        else:
            # 2. 如果不存在，构建并缓存 (速度慢)
            print(f"  -> 缓存未找到。正在构建新词汇表")
            self._build_and_cache_vocab(train_file_paths, specials, min_freq, vocab_cache_path)

        # --- 后续逻辑保持不变 ---
        self.PAD_IDX = self.en_vocab['<pad>']
        self.BOS_IDX = self.en_vocab['<bos>']
        self.EOS_IDX = self.en_vocab['<eos>']
        print(f"源 (DE) 词汇表大小: {len(self.de_vocab)}")
        print(f"目标 (EN) 词汇表大小: {len(self.en_vocab)}")
        print(f"PAD={self.PAD_IDX}, BOS={self.BOS_IDX}, EOS={self.EOS_IDX}")

    def _build_and_cache_vocab(self, train_file_paths, specials, min_freq, vocab_cache_path):
        """
        构建词汇表并将其保存到缓存。
        """
        self.de_vocab = build_vocab(self.tokenizer['de'], train_file_paths[0], specials, min_freq)
        self.en_vocab = build_vocab(self.tokenizer['en'], train_file_paths[1], specials, min_freq)

        # 构建完成后，保存到文件
        print(f"  -> 正在保存词汇表到缓存: {vocab_cache_path}")
        try:
            torch.save({
                'de_vocab': self.de_vocab,
                'en_vocab': self.en_vocab
            }, vocab_cache_path)
            print("  -> 词汇表保存成功。")
        except Exception as e:
            print(f"  -> 警告：保存词汇表缓存失败 ({e})")
    def generate_batch(self, data_batch):
        de_batch, en_batch = [], []
        for (de_item, en_item) in data_batch:
            # 德语 (src) - 不需要 BOS/EOS
            de_batch.append(de_item)

            # 英语 (tgt) - 需要 BOS 和 EOS
            en = torch.cat([torch.tensor([self.BOS_IDX]), en_item, torch.tensor([self.EOS_IDX])])
            en_batch.append(en)

        de_batch = pad_sequence(de_batch, batch_first=True, padding_value=self.PAD_IDX)
        en_batch = pad_sequence(en_batch, batch_first=True, padding_value=self.PAD_IDX)

        # 返回 (src, tgt)
        return de_batch, en_batch

    def load_train_val_test_data(self, train_paths, val_paths, test_paths, batch_size,
                                 train_cache, val_cache, test_cache):

        print("--- 步骤 3: 检查/加载已处理数据 (Dataset) ---")

        # 把 cache_path 传递给 Dataset 构造函数
        train_dataset = EnglishGermanDataset(train_paths, self.de_vocab, self.en_vocab,
                                             self.tokenizer, train_cache)
        val_dataset = EnglishGermanDataset(val_paths, self.de_vocab, self.en_vocab,
                                           self.tokenizer, val_cache)
        test_dataset = EnglishGermanDataset(test_paths, self.de_vocab, self.en_vocab,
                                            self.tokenizer, test_cache)

        print("--- 步骤 3.5: 创建 DataLoaders ---")
        train_iter = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, collate_fn=self.generate_batch)
        val_iter = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, collate_fn=self.generate_batch)
        test_iter = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, collate_fn=self.generate_batch)

        return train_iter, val_iter, test_iter

    # --- LLMende 的掩码创建函数 ---
    def generate_square_subsequent_mask(self, sz, device):
        mask = (torch.triu(torch.ones((sz, sz), device=device)) == 1).transpose(0, 1)
        mask = mask.float().masked_fill(mask == 0, float('-inf')).masked_fill(mask == 1, float(0.0))
        return mask

    def create_mask(self, src, tgt, device='cpu'):
        # 假设 batch_first=True
        src_seq_len = src.shape[1]
        tgt_seq_len = tgt.shape[1]


        src_padding_mask = (src == self.PAD_IDX)  # Shape: [N, src_len]
        # model.py 期望 [N, 1, 1, src_len]
        src_padding_mask = src_padding_mask.unsqueeze(1).unsqueeze(2)

        tgt_padding_mask = (tgt == self.PAD_IDX)  # Shape: [N, tgt_len]

        tgt_look_ahead_mask = torch.tril(torch.ones((tgt_seq_len, tgt_seq_len), device=device)).bool()

        # 合并目标掩码
        # [N, 1, tgt_len] & [1, tgt_len, tgt_len]
        tgt_mask = (tgt_padding_mask.unsqueeze(1)) & (tgt_look_ahead_mask.unsqueeze(0))
        # 你的模型期望 [N, 1, tgt_len, tgt_len]

        return src_padding_mask, tgt_mask