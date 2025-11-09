import torch
import torch.nn as nn
from tqdm import tqdm

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def train_epoch(model, dataloader, optimizer, criterion, clip_value):
    model.train()
    epoch_loss = 0.0

    pbar = tqdm(dataloader, desc="训练 (Training)")

    for batch in pbar:
        # 1. 从 data.py 的 collate_fn 获取数据
        # src 和 tgt 都是 batch_first (N, seq_len)
        src, tgt = batch
        src = src.to(DEVICE)
        tgt = tgt.to(DEVICE)
        # 2. 准备模型输入和标签
        # 你的模型 (model.py) 期望:
        #   - src: (N, src_seq_len)
        #   - tgt: (N, tgt_seq_len) -> 作为 decoder 的输入
        # collate_fn 生成的 tgt 是 [BOS, tok1, ..., tokN, EOS]
        # 模型输入 (tgt_input): [BOS, tok1, ..., tokN] (去掉 EOS)
        tgt_input = tgt[:, :-1]
        # 目标标签 (tgt_label): [tok1, ..., tokN, EOS] (去掉 BOS)
        tgt_label = tgt[:, 1:]
        # 3. 清零梯度
        optimizer.zero_grad()
        # 4. 前向传播
        # 你的 model.py 的 forward(self, src, tgt)
        # 我们传入 src 和 tgt_input
        # output shape: (N, tgt_seq_len_in, tgt_vocab_size)
        logits = model(src, tgt_input)
        # 5. 计算损失
        # logits: (N, T, V) -> (N*T, V)
        # labels: (N, T) -> (N*T)
        loss = criterion(
            logits.reshape(-1, logits.shape[-1]),
            tgt_label.reshape(-1)
        )
        # 6. 反向传播
        loss.backward()
        # 7. 梯度裁剪
        torch.nn.utils.clip_grad_norm_(model.parameters(), clip_value)
        # 8. 更新参数
        optimizer.step()
        epoch_loss += loss.item()
        pbar.set_postfix(loss=loss.item())

    return epoch_loss / len(dataloader)


def evaluate(model, dataloader, criterion):
    model.eval()
    epoch_loss = 0.0
    with torch.no_grad():
        pbar = tqdm(dataloader, desc="评估 (Evaluating)")
        for batch in pbar:
            # 1. 获取数据
            src, tgt = batch
            src = src.to(DEVICE)
            tgt = tgt.to(DEVICE)
            # 2. 准备输入和标签 (同 train_epoch)
            tgt_input = tgt[:, :-1]
            tgt_label = tgt[:, 1:]
            # 3. 前向传播
            logits = model(src, tgt_input)
            # 4. 计算损失
            loss = criterion(
                logits.reshape(-1, logits.shape[-1]),
                tgt_label.reshape(-1)
            )
            epoch_loss += loss.item()
            pbar.set_postfix(loss=loss.item())

    return epoch_loss / len(dataloader)