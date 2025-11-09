import torch
import torch.nn as nn
import torch.optim as optim
import math
import time
import os
import random
import numpy as np
import matplotlib.pyplot as plt

# 导入你原来的模型
from src.model import Transformer

# 导入数据处理和训练循环
from src.data import my_tokenizer, DataLoaderHelper
from src.utils import train_epoch, evaluate

# 导入 config
from config import Config
import warnings
# 忽略警告输出
warnings.filterwarnings("ignore")
# 正常显示中外文
plt.rcParams["font.sans-serif"] = ["SimHei"]
# 显示负号
plt.rcParams["axes.unicode_minus"] = False


# -----------------------------------------------------------------------------
# 设置 (Setup)
# -----------------------------------------------------------------------------
def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


# 加载配置
config = Config()
set_seed(42)
DEVICE = config.device
print(f"Using device: {DEVICE}")
print("--- 正在运行: 消融实验 (n_heads = 8) ---")
print(f"--- (基准 d_model={config.d_model}, 基准 n_layers={config.num_encoder_layers}) ---")

# -----------------------------------------------------------------------------
# 1. 加载数据和 Tokenizers
# -----------------------------------------------------------------------------
print("--- 步骤 1: 加载 Spacy Tokenizers ---")
tokenizer = my_tokenizer()

data_helper = DataLoaderHelper(
    train_file_paths=config.train_corpus_file_paths,
    tokenizer=tokenizer,
    min_freq=config.min_freq,
    vocab_cache_path=config.vocab_cache_path
)

train_loader, val_loader, test_loader = data_helper.load_train_val_test_data(
    train_paths=config.train_corpus_file_paths,
    val_paths=config.val_corpus_file_paths,
    test_paths=config.test_corpus_file_paths,
    batch_size=config.batch_size,
    train_cache=config.train_data_cache_path,
    val_cache=config.val_data_cache_path,
    test_cache=config.test_data_cache_path
)

PAD_IDX = data_helper.PAD_IDX
SRC_VOCAB_SIZE = len(data_helper.de_vocab)
TGT_VOCAB_SIZE = len(data_helper.en_vocab)

# -----------------------------------------------------------------------------
# 2. 初始化模型、损失函数和优化器
# -----------------------------------------------------------------------------
print(f"--- 步骤 4: 初始化模型 (n_heads = 8) ---")

NEW_N_HEADS = 8
print(f"--- (覆盖) 基准头数: {config.num_head} -> 实验头数: {NEW_N_HEADS} ---")

model = Transformer(
    src_vocab_size=SRC_VOCAB_SIZE,
    tgt_vocab_size=TGT_VOCAB_SIZE,
    d_model=config.d_model,
    n_layers=config.num_encoder_layers,
    n_heads=NEW_N_HEADS,
    d_ff=config.dim_feedforward,
    dropout=config.dropout,
    max_len=5000,
    use_pe=True  # 保持位置编码开启
).to(DEVICE)


# 参数统计
def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


print(f'模型参数量 (h=8): {count_parameters(model):,}')

criterion = nn.CrossEntropyLoss(ignore_index=PAD_IDX)
optimizer = optim.AdamW(model.parameters(), lr=config.learning_rate,
                        betas=(config.beta1, config.beta2), eps=config.epsilon)
scheduler = optim.lr_scheduler.ReduceLROnPlateau(
    optimizer, 'min', patience=1, factor=0.5, verbose=True
)

# -----------------------------------------------------------------------------
# 3. 主训练循环
# -----------------------------------------------------------------------------
print("--- 步骤 5: 开始训练 (h=8) ---")
train_losses = []
val_losses = []
best_val_loss = float('inf')


model_save_path = os.path.join(config.model_save_dir, "transformer_best_h8.pt")

for epoch in range(1, config.epochs + 1):
    start_time = time.time()
    print(f"\n[h=8] Epoch: {epoch}/{config.epochs}")

    train_loss = train_epoch(model, train_loader, optimizer, criterion, config.clip_value)
    val_loss = evaluate(model, val_loader, criterion)

    end_time = time.time()
    epoch_mins, epoch_secs = divmod(end_time - start_time, 60)

    train_losses.append(train_loss)
    val_losses.append(val_loss)

    print(f"时间: {epoch_mins:.0f}m {epoch_secs:.0f}s")
    print(f"\t训练 Loss (h=8): {train_loss:.4f} | 训练 PPL: {math.exp(train_loss):.4f}")
    print(f"\t验证 Loss (h=8): {val_loss:.4f} | 验证 PPL: {math.exp(val_loss):.4f}")

    scheduler.step(val_loss)

    if val_loss < best_val_loss:
        best_val_loss = val_loss
        torch.save(model.state_dict(), model_save_path)
        print(f"\t -> (h=8) 模型已保存至: {model_save_path}")

# -----------------------------------------------------------------------------
# 4. 可视化
# -----------------------------------------------------------------------------
print("--- 步骤 6: 绘制训练曲线 (h=8) ---")
plt.figure(figsize=(10, 6))
plt.plot(train_losses, label="训练 Loss (h=8)")
plt.plot(val_losses, label="验证 Loss (h=8)")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.legend()
plt.title("Transformer 消融实验 (Heads=8) Loss 曲线")


plt.savefig(os.path.join(config.results_dir, "training_curve_h8.png"))
print(f"训练曲线图已保存至: {config.results_dir}/training_curve_h8.png")

print("消融实验 (h=8) 完成。")