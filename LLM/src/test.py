import torch
import torch.nn as nn
import os
import spacy

# 导入你的模型、配置和数据处理工具
from src.model import Transformer
from config import Config
from src.data import my_tokenizer, Vocab  # 确保 Vocab 类被导入

# -----------------------------------------------------------------------------
# 1. 加载配置、Tokenizers 和词汇表
# -----------------------------------------------------------------------------
print("--- 步骤 1: 加载配置和 Tokenizers... ---")
config = Config()
DEVICE = config.device
tokenizer = my_tokenizer()

# 加载缓存的词汇表 (必须是重新训练后生成的)
print(f"--- 步骤 2: 加载词汇表: {config.vocab_cache_path} ---")
if not os.path.exists(config.vocab_cache_path):
    print(f"错误: 找不到词汇表缓存 {config.vocab_cache_path}")
    print("请先成功运行 train.py 来生成词汇表。")
    exit()

vocab_data = torch.load(config.vocab_cache_path, map_location=DEVICE)
de_vocab = vocab_data['de_vocab']
en_vocab = vocab_data['en_vocab']

# 获取特殊 Token ID (现在 PAD=0, UNK=1, BOS=2, EOS=3)
PAD_IDX = en_vocab['<pad>']
SOS_IDX = en_vocab['<bos>']
EOS_IDX = en_vocab['<eos>']
SRC_VOCAB_SIZE = len(de_vocab)
TGT_VOCAB_SIZE = len(en_vocab)

print(f"PAD={PAD_IDX}, SOS={SOS_IDX}, EOS={EOS_IDX}")
print(f"DE Vocab={SRC_VOCAB_SIZE}, EN Vocab={TGT_VOCAB_SIZE}")

# -----------------------------------------------------------------------------
# 2. 初始化模型并加载权重
# -----------------------------------------------------------------------------
print(f"--- 步骤 3: 初始化模型 (d_model={config.d_model}, layers={config.num_encoder_layers}) ---")
model = Transformer(
    src_vocab_size=SRC_VOCAB_SIZE,
    tgt_vocab_size=TGT_VOCAB_SIZE,
    d_model=config.d_model,
    n_layers=config.num_encoder_layers,  # 假设
    n_heads=config.num_head,
    d_ff=config.dim_feedforward,
    dropout=config.dropout,
    max_len=5000
)

# 加载训练好的权重
model_save_path = os.path.join(config.model_save_dir, "transformer_best.pt")
print(f"--- 步骤 4: 加载模型权重: {model_save_path} ---")
if not os.path.exists(model_save_path):
    print(f"错误: 找不到模型权重 {model_save_path}")
    print("请确保你已经成功训练了模型。")
    exit()

try:
    model.load_state_dict(torch.load(model_save_path, map_location=DEVICE))
except Exception as e:
    print(f"加载模型权重失败: {e}")
    print("这通常发生在模型参数 (config.py) 与保存的权重不匹配时。")
    exit()

model.to(DEVICE)
model.eval()  # 切换到评估模式
print("--- 步骤 5: 模型加载成功! ---")


# -----------------------------------------------------------------------------
# 3. 翻译预测函数 (核心)
# -----------------------------------------------------------------------------
def translate_sentence(model, src_sentence, de_vocab, en_vocab, tokenizer, device, max_len=100):
    """
    执行翻译 (德语 -> 英语)
    """
    # 1. Tokenize (Spacy)
    src_tokens = tokenizer['de'](src_sentence.lower())
    # 2. 转换 ID
    src_ids = [de_vocab['<bos>']] + [de_vocab[token] for token in src_tokens] + [de_vocab['<eos>']]
    # 3. 创建源张量
    # shape: [1, src_len]
    src_tensor = torch.tensor(src_ids).unsqueeze(0).to(device)
    # 4. 创建源掩码 (使用模型内置的, PAD_IDX=0)
    src_mask = model.make_src_mask(src_tensor, pad_idx=PAD_IDX)
    # 5. 运行 Encoder
    with torch.no_grad():
        encoder_output = model.encoder(src_tensor, src_mask)
    # 6. 解码器循环 (自回归)
    # 从 [SOS] token 开始
    tgt_ids = [SOS_IDX]
    for i in range(max_len):
        # shape: [1, current_len]
        tgt_tensor = torch.tensor(tgt_ids).unsqueeze(0).to(device)
        # 7. 创建目标掩码 (用于防止看未来)
        tgt_mask = model.make_tgt_mask(tgt_tensor, pad_idx=PAD_IDX)
        # 8. 运行解码器和线性层
        with torch.no_grad():
            decoder_output = model.decoder(tgt_tensor, encoder_output, src_mask, tgt_mask)
            logits = model.final_linear(decoder_output)
        # 9. 获取最后一个词的预测
        # logits shape: [1, current_len, vocab_size]
        pred_id = logits.argmax(dim=-1)[:, -1].item()
        # 10. 追加预测
        tgt_ids.append(pred_id)
        # 11. 如果是 EOS，则停止
        if pred_id == EOS_IDX:
            break
    # 12. 转换回 Token
    # en_vocab.itos 是一个 list (index -> string)
    tgt_tokens = [en_vocab.itos[i] for i in tgt_ids]
    # 13. 组合成句子 (跳过 <bos> 和 <eos>)
    translation = " ".join(tgt_tokens[1:-1])
    return translation, tgt_tokens
# -----------------------------------------------------------------------------
# 4. 运行预测
# -----------------------------------------------------------------------------
if __name__ == "__main__":
    # 准备几个示例句子
    test_sentences = [
        "Das ist ein Test.",
        "Wie geht es Ihnen?",
        "Ich komme aus Deutschland.",
        "Vielen Dank für Ihre Hilfe."
    ]

    for sentence in test_sentences:
        translation, tokens = translate_sentence(model, sentence, de_vocab, en_vocab, tokenizer, DEVICE)
        print("-" * 30)
        print(f"德语 (DE): {sentence}")
        print(f"英语 (EN): {translation}")
        # print(f"Tokens: {tokens}") # (用于调试)

    # 交互式循环
    print("\n" + "=" * 30)
    print("准备就绪。")
    while True:
        src_sentence = input("\n请输入德语 (Enter German) (输入 'q' 退出): ")
        if src_sentence.lower() == 'q':
            break

        translation, _ = translate_sentence(model, src_sentence, de_vocab, en_vocab, tokenizer, DEVICE)
        print(f"英语 (EN): {translation}")