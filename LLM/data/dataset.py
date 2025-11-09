from datasets import load_dataset
import os

# -------------------------- 配置参数 --------------------------
DATASET_NAME = "iwslt2017"  # 数据集名称
LANGUAGE_PAIR = "iwslt2017-en-de"
OUTPUT_DIR = "./data"  # 输出文件夹
SEED = 42  # 随机种子（用于子集抽取）
# 可选：抽取训练集子集
USE_SMALL_TRAIN = False  # 是否使用小规模训练集
SMALL_TRAIN_SIZE = 100000  # 小规模训练集大小（仅USE_SMALL_TRAIN=True时生效）
# --------------------------------------------------------------

# 1. 创建输出文件夹（若不存在）
os.makedirs(OUTPUT_DIR, exist_ok=True)

# 2. 加载IWSLT2017英德数据集
print(f"加载数据集 {DATASET_NAME}（语言对：{LANGUAGE_PAIR}）...")
dataset = load_dataset(DATASET_NAME, LANGUAGE_PAIR)

# 3. 定义数据集拆分与对应文件名（train/val/test）
splits = {
    "train": ("train.en", "train.de"),
    "validation": ("val.en", "val.de"),  # 作业常用val代替validation
    "test": ("test.en", "test.de")
}

# 4. 遍历每个拆分，保存为文本文件
for split_name, (en_filename, de_filename) in splits.items():
    # 获取当前拆分的数据集
    split_data = dataset[split_name]

    # 若为训练集且需抽取子集
    if split_name == "train" and USE_SMALL_TRAIN:
        split_data = split_data.shuffle(seed=SEED).select(range(SMALL_TRAIN_SIZE))
        print(f"使用训练集子集（{SMALL_TRAIN_SIZE}句对）...")

    # 提取英文和德文句子列表
    en_sentences = [item["translation"]["en"].strip() for item in split_data]
    de_sentences = [item["translation"]["de"].strip() for item in split_data]

    # 拼接完整输出路径
    en_path = os.path.join(OUTPUT_DIR, en_filename)
    de_path = os.path.join(OUTPUT_DIR, de_filename)

    # 保存英文句子到.en文件（utf-8编码，避免乱码）
    with open(en_path, "w", encoding="utf-8") as f:
        f.write("\n".join(en_sentences))

    # 保存德文句子到.de文件
    with open(de_path, "w", encoding="utf-8") as f:
        f.write("\n".join(de_sentences))

    # 打印进度信息
    print(f"  已保存 {split_name} 集：")
    print(f"   - 英文：{en_path}（{len(en_sentences)}句）")
    print(f"   - 德文：{de_path}（{len(de_sentences)}句）")

print(f"\n所有文件已保存到 {os.path.abspath(OUTPUT_DIR)} 文件夹！")