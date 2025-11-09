#!/bin/bash

# 设置随机种子 (虽然已在 python 中设置，但在此处声明更规范)
SEED=42

echo "--- 1. 正在运行基线模型 (h=4, N=2, PE=True) ---"
python src/train.py --run_name "baseline"

echo "\n--- 2. 正在运行消融实验 (移除 Positional Encoding) ---"
python src/train_ablation.py

echo "\n--- 3. 正在运行对比实验 (h=8 vs h=2) ---"
python src/train_heads.py

echo "\n--- 4. 正在运行测试 (生成翻译样本) ---"
python src/test.py

echo "\n--- 所有实验已完成。结果图已保存至 results/ 文件夹 ---"