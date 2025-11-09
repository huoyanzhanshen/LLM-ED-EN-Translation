## Transformer-from-Scratch (英德翻译)


### 1. 环境设置

本项目已在以下硬件环境测试通过：
* **硬件要求：** [例如：NVIDIA RTX 4060]
* **预计训练时间：** [例如：约 30 分钟]

请使用以下命令安装所有依赖：
```bash
pip install -r requirements.txt
```

### 2. 数据准备
请将 IWSLT2017 的数据文件（train.de, train.en 等）放入 data/ 文件夹

### 3. 运行实验(Exact 命令行)
授予脚本执行权限:
```bash
chmod +x scripts/run.sh
```
运行所有实验 (Baseline + Ablation + Heads)
```bash
./scripts/run.sh
```
