# 数字识别深度学习项目（MNIST）

这是一个基于 **PyTorch** 的手写数字识别项目，包含：

- 数据下载与预处理（MNIST）
- CNN 模型定义
- 训练脚本
- 测试评估脚本
- 单张图片推理脚本

## 1. 环境准备

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## 2. 开始训练

```bash
python train.py --epochs 3 --batch-size 64 --lr 1e-3
```

训练完成后会在 `artifacts/` 目录保存：

- `best_model.pt`：最佳模型权重
- `metrics.json`：训练与验证指标

## 3. 模型评估

```bash
python evaluate.py --checkpoint artifacts/best_model.pt
```

## 4. 单图预测

准备一张灰度数字图片（建议 `28x28`，黑底白字或白底黑字均可），运行：

```bash
python predict.py --image your_digit.png --checkpoint artifacts/best_model.pt
```

## 5. 项目结构

```text
.
├── src/
│   ├── data.py
│   ├── model.py
│   └── utils.py
├── artifacts/                  # 训练产物目录（运行后生成）
├── train.py
├── evaluate.py
├── predict.py
├── requirements.txt
└── README.md
```

## 6. 说明

- 默认模型为简单 CNN，方便入门与二次扩展。
- 若希望更高准确率，可增加模型深度、训练轮数或使用数据增强。
