# EmoIdentify

基于 **CLIP + ViT 特征融合** 的图像情感识别系统

## 项目简介

EmoIdentify 是一个图像情感分类项目，能够识别图片中表达的情感类别。项目采用 CLIP 和 Vision Transformer (ViT) 双模型特征融合策略，通过 MLP 分类器对图像进行 8 类情感分类。

## 情感类别

| 类别 | 中文含义 |
|------|----------|
| amusement | 娱乐/开心 |
| anger | 愤怒 |
| awe | 敬畏 |
| contentment | 满足 |
| disgust | 厌恶 |
| excitement | 兴奋 |
| fear | 恐惧 |
| sadness | 悲伤 |

## 技术架构

```
┌─────────────────────────────────────────────────────────────┐
│                    EmoIdentify 架构                         │
├─────────────────────────────────────────────────────────────┤
│                                                             │
│    输入图像                                                  │
│        │                                                    │
│        ▼                                                    │
│  ┌─────────┐     ┌─────────┐                               │
│  │  CLIP   │     │   ViT   │    双模型特征提取              │
│  │ViT-B/32 │     │ ViT-B/16│                               │
│  └────┬────┘     └────┬────┘                               │
│       │               │                                     │
│       ▼               ▼                                     │
│    [512-dim]      [768-dim]                                 │
│       │               │                                     │
│       └───────┬───────┘                                     │
│               ▼                                             │
│        特征融合 [1280-dim]                                   │
│               │                                             │
│               ▼                                             │
│     ┌─────────────────┐                                     │
│     │   MLP 分类器     │                                     │
│     │  1280→512→128→8 │                                     │
│     └────────┬────────┘                                     │
│              │                                              │
│              ▼                                              │
│       8类情感预测结果                                         │
│                                                             │
└─────────────────────────────────────────────────────────────┘
```

## 项目结构

```
EmoIdentify/
├── train.py          # 模型训练脚本
├── test.py           # 单张图片测试脚本
├── CLIP.py           # 批量测试脚本
├── test.txt          # 预测结果输出
├── emotion_model.pth # 训练好的模型权重（需训练后生成）
├── model_config.npy  # 模型配置文件（需训练后生成）
└── README.md
```

## 环境要求

- Python 3.8+
- PyTorch 1.10+
- CUDA (推荐，用于 GPU 加速)

## 安装依赖

```bash
pip install torch torchvision numpy pillow tqdm scikit-learn
pip install git+https://github.com/openai/CLIP.git
```

## 使用方法

### 1. 准备数据集

训练数据需按以下结构组织：

```
train/
├── amusement/
│   ├── image1.jpg
│   ├── image2.jpg
│   └── ...
├── anger/
├── awe/
├── contentment/
├── disgust/
├── excitement/
├── fear/
└── sadness/
```

### 2. 训练模型

修改 `train.py` 中的数据路径：

```python
train_dir = 'D:/EmoIdentify/train/train'  # 修改为你的训练数据路径
```

运行训练：

```bash
python train.py
```

训练完成后会生成：
- `emotion_model.pth` - 模型权重
- `model_config.npy` - 模型配置

### 3. 单张图片测试

修改 `test.py` 中的图片路径：

```python
single_image_path = "D:/EmoIdentify/1.jpg"  # 修改为你的图片路径
```

运行测试：

```bash
python test.py
```

### 4. 批量测试

修改 `CLIP.py` 中的测试数据路径：

```python
train_dir = 'D:/EmoIdentify/train/train'
test_dir = 'D:/EmoIdentify/test/test'
```

运行批量测试：

```bash
python CLIP.py
```

预测结果将保存到 `test.txt`。

## 模型特点

| 特点 | 说明 |
|------|------|
| 双模型融合 | CLIP + ViT 特征互补，提升识别准确率 |
| 类别平衡 | 使用加权交叉熵损失，处理类别不平衡问题 |
| 标签平滑 | Label Smoothing = 0.1，防止过拟合 |
| Dropout | 0.3 Dropout 率，增强泛化能力 |

## 训练参数

| 参数 | 值 |
|------|-----|
| Batch Size | 32 (特征提取) / 64 (训练) |
| Learning Rate | 1e-4 |
| Epochs | 30 |
| Optimizer | Adam |
| Loss | CrossEntropyLoss (weighted + label_smoothing) |
| Validation Split | 0.2 |

## 示例输出

```
图片名称：1.jpg
预测情感类别：amusement
```

## License

MIT License

## Author

Jiao1Joy
