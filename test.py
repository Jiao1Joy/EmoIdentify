import os
import torch
import torch.nn as nn
import numpy as np
from PIL import Image
import clip
from torchvision.models import vit_b_16, ViT_B_16_Weights

# 类别信息（需与训练代码保持一致）
EMOTION_CLASSES = ['amusement', 'anger', 'awe', 'contentment', 'disgust', 'excitement', 'fear', 'sadness']
class_to_idx = {cls: idx for idx, cls in enumerate(EMOTION_CLASSES)}
idx_to_class = {idx: cls for cls, idx in class_to_idx.items()}


class FusionMLPClassifier(nn.Module):
    def __init__(self, input_dim, num_classes):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 512),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(512, 128),
            nn.ReLU(),
            nn.Linear(128, num_classes)
        )

    def forward(self, x):
        return self.net(x)


def main():
    # 核心修改1：指定单张图片路径（可直接修改路径，或用input()让用户输入）
    single_image_path = "D:/EmoIdentify/1.jpg"  # 替换成你的单张图片路径
    # 若需手动输入路径，可注释上面一行，启用下面一行：
    # single_image_path = input("请输入单张图片的完整路径：").strip()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model_path = "emotion_model.pth"  # 训练好的模型路径
    config_path = "model_config.npy"  # 模型配置路径

    # 1. 路径合法性检查（新增：避免文件不存在/格式错误）
    if not os.path.exists(single_image_path):
        print(f"❌ 错误：图片路径 {single_image_path} 不存在！")
        return
    if not single_image_path.lower().endswith(('jpg', 'jpeg', 'png')):
        print(f"❌ 错误：图片格式不支持，仅支持 jpg/jpeg/png！")
        return
    if not os.path.exists(model_path) or not os.path.exists(config_path):
        print(f"❌ 错误：模型文件或配置文件不存在，请先运行train.py训练模型！")
        return

    # 2. 加载模型配置和预训练模型（与原逻辑一致）
    input_dim = np.load(config_path)[0]
    # 加载CLIP（含预处理函数）
    clip_model, preprocess = clip.load("ViT-B/32", device=device)
    # 加载ViT（移除分类头）
    vit_model = vit_b_16(weights=ViT_B_16_Weights.DEFAULT)
    vit_model.heads = nn.Identity()
    vit_model.to(device)

    # 3. 加载分类器模型
    model = FusionMLPClassifier(input_dim, len(EMOTION_CLASSES)).to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()  # 切换到评估模式

    # 4. 单张图片预处理（核心修改2：替代批量Dataset）
    try:
        # 读取图片并转RGB，避免灰度图/透明通道问题
        img = Image.open(single_image_path).convert("RGB")
        # 预处理（与训练时一致）+ 增加batch维度（模型期待[1, C, H, W]格式）
        img_tensor = preprocess(img).unsqueeze(0).to(device)
    except Exception as e:
        print(f"❌ 图片读取/预处理失败：{str(e)}")
        return

    # 5. 特征提取与预测（核心修改3：单张图片无需循环）
    with torch.no_grad():  # 关闭梯度计算，加快速度
        # 提取融合特征
        clip_feats = clip_model.encode_image(img_tensor)
        vit_feats = vit_model(img_tensor)
        fused_feats = torch.cat([clip_feats, vit_feats], dim=1)
        # 预测（取概率最大的类别索引）
        pred_idx = model(fused_feats).argmax(1).item()
        pred_label = idx_to_class[pred_idx]

    # 6. 打印结果（简洁展示单张图片信息）
    print(f"图片名称：{os.path.basename(single_image_path)}")
    print(f"预测情感类别：{pred_label}")


if __name__ == '__main__':
    main()