import os
import torch
import torch.nn as nn
import numpy as np
from PIL import Image
from tqdm import tqdm
from torchvision import transforms
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight
from torch.utils.data import Dataset, DataLoader, TensorDataset
import clip
from torchvision.models import vit_b_16, ViT_B_16_Weights

# 类别信息
EMOTION_CLASSES = ['amusement', 'anger', 'awe', 'contentment', 'disgust', 'excitement', 'fear', 'sadness']
class_to_idx = {cls: idx for idx, cls in enumerate(EMOTION_CLASSES)}
idx_to_class = {idx: cls for cls, idx in class_to_idx.items()}


class EmotionImageDataset(Dataset):
    def __init__(self, image_paths, labels, preprocess):
        self.image_paths = image_paths
        self.labels = labels
        self.preprocess = preprocess

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        try:
            img = Image.open(self.image_paths[idx]).convert("RGB")
            img = self.preprocess(img)
        except:
            return self.__getitem__((idx + 1) % len(self.image_paths))
        label = self.labels[idx]
        return img, label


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


def extract_features(loader, clip_model, vit_model, device):
    clip_model.eval()
    vit_model.eval()
    features, labels = [], []
    with torch.no_grad():
        for imgs, lbls in tqdm(loader, desc="Extracting features"):
            imgs = imgs.to(device)
            clip_feats = clip_model.encode_image(imgs)
            vit_feats = vit_model(imgs)
            fused = torch.cat([clip_feats, vit_feats], dim=1).cpu()
            features.append(fused)
            labels.append(lbls)
    return torch.cat(features), torch.cat(labels)


def train_model(model, train_loader, val_loader, device, num_classes, epochs=30):
    y_all = torch.cat([y for _, y in train_loader], dim=0).cpu().numpy()
    weights = compute_class_weight('balanced', classes=np.arange(num_classes), y=y_all)
    weights = torch.tensor(weights, dtype=torch.float32).to(device)

    criterion = nn.CrossEntropyLoss(weight=weights, label_smoothing=0.1)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)

    for epoch in range(epochs):
        model.train()
        total, correct = 0, 0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            out = model(x)
            loss = criterion(out, y)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            correct += (out.argmax(1) == y).sum().item()
            total += y.size(0)
        acc = correct / total

        model.eval()
        val_total, val_correct = 0, 0
        with torch.no_grad():
            for x, y in val_loader:
                x, y = x.to(device), y.to(device)
                out = model(x)
                val_correct += (out.argmax(1) == y).sum().item()
                val_total += y.size(0)
        val_acc = val_correct / val_total
        print(f"Epoch {epoch + 1} | Train Acc: {acc:.4f} | Val Acc: {val_acc:.4f}")
    return model


def main():
    train_dir = 'D:/EmoIdentify/train/train'  # 训练数据路径
    device = "cuda" if torch.cuda.is_available() else "cpu"
    save_path = "emotion_model.pth"  # 模型保存路径
    config_path = "model_config.npy"  # 模型配置（输入维度）保存路径

    # 加载特征提取模型
    clip_model, preprocess = clip.load("ViT-B/32", device=device)
    vit_model = vit_b_16(weights=ViT_B_16_Weights.DEFAULT)
    vit_model.heads = nn.Identity()  # 移除分类头，保留特征提取部分
    vit_model.to(device)

    # 读取训练数据
    paths, labels = [], []
    for cls in EMOTION_CLASSES:
        cls_path = os.path.join(train_dir, cls)
        for file in os.listdir(cls_path):
            if file.lower().endswith(('jpg', 'jpeg', 'png')):
                paths.append(os.path.join(cls_path, file))
                labels.append(class_to_idx[cls])

    # 划分训练/验证集
    X_train, X_val, y_train, y_val = train_test_split(
        paths, labels, test_size=0.2, stratify=labels, random_state=42
    )
    train_ds = EmotionImageDataset(X_train, y_train, preprocess)
    val_ds = EmotionImageDataset(X_val, y_val, preprocess)
    train_loader = DataLoader(train_ds, batch_size=32, shuffle=True, num_workers=4)
    val_loader = DataLoader(val_ds, batch_size=32, num_workers=4)

    # 提取融合特征
    X_train_feats, y_train_tensor = extract_features(train_loader, clip_model, vit_model, device)
    X_val_feats, y_val_tensor = extract_features(val_loader, clip_model, vit_model, device)

    # 构建特征加载器
    train_feat_loader = DataLoader(TensorDataset(X_train_feats, y_train_tensor), batch_size=64, shuffle=True)
    val_feat_loader = DataLoader(TensorDataset(X_val_feats, y_val_tensor), batch_size=64)

    # 训练模型
    input_dim = X_train_feats.shape[1]  # 融合特征维度（CLIP特征 + ViT特征）
    model = FusionMLPClassifier(input_dim, len(EMOTION_CLASSES)).to(device)
    model = train_model(model, train_feat_loader, val_feat_loader, device, len(EMOTION_CLASSES))

    # 保存模型参数和配置（输入维度）
    torch.save(model.state_dict(), save_path)
    np.save(config_path, np.array([input_dim]))  # 保存输入维度，供测试时使用
    print(f"模型已保存至 {save_path}")
    print(f"模型配置（输入维度）已保存至 {config_path}")


if __name__ == '__main__':
    main()