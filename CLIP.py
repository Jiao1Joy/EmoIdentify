import os
import torch
import torch.nn as nn
import numpy as np
from PIL import Image
from tqdm import tqdm
from torchvision import transforms
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight
from collections import Counter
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


def main():
    train_dir = 'D:/EmoIdentify/train/train'
    test_dir = 'D:/EmoIdentify/test/test'
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # 加载 CLIP 和 ViT
    clip_model, preprocess = clip.load("ViT-B/32", device=device)
    vit_model = vit_b_16(weights=ViT_B_16_Weights.DEFAULT)
    vit_model.heads = nn.Identity()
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
    X_train, X_val, y_train, y_val = train_test_split(paths, labels, test_size=0.2, stratify=labels, random_state=42)
    train_ds = EmotionImageDataset(X_train, y_train, preprocess)
    val_ds = EmotionImageDataset(X_val, y_val, preprocess)
    train_loader = DataLoader(train_ds, batch_size=32, shuffle=True, num_workers=4)
    val_loader = DataLoader(val_ds, batch_size=32, num_workers=4)

    # 特征提取
    X_train_feats, y_train_tensor = extract_features(train_loader, clip_model, vit_model, device)
    X_val_feats, y_val_tensor = extract_features(val_loader, clip_model, vit_model, device)

    train_feat_loader = DataLoader(TensorDataset(X_train_feats, y_train_tensor), batch_size=64, shuffle=True)
    val_feat_loader = DataLoader(TensorDataset(X_val_feats, y_val_tensor), batch_size=64)

    # 构建模型并训练
    model = FusionMLPClassifier(X_train_feats.shape[1], len(EMOTION_CLASSES)).to(device)
    train_model(model, train_feat_loader, val_feat_loader, device, len(EMOTION_CLASSES))

    # 读取测试集并预测
    test_files = [f for f in os.listdir(test_dir) if f.lower().endswith(('jpg', 'jpeg', 'png'))]
    test_files_sorted = sorted(test_files, key=lambda x: int(os.path.splitext(x)[0]))
    test_paths = [os.path.join(test_dir, f) for f in test_files_sorted]
    test_ds = EmotionImageDataset(test_paths, [0] * len(test_paths), preprocess)
    test_loader = DataLoader(test_ds, batch_size=32, num_workers=4)

    model.eval()
    preds = []
    with torch.no_grad():
        for x, _ in test_loader:
            x = x.to(device)
            clip_feats = clip_model.encode_image(x)
            vit_feats = vit_model(x)
            fused = torch.cat([clip_feats, vit_feats], dim=1)
            out = model(fused)
            preds.extend(out.argmax(1).cpu().numpy())

    pred_labels = [idx_to_class[p] for p in preds]

    # 写入 test.txt：仅标签
    with open("test.txt", "w") as f:
        for label in pred_labels:
            f.write(f"{label}\n")

    # 打印预测统计
    counts = Counter(pred_labels)
    print("\n📊 Test Set Prediction Distribution:")
    for label in EMOTION_CLASSES:
        print(f"{label:>12}: {counts[label]}")
    print("\n✅ Predictions saved to test.txt (labels only, ordered by image number)")


if __name__ == '__main__':
    main()

