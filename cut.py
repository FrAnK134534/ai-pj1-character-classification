import os
import json
import glob
import random
import numpy as np
import pandas as pd
from PIL import Image, ImageFile
from tqdm.auto import tqdm
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingWarmRestarts
from torchvision import transforms
from torch.cuda.amp import autocast, GradScaler
import timm
from safetensors.torch import load_file  # 必须安装 safetensors 库

# 修复部分图片损坏导致报错的问题
ImageFile.LOAD_TRUNCATED_IMAGES = True

# ================= RTX 5090 加速开关 =================
torch.set_float32_matmul_precision('high')
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
torch.backends.cudnn.benchmark = True


# ================= 配置 =================
class Config:
    seed = 2025
    checkpoint_dir = './checkpoints_5090_offline'
    dataset_path = "./dataset"

    # --- 本地权重路径 ---
    # 请确保该路径下有 model.safetensors 文件
    # 如果你是 bin 格式，请在加载逻辑里改成 torch.load
    pretrained_path = './pretrained/convnext_base/model.safetensors'

    # --- 阶段一：检测模型 (Detector) ---
    det_model_name = 'convnext_base.fb_in22k_ft_in1k'
    det_size = (512, 512)
    det_batch_size = 32
    det_lr = 3e-4
    det_epochs = 15

    # --- 阶段二：识别模型 (Recognizer) ---
    rec_model_name = 'convnext_base.fb_in22k_ft_in1k'
    rec_size = (224, 448)
    rec_batch_size = 64
    rec_lr = 5e-4
    rec_epochs = 20

    class_num = 11


if not os.path.exists(Config.checkpoint_dir):
    os.makedirs(Config.checkpoint_dir)


def seed_everything(seed):
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)


seed_everything(Config.seed)

# ================= 数据准备 =================
data_dir = {
    'train_data': f'{Config.dataset_path}/mchar_train/',
    'val_data': f'{Config.dataset_path}/mchar_val/',
    'test_data': f'{Config.dataset_path}/mchar_test_a/',
    'train_label': f'{Config.dataset_path}/mchar_train.json',
    'val_label': f'{Config.dataset_path}/mchar_val.json',
}


# ================= 工具函数 =================
def get_bbox(label_dict, img_w, img_h):
    arr_left = np.array(label_dict['left'])
    arr_top = np.array(label_dict['top'])
    arr_width = np.array(label_dict['width'])
    arr_height = np.array(label_dict['height'])

    min_x = np.min(arr_left)
    min_y = np.min(arr_top)
    max_x = np.max(arr_left + arr_width)
    max_y = np.max(arr_top + arr_height)

    return [max(0, min_x), max(0, min_y), min(img_w, max_x), min(img_h, max_y)]


# 核心：通用本地权重加载函数
def load_local_weights(backbone, path):
    print(f"Loading local weights from: {path}")
    if not os.path.exists(path):
        raise FileNotFoundError(f"权重文件不存在: {path}")

    try:
        # 1. 尝试加载 safetensors
        state_dict = load_file(path)
        print(">>> Safetensors 加载成功")
    except Exception as e:
        # 2. 如果失败，尝试加载 pytorch bin
        print(f">>> Safetensors 加载失败 ({e})，尝试 torch.load...")
        state_dict = torch.load(path, map_location='cpu')

    # 3. 加载到模型 (strict=False 忽略头部差异)
    missing, unexpected = backbone.load_state_dict(state_dict, strict=False)
    print(f">>> 权重加载完成。Missing keys: {len(missing)}, Unexpected keys: {len(unexpected)}")


# ================= Dataset 定义 =================
class DetectorDataset(Dataset):
    def __init__(self, mode='train'):
        self.mode = mode
        self.imgs = glob.glob(data_dir['%s_data' % mode] + '*.png')
        if mode != 'test':
            self.labels = json.load(open(data_dir['%s_label' % mode], 'r'))
            self.imgs = [img for img in self.imgs if os.path.split(img)[-1] in self.labels]

        self.trans = transforms.Compose([
            transforms.Resize(Config.det_size),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ])

    def __getitem__(self, idx):
        img_path = self.imgs[idx]
        try:
            img = Image.open(img_path).convert('RGB')
        except:
            img = Image.new('RGB', Config.det_size)

        w, h = img.size

        if self.mode == 'test':
            return self.trans(img), img_path, torch.tensor([w, h]).float()

        filename = os.path.split(img_path)[-1]
        label_dict = self.labels[filename]
        bbox = get_bbox(label_dict, w, h)

        norm_bbox = torch.tensor([bbox[0] / w, bbox[1] / h, bbox[2] / w, bbox[3] / h]).float()
        return self.trans(img), norm_bbox

    def __len__(self):
        return len(self.imgs)


class RecognizerDataset(Dataset):
    def __init__(self, mode='train', aug=True):
        self.mode = mode
        self.aug = aug
        self.imgs = glob.glob(data_dir['%s_data' % mode] + '*.png')
        if mode != 'test':
            self.labels = json.load(open(data_dir['%s_label' % mode], 'r'))
            self.imgs = [(img, self.labels[os.path.split(img)[-1]]) for img in self.imgs \
                         if os.path.split(img)[-1] in self.labels]

    def __getitem__(self, idx):
        img_path, label_dict = self.imgs[idx]
        try:
            img = Image.open(img_path).convert('RGB')
        except:
            img = Image.new('RGB', (256, 256))

        w, h = img.size
        bbox = get_bbox(label_dict, w, h)

        if self.mode == 'train' and self.aug:
            box_w, box_h = bbox[2] - bbox[0], bbox[3] - bbox[1]
            pad_x, pad_y = box_w * 0.2, box_h * 0.2  # 模拟检测误差
            offset_x, offset_y = random.uniform(-pad_x / 2, pad_x / 2), random.uniform(-pad_y / 2, pad_y / 2)

            bbox[0] = max(0, bbox[0] - random.uniform(0, pad_x) + offset_x)
            bbox[1] = max(0, bbox[1] - random.uniform(0, pad_y) + offset_y)
            bbox[2] = min(w, bbox[2] + random.uniform(0, pad_x) + offset_x)
            bbox[3] = min(h, bbox[3] + random.uniform(0, pad_y) + offset_y)

        img = img.crop((bbox[0], bbox[1], bbox[2], bbox[3]))
        label = torch.tensor(label_dict['label'][:4] + (4 - len(label_dict['label'])) * [10]).long()

        trans_norm = [transforms.ToTensor(), transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])]
        if self.mode == 'train' and self.aug:
            trans = transforms.Compose([
                transforms.Resize(Config.rec_size),
                transforms.RandomAffine(degrees=3, translate=(0.02, 0.02), scale=(0.95, 1.05)),
                transforms.ColorJitter(0.3, 0.3, 0.3),
                *trans_norm
            ])
        else:
            trans = transforms.Compose([transforms.Resize(Config.rec_size), *trans_norm])

        return trans(img), label

    def __len__(self):
        return len(self.imgs)


# ================= 模型定义 (Offline) =================

class DetectorModel(nn.Module):
    def __init__(self):
        super().__init__()
        # 1. 创建骨架，禁止预训练下载
        self.backbone = timm.create_model(Config.det_model_name, pretrained=False, num_classes=0)

        # 2. 从本地加载权重
        load_local_weights(self.backbone, Config.pretrained_path)

        in_features = self.backbone.num_features
        self.head = nn.Sequential(
            nn.Linear(in_features, 1024),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(1024, 256),
            nn.GELU(),
            nn.Linear(256, 4)
        )

    def forward(self, x):
        feat = self.backbone(x)
        return torch.sigmoid(self.head(feat))


class RecognizerModel(nn.Module):
    def __init__(self):
        super().__init__()
        # 1. 创建骨架，禁止预训练下载
        self.backbone = timm.create_model(Config.rec_model_name, pretrained=False, num_classes=0)

        # 2. 从本地加载权重
        load_local_weights(self.backbone, Config.pretrained_path)

        in_features = self.backbone.num_features
        self.fc1 = nn.Linear(in_features, Config.class_num)
        self.fc2 = nn.Linear(in_features, Config.class_num)
        self.fc3 = nn.Linear(in_features, Config.class_num)
        self.fc4 = nn.Linear(in_features, Config.class_num)

    def forward(self, img):
        feat = self.backbone(img)
        return self.fc1(feat), self.fc2(feat), self.fc3(feat), self.fc4(feat)


# ================= Loss =================
class DetectorLoss(nn.Module):
    def __init__(self):
        super().__init__()
        self.loss_fn = nn.SmoothL1Loss(beta=1.0)

    def forward(self, preds, targets):
        return self.loss_fn(preds, targets)


class LabelSmoothEntropy(nn.Module):
    def __init__(self, smooth=0.1):
        super().__init__()
        self.smooth = smooth

    def forward(self, preds, targets):
        lb_pos, lb_neg = 1 - self.smooth, self.smooth / (preds.shape[0] - 1)
        smoothed_lb = torch.zeros_like(preds).fill_(lb_neg).scatter_(1, targets[:, None], lb_pos)
        log_soft = F.log_softmax(preds, dim=1)
        return (-log_soft * smoothed_lb).sum(1).mean()


# ================= Trainer =================
class Trainer:
    def __init__(self):
        self.device = torch.device('cuda')
        self.scaler = GradScaler()

    def train_detector(self):
        print("\n" + "=" * 40)
        print(f" >>> 阶段 1: 训练检测器 (Detector) [Offline Mode]")
        print("=" * 40)

        model = DetectorModel().to(self.device)
        try:
            model = torch.compile(model, mode='max-autotune')
        except:
            print("Compile failed, using standard mode")

        optimizer = AdamW(model.parameters(), lr=Config.det_lr, weight_decay=1e-4)
        scheduler = CosineAnnealingWarmRestarts(optimizer, T_0=Config.det_epochs)
        criterion = DetectorLoss()

        ds_train = DetectorDataset('train')
        ds_val = DetectorDataset('val')
        loader_train = DataLoader(ds_train, batch_size=Config.det_batch_size, shuffle=True, num_workers=8,
                                  pin_memory=True, persistent_workers=True)
        loader_val = DataLoader(ds_val, batch_size=Config.det_batch_size, shuffle=False, num_workers=8, pin_memory=True)

        best_loss = float('inf')

        for epoch in range(Config.det_epochs):
            model.train()
            losses = []
            pbar = tqdm(loader_train, desc=f"Det Epoch {epoch + 1}")
            for imgs, boxes in pbar:
                imgs, boxes = imgs.to(self.device, non_blocking=True), boxes.to(self.device, non_blocking=True)
                optimizer.zero_grad()
                with autocast():
                    preds = model(imgs)
                    loss = criterion(preds, boxes)
                self.scaler.scale(loss).backward()
                self.scaler.step(optimizer)
                self.scaler.update()
                losses.append(loss.item())
                pbar.set_postfix({'loss': loss.item()})

            model.eval()
            val_losses = []
            with torch.no_grad():
                for imgs, boxes in loader_val:
                    imgs, boxes = imgs.to(self.device, non_blocking=True), boxes.to(self.device, non_blocking=True)
                    with autocast():
                        preds = model(imgs)
                        loss = criterion(preds, boxes)
                    val_losses.append(loss.item())

            avg_val = np.mean(val_losses)
            scheduler.step()
            print(f"Det Epoch {epoch + 1}: Train {np.mean(losses):.6f} | Val {avg_val:.6f}")

            if avg_val < best_loss:
                best_loss = avg_val
                torch.save(model.state_dict(), f"{Config.checkpoint_dir}/best_detector.pth")

        del model, loader_train, loader_val
        torch.cuda.empty_cache()

    def train_recognizer(self):
        print("\n" + "=" * 40)
        print(f" >>> 阶段 2: 训练识别器 (Recognizer) [Offline Mode]")
        print("=" * 40)

        model = RecognizerModel().to(self.device)
        try:
            model = torch.compile(model, mode='max-autotune')
        except:
            pass

        optimizer = AdamW(model.parameters(), lr=Config.rec_lr)
        scheduler = CosineAnnealingWarmRestarts(optimizer, T_0=Config.rec_epochs)
        criterion = LabelSmoothEntropy().to(self.device)

        ds_train = RecognizerDataset('train')
        ds_val = RecognizerDataset('val')
        loader_train = DataLoader(ds_train, batch_size=Config.rec_batch_size, shuffle=True, num_workers=8,
                                  pin_memory=True, persistent_workers=True)
        loader_val = DataLoader(ds_val, batch_size=Config.rec_batch_size, shuffle=False, num_workers=8, pin_memory=True)

        best_acc = 0.0

        for epoch in range(Config.rec_epochs):
            model.train()
            corrects, total = 0, 0
            pbar = tqdm(loader_train, desc=f"Rec Epoch {epoch + 1}")
            for imgs, labels in pbar:
                imgs, labels = imgs.to(self.device, non_blocking=True), labels.to(self.device, non_blocking=True)
                optimizer.zero_grad()
                with autocast():
                    preds = model(imgs)
                    loss = sum([criterion(preds[i], labels[:, i]) for i in range(4)])
                self.scaler.scale(loss).backward()
                self.scaler.step(optimizer)
                self.scaler.update()

                pred_labels = torch.stack([p.detach().argmax(1) for p in preds], dim=1)
                corrects += (pred_labels == labels).all(dim=1).sum().item()
                total += imgs.size(0)
                pbar.set_postfix({'acc': corrects / total})

            model.eval()
            v_corrects, v_total = 0, 0
            with torch.no_grad():
                for imgs, labels in loader_val:
                    imgs, labels = imgs.to(self.device, non_blocking=True), labels.to(self.device, non_blocking=True)
                    with autocast():
                        preds = model(imgs)
                    pred_labels = torch.stack([p.argmax(1) for p in preds], dim=1)
                    v_corrects += (pred_labels == labels).all(dim=1).sum().item()
                    v_total += imgs.size(0)

            val_acc = v_corrects / v_total
            scheduler.step()
            print(f"Rec Epoch {epoch + 1}: Train {corrects / total:.4f} | Val {val_acc:.4f}")

            if val_acc > best_acc:
                best_acc = val_acc
                torch.save(model.state_dict(), f"{Config.checkpoint_dir}/best_recognizer.pth")

        del model, loader_train, loader_val
        torch.cuda.empty_cache()

    def predict(self, csv_name='result_offline.csv'):
        """The end of the original course draft is missing."""
        raise NotImplementedError(
            "The offline prediction draft is incomplete. See predict_with_sahi.py "
            "for the separate sliced inference pipeline."
        )

        # Preserved fragment of the original draft
        # print("\n" + "=" * 40)
        # print(f" >>> 阶段 3: 联合推理 [Offline Mode]")
        # print("=" * 40)
        #
        # # Load Detector
        # det_model = DetectorModel().to(self.device)
        # sd = torch.load(f"{Config.checkpoint_dir}/best_detector.pth")
        # sd = {k.replace("_orig_mod.", ""): v for k, v in sd.items()}
        # det_model.load_state_dict(sd)
        # det_model.eval()
        #
        # # Load Recognizer
        # rec_model = RecognizerModel().to(self.device)
        # sd = torch.load(f"{Config.checkpoint_dir}/best_recognizer.pth")
        # sd = {k.replace("_orig_mod.", ""): v for k, v in
