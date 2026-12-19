import pandas as pd
import os
import torch as t
import torch.nn as nn
from torchvision import models, transforms
from torchvision.models import densenet121
from torch.utils.data import DataLoader, Dataset
from tqdm.auto import tqdm
from glob import glob
import json
from PIL import Image

# -------------------- 配置类 --------------------
class Config:
    batch_size = 64
    class_num = 11  # 10个数字 + 空位
    checkpoints = "./checkpoints"
    dataset_path = "./dataset"

config = Config()

class DigitsDataset(Dataset):
    def __init__(self, mode='train', aug=True):
        self.mode = mode
        self.aug = aug
        data_dir = {
            'test_data': f'{config.dataset_path}/mchar_test_a/',
            'train_label': f'{config.dataset_path}/mchar_train.json'
        }

        if mode == 'test':
            self.imgs = glob(data_dir['test_data'] + '*.png')
            self.labels = None
        else:
            labels = json.load(open(data_dir['train_label'], 'r'))
            imgs = glob(f'{config.dataset_path}/mchar_train/*.png')
            self.imgs = [(img, labels[os.path.basename(img)]) for img in imgs]

    def __getitem__(self, idx):
        if self.mode != 'test':
            img_path, label = self.imgs[idx]
            labels = label['label'][:4] + (4 - len(label['label'])) * [10]
            labels = t.tensor(labels).long()
        else:
            img_path = self.imgs[idx]
            labels = None

        img = Image.open(img_path)
        trans = [
            transforms.Resize((128, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ]
      
        if self.aug and self.mode == 'train':
            trans = [transforms.RandomHorizontalFlip()] + trans

        img = transforms.Compose(trans)(img)
        return img, labels if labels is not None else os.path.basename(img_path)

    def __len__(self):
        return len(self.imgs)

class DigitsEfficientNet(nn.Module):
    def __init__(self, class_num=11):
        super(DigitsEfficientNet, self).__init__()
      
        # 加载预训练的EfficientNet-B7 
        efficientnet = models.efficientnet_b7(
            weights=models.EfficientNet_B7_Weights.IMAGENET1K_V1
        )
      
        # 提取特征部分并添加全局池化和展平
        self.cnn = nn.Sequential(
            efficientnet.features,      # 输出维度: (batch, 2560, H, W)
            nn.AdaptiveAvgPool2d(1),    # 输出维度: (batch, 2560, 1, 1)
            nn.Flatten()                # 输出维度: (batch, 2560)
        )
      
        # 调整全连接层输入维度为B7的特征维度(2560)
        self.fc1 = nn.Linear(2560, class_num)
        self.fc2 = nn.Linear(2560, class_num)
        self.fc3 = nn.Linear(2560, class_num)
        self.fc4 = nn.Linear(2560, class_num)

    def forward(self, img):
        feat = self.cnn(img)  # 输出维度: (batch, 2560)
        c1 = self.fc1(feat)
        c2 = self.fc2(feat)
        c3 = self.fc3(feat)
        c4 = self.fc4(feat)
        return c1, c2, c3, c4

class DigitsDensenet(nn.Module):
    def __init__(self, class_num=11):
        super(DigitsDensenet, self).__init__()
        # 加载预训练的DenseNet121
        densenet = densenet121(pretrained=True)
      
        # 提取特征部分并添加全局池化和展平
        self.cnn = nn.Sequential(
            densenet.features,        # 输出维度: (batch, 1024, H, W)
            nn.AdaptiveAvgPool2d(1),  # 输出维度: (batch, 1024, 1, 1)
            nn.Flatten()              # 输出维度: (batch, 1024)
        )
      
        # 调整全连接层输入维度为DenseNet的特征维度(1024)
        self.fc1 = nn.Linear(1024, class_num)
        self.fc2 = nn.Linear(1024, class_num)
        self.fc3 = nn.Linear(1024, class_num)
        self.fc4 = nn.Linear(1024, class_num)

    def forward(self, img):
        feat = self.cnn(img)  # 输出维度: (batch, 1024)
        c1 = self.fc1(feat)
        c2 = self.fc2(feat)
        c3 = self.fc3(feat)
        c4 = self.fc4(feat)
        return c1, c2, c3, c4

def parse2class(preds):
    char_map = [str(i) for i in range(10)] + ['']
    codes = []
    for b in range(preds[0].shape[0]):
        code = ''
        for pos in range(4):
            label = preds[pos][b].argmax().item()
            code += char_map[label] if label < 10 else ''
        codes.append(code)
    return codes

def write2csv(results, csv_path):
    df = pd.DataFrame(results, columns=['file_name', 'file_code'])
    df.to_csv(csv_path, index=False)
    print(f"Results saved to {csv_path}")

def ensemble_predict(model_paths, output_csv="result.csv"):
    # 自动检测设备
    device = t.device('cuda' if t.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
  
    # 加载所有模型
    models = []
    for path in model_paths:
        # 根据路径识别模型类型
        if 'efficientnet' in path.lower():
            model = DigitsEfficientNet().to(device)
        elif 'densenet' in path.lower():
            model = DigitsDensenet().to(device)
        else:
            raise ValueError(f"Unsupported model in path: {path}")
      
        state_dict = t.load(path, map_location=device)
        model.load_state_dict(state_dict['model'])
        model.eval()
        models.append(model)
        print(f"Successfully loaded: {path}")

    # 加载测试集
    test_loader = DataLoader(
        DigitsDataset(mode='test', aug=False),
        batch_size=config.batch_size,
        shuffle=False
    )

    results = []
    with t.no_grad():
        for imgs, filenames in tqdm(test_loader):
            imgs = imgs.to(device)
          
            # 集成预测
            all_logits = [model(imgs) for model in models]
            avg_logits = [
                sum([logits[0] for logits in all_logits]) / len(models),
                sum([logits[1] for logits in all_logits]) / len(models),
                sum([logits[2] for logits in all_logits]) / len(models),
                sum([logits[3] for logits in all_logits]) / len(models)
            ]
          
            codes = parse2class(avg_logits)
            results += [[name, code] for name, code in zip(filenames, codes)]

    # 保存结果
    write2csv(results, output_csv)



# 将训练得到的准确率最高的checkpoints进行混合模型预测，以下的model_paths在复现时需要替换为各自模型单独训练得到的最佳checkpoints的路径
if __name__ == "__main__":
    # 替换为实际的模型路径
    model_paths = [
        "./checkpoints/efficientnet/epoch-efficientnet-7-acc-78.88.pth",
        "./checkpoints/densenet/epoch-densenet-16-acc-77.93.pth"
    ]
  
    ensemble_predict(
        model_paths=model_paths,
        output_csv="ensemble_result.csv"
    )