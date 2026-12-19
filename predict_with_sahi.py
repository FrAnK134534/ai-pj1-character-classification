import os
import glob
import pandas as pd
import numpy as np
from PIL import Image, ImageFile, ImageOps
from tqdm.auto import tqdm
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import transforms
from torch.cuda.amp import autocast
from torch.utils.data import Dataset, DataLoader
import timm

# SAHI & WBF Imports
from sahi import AutoDetectionModel
from sahi.predict import get_sliced_prediction
from ensemble_boxes import weighted_boxes_fusion

ImageFile.LOAD_TRUNCATED_IMAGES = True

# ================= 配置 =================
class Config:
    # 路径配置
    det_checkpoint = './checkpoints_yolo/yolov8x_run/weights/best.pt' 
    rec_checkpoint = './checkpoints_5090_best/best_recognizer.pth'
    dataset_path = "./dataset"
    
    # 逻辑参数 (保持不变)
    EXPAND_RATIO = 0.15
    SLICE_H = 512
    SLICE_W = 512
    OVERLAP_H = 0.2
    OVERLAP_W = 0.2
    
    rec_model_name = 'convnext_base.fb_in22k_ft_in1k'
    rec_size = (224, 448)
    class_num = 11

    # --- 5090 加速配置 ---
    # 识别模型一次吞吐的 Crop 数量 (32张原图 * 3 TTA = 96 crops，5090 显存极大，可以设更高)
    REC_BATCH_SIZE = 96  
    NUM_WORKERS = 8       # 数据加载线程数
    USE_COMPILE = True    # 是否启用 torch.compile

# ================= 识别模型 =================
class RecognizerModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = timm.create_model(Config.rec_model_name, pretrained=False, num_classes=0)
        nf = self.backbone.num_features
        self.fc1 = nn.Linear(nf, Config.class_num)
        self.fc2 = nn.Linear(nf, Config.class_num)
        self.fc3 = nn.Linear(nf, Config.class_num)
        self.fc4 = nn.Linear(nf, Config.class_num)

    def forward(self, x):
        f = self.backbone(x)
        return self.fc1(f), self.fc2(f), self.fc3(f), self.fc4(f)

def load_rec_checkpoint(model, path):
    print(f"Loading Rec weights: {path}")
    if not os.path.exists(path): raise FileNotFoundError(f"Missing: {path}")
    sd = torch.load(path, map_location='cuda')
    new_sd = {k.replace("_orig_mod.", ""): v for k, v in sd.items()}
    model.load_state_dict(new_sd, strict=True)
    return model

# ================= 数据加载器 (IO 加速) =================
class RawImageDataset(Dataset):
    def __init__(self, img_paths):
        self.img_paths = img_paths
    
    def __len__(self):
        return len(self.img_paths)
    
    def __getitem__(self, idx):
        path = self.img_paths[idx]
        # 只做最基本的 IO，SAHI 需要 PIL 格式
        img = Image.open(path).convert('RGB')
        return img, path

def collate_fn_raw(batch):
    # 不做 tensor转换，直接返回 list
    return batch[0] # batch_size=1, 直接解包

# ================= 逻辑工具函数 (保持原样) =================

def get_boxes_from_sahi(sahi_result, img_width, img_height):
    boxes = []
    scores = []
    labels = []
    for obj in sahi_result.object_prediction_list:
        bbox = obj.bbox
        x1, y1, x2, y2 = bbox.minx, bbox.miny, bbox.maxx, bbox.maxy
        score = obj.score.value
        boxes.append([
            max(0, x1) / img_width, max(0, y1) / img_height,
            min(img_width, x2) / img_width, min(img_height, y2) / img_height
        ])
        scores.append(score)
        labels.append(0) 
    return boxes, scores, labels

def flip_boxes_back(boxes, img_width):
    new_boxes = []
    for box in boxes:
        x1, y1, x2, y2 = box
        new_x1 = 1.0 - x2
        new_x2 = 1.0 - x1
        new_boxes.append([new_x1, y1, new_x2, y2])
    return new_boxes

# ================= 批处理推理管理器 =================
class BatchInferenceManager:
    def __init__(self, model, device):
        self.model = model
        self.device = device
        self.batch_queue = [] # 存放 tensor
        self.meta_queue = []  # 存放 (filename, tta_index)
        self.results = {}     # {filename: {tta_idx: [logits]}}
        
    def add_item(self, tensor, filename, tta_idx):
        self.batch_queue.append(tensor)
        self.meta_queue.append((filename, tta_idx))
        
        # 当积攒到一定数量，触发推理
        if len(self.batch_queue) >= Config.REC_BATCH_SIZE:
            self.flush()
            
    def flush(self):
        if not self.batch_queue:
            return
        
        # 堆叠 Batch
        input_tensor = torch.stack(self.batch_queue).to(self.device)
        
        # 推理
        with autocast():
            with torch.no_grad():
                # 5090 性能强悍，直接推理大 Batch
                p1, p2, p3, p4 = self.model(input_tensor)
                
        # 结果存回字典 (存 CPU numpy 节省显存)
        p1 = p1.cpu().numpy()
        p2 = p2.cpu().numpy()
        p3 = p3.cpu().numpy()
        p4 = p4.cpu().numpy()
        
        for i, (fname, tta_idx) in enumerate(self.meta_queue):
            if fname not in self.results:
                self.results[fname] = {}
            # 存储 logits: [4, 11]
            self.results[fname][tta_idx] = np.array([p1[i], p2[i], p3[i], p4[i]])
            
        # 清空队列
        self.batch_queue = []
        self.meta_queue = []

# ================= 主流程 =================
def predict_ultimate():
    # 1. 硬件加速设置
    device = torch.device("cuda:0")
    torch.backends.cudnn.benchmark = True
    torch.set_float32_matmul_precision('high') # 5090 核心优化: 开启 TF32
    
    # 2. 初始化模型
    print(">>> Initializing SAHI (YOLOv8)...")
    detection_model = AutoDetectionModel.from_pretrained(
        model_type='yolov8',
        model_path=Config.det_checkpoint,
        confidence_threshold=0.15,
        device=device
    )
    
    print(">>> Initializing Recognizer...")
    rec_model = RecognizerModel().to(device)
    rec_model = load_rec_checkpoint(rec_model, Config.rec_checkpoint)
    rec_model.eval()
    
    # 5090 核心优化: 编译模型
    if Config.USE_COMPILE:
        print(">>> Compiling Rec Model with torch.compile...")
        try:
            rec_model = torch.compile(rec_model, mode='reduce-overhead')
        except Exception as e:
            print(f"Compile failed (ignore if on windows/old torch): {e}")

    # 3. 准备变换 (保持原逻辑 TTA)
    base_trans = transforms.Compose([
        transforms.Resize(Config.rec_size),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])
    # 颜色增强比较慢，保留在 CPU 做以确保逻辑完全一致 (Random 行为)
    color_trans = transforms.Compose([
        transforms.Resize(Config.rec_size), 
        transforms.ColorJitter(0.2, 0.2, 0.2),
        transforms.ToTensor(), 
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])
    
    # 4. 数据集与 DataLoader
    test_folder = os.path.join(Config.dataset_path, 'mchar_test_a')
    imgs_list = sorted(glob.glob(os.path.join(test_folder, '*.png')) + glob.glob(os.path.join(test_folder, '*.jpg')))
    
    dataset = RawImageDataset(imgs_list)
    # 使用 DataLoader 预读取，消除 IO 等待
    loader = DataLoader(
        dataset, 
        batch_size=1, 
        shuffle=False, 
        num_workers=Config.NUM_WORKERS, 
        collate_fn=collate_fn_raw,
        pin_memory=True
    )
    
    manager = BatchInferenceManager(rec_model, device)
    
    print(f"Total Images: {len(imgs_list)}")
    print(">>> Starting Pipeline on RTX 5090...")
    
    # SAHI 目前难以 Batch 化 (内部逻辑复杂)，但在 5090 上单图推理极快
    # 我们主要利用流水线：SAHI 算图时，Rec 在算上一批图
    
    for img_pil, path in tqdm(loader):
        fname = os.path.basename(path)
        w, h = img_pil.size
        
        # --- Stage A: Detection TTA (逻辑完全保留) ---
        
        # 1. 原图
        res_orig = get_sliced_prediction(
            img_pil, detection_model,
            slice_height=Config.SLICE_H, slice_width=Config.SLICE_W,
            overlap_height_ratio=Config.OVERLAP_H, overlap_width_ratio=Config.OVERLAP_W,
            verbose=0
        )
        boxes_o, scores_o, labels_o = get_boxes_from_sahi(res_orig, w, h)
        
        # 2. 翻转
        img_flip = ImageOps.mirror(img_pil)
        res_flip = get_sliced_prediction(
            img_flip, detection_model,
            slice_height=Config.SLICE_H, slice_width=Config.SLICE_W,
            overlap_height_ratio=Config.OVERLAP_H, overlap_width_ratio=Config.OVERLAP_W,
            verbose=0
        )
        boxes_f, scores_f, labels_f = get_boxes_from_sahi(res_flip, w, h)
        boxes_f = flip_boxes_back(boxes_f, w)
        
        # 3. WBF 融合
        boxes_list = [boxes_o, boxes_f]
        scores_list = [scores_o, scores_f]
        labels_list = [labels_o, labels_f]
        
        if len(boxes_o) == 0 and len(boxes_f) == 0:
            final_boxes = [[0, 0, 1, 1]]
            final_scores = [0]
        else:
            final_boxes, final_scores, final_labels = weighted_boxes_fusion(
                boxes_list, scores_list, labels_list, weights=None, iou_thr=0.6, skip_box_thr=0.15
            )
            if len(final_boxes) == 0:
                final_boxes = [[0, 0, 1, 1]]
                final_scores = [0]
                
        # 取 Score 最高的一个
        best_idx = np.argmax(final_scores)
        x1_n, y1_n, x2_n, y2_n = final_boxes[best_idx]
        
        # --- Stage B: Crop & Pre-process (不立即推理，推入队列) ---
        x1, y1, x2, y2 = x1_n * w, y1_n * h, x2_n * w, y2_n * h
        bw, bh = x2-x1, y2-y1
        px, py = bw * Config.EXPAND_RATIO, bh * Config.EXPAND_RATIO
        real_x1 = max(0, x1 - px)
        real_y1 = max(0, y1 - py)
        real_x2 = min(w, x2 + px)
        real_y2 = min(h, y2 + py)
        
        try:
            crop = img_pil.crop((real_x1, real_y1, real_x2, real_y2))
            # 严格保留 TTA 逻辑: Base, Color, Base
            # 这里生成 Tensor，放入 Manager 等待批量推理
            manager.add_item(base_trans(crop), fname, 0)
            manager.add_item(color_trans(crop), fname, 1) # 这里包含 ColorJitter
            manager.add_item(base_trans(crop), fname, 2)
        except Exception:
            # 异常处理：推入全0 Tensor 保持索引对齐
            zero_t = torch.zeros(3, Config.rec_size[0], Config.rec_size[1])
            manager.add_item(zero_t, fname, 0)
            manager.add_item(zero_t, fname, 1)
            manager.add_item(zero_t, fname, 2)

    # 循环结束，处理剩余的 Batch
    manager.flush()
    
    # --- Stage C: 收集结果并解码 ---
    print(">>> Decoding Results...")
    char_map = [str(i) for i in range(10)] + ['']
    final_output = []
    
    # 按文件名顺序处理
    for fname in sorted(manager.results.keys()):
        res_dict = manager.results[fname]
        
        # 获取 3 个 TTA 的预测结果 [logits_tta1, logits_tta2, logits_tta3]
        # 每个 logits shape: [4, 11]
        preds = []
        for i in range(3):
            preds.append(res_dict[i]) # numpy array
            
        # TTA 融合逻辑：Softmax 后取平均 (保留原逻辑隐含意图，或直接 Logits 平均)
        # 原代码: F.softmax(preds[k], dim=1).mean(dim=0)
        # 这里我们在 CPU 上做 Softmax 和 Mean
        
        probs_stack = []
        for p in preds:
            # p: [4, 11]
            # Softmax on axis 1
            prob = np.exp(p) / np.sum(np.exp(p), axis=1, keepdims=True)
            probs_stack.append(prob)
            
        # Average [3, 4, 11] -> [4, 11]
        mean_prob = np.mean(probs_stack, axis=0)
        
        # 解码
        code = ''
        for char_idx in range(4):
            val = np.argmax(mean_prob[char_idx])
            if val < 10:
                code += char_map[val]
        
        final_output.append([fname, code])
        
    # Save
    df = pd.DataFrame(final_output, columns=['file_name', 'file_code'])
    csv_name = "submission_ultimate_5090.csv"
    df.to_csv(csv_name, index=False)
    print(f"Done! {csv_name}")

if __name__ == '__main__':
    # Windows/Linux 多进程保护
    torch.multiprocessing.freeze_support()
    predict_ultimate()