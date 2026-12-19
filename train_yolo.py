import os
from ultralytics import YOLO

def train():
    # ================= 修改这里 =================
    # 原代码: model = YOLO('yolov8x.pt')
    # 修改后: 指向你上传的本地文件路径
    local_weight_path = './pretrained/yolov8x.pt'
    
    if not os.path.exists(local_weight_path):
        raise FileNotFoundError(f"找不到权重文件: {local_weight_path}，请先手动下载并上传！")
    
    print(f"正在从本地加载模型: {local_weight_path}")
    model = YOLO(local_weight_path) 
    # ===========================================
    
    # 开始训练
    model.train(
        data='mchar_yolo.yaml',
        epochs=40,           
        imgsz=640,           
        batch=32,            
        device=0,
        workers=8,
        project='checkpoints_yolo',
        name='yolov8x_run',
        augment=True,        
        exist_ok=True,
        half=True,           
        optimizer='AdamW',
        lr0=1e-3
    )

if __name__ == '__main__':
    train()