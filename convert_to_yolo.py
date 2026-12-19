import os
import json
import shutil
import numpy as np
from tqdm import tqdm
from PIL import Image

# 配置
data_root = "./dataset"
output_root = "./dataset_yolo"

# 创建文件夹结构
for split in ['train', 'val']:
    os.makedirs(f"{output_root}/images/{split}", exist_ok=True)
    os.makedirs(f"{output_root}/labels/{split}", exist_ok=True)

def convert(split_name, json_file, img_folder):
    print(f"Converting {split_name}...")
    labels = json.load(open(json_file, 'r'))
    
    # 所有的图片文件
    all_imgs = os.listdir(img_folder)
    # 过滤掉不在 json 里的
    valid_imgs = [x for x in all_imgs if x in labels]
    
    for img_name in tqdm(valid_imgs):
        # 1. 复制图片 (或者建立软链接以节省空间)
        src_img = os.path.join(img_folder, img_name)
        dst_img = os.path.join(output_root, 'images', split_name, img_name)
        shutil.copy(src_img, dst_img)
        
        # 2. 读取图片尺寸
        try:
            img = Image.open(src_img)
            w_img, h_img = img.size
        except:
            continue
            
        # 3. 处理标签
        label_info = labels[img_name]
        
        # 计算包含所有字符的大框 (检测门牌整体)
        arr_left = np.array(label_info['left'])
        arr_top = np.array(label_info['top'])
        arr_width = np.array(label_info['width'])
        arr_height = np.array(label_info['height'])
        
        x1 = np.min(arr_left)
        y1 = np.min(arr_top)
        x2 = np.max(arr_left + arr_width)
        y2 = np.max(arr_top + arr_height)
        
        # 转换为 YOLO 格式 (归一化 center_x, center_y, w, h)
        dw = 1. / w_img
        dh = 1. / h_img
        
        w_box = x2 - x1
        h_box = y2 - y1
        x_center = x1 + w_box / 2.0
        y_center = y1 + h_box / 2.0
        
        # 归一化
        x_center *= dw
        w_box *= dw
        y_center *= dh
        h_box *= dh
        
        # 写入 txt (类别 0 代表 license_plate/number_block)
        txt_name = img_name.replace('.png', '.txt').replace('.jpg', '.txt')
        with open(os.path.join(output_root, 'labels', split_name, txt_name), 'w') as f:
            f.write(f"0 {x_center} {y_center} {w_box} {h_box}\n")

# 执行转换
convert('train', f'{data_root}/mchar_train.json', f'{data_root}/mchar_train')
convert('val', f'{data_root}/mchar_val.json', f'{data_root}/mchar_val')

# 生成 dataset.yaml
yaml_content = f"""
path: {os.path.abspath(output_root)}
train: images/train
val: images/val
names:
  0: number_plate
"""
with open("mchar_yolo.yaml", "w") as f:
    f.write(yaml_content)

print("数据转换完成！")