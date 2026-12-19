# Street View Digit Recognition

Multi-digit recognition with DenseNet and EfficientNet, plus detection and sliced inference experiments.

## Recognition and detection

The initial AI project uses DenseNet and EfficientNet for multi-digit recognition. The computer vision extension adds detector training, image slicing and prediction fusion. The shared classifiers are stored once.

| File | Role |
| --- | --- |
| `densenet.py`, `efficientnet.py` | Train and evaluate the classifiers |
| `essemble_efficientnet_and_densenet.py` | Combine the two prediction streams |
| `convert_to_yolo.py`, `train_yolo.py` | Prepare labels and train the detector |
| `predict_with_sahi.py` | Sliced detection and recognition using SAHI and weighted box fusion |
| `cut.py` | Earlier detector and recognizer training draft |

## Setup

The classifier scripts use PyTorch, torchvision, pandas, NumPy, Pillow, requests, matplotlib, tqdm and torchsummary. The extension also uses Ultralytics, SAHI, timm, safetensors and ensemble-boxes. Select compatible CUDA builds and review the paths before training.

Provide `mchar_data_list_0515.csv` for the original data loader. Review the dataset URLs before running the loader. The detector script expects `mchar_yolo.yaml`. Supply the dataset, configuration and matching model checkpoints separately.

## Incomplete draft

The local `cut.py` ended partway through `Trainer.predict` at line 418. Its training routines are preserved. The incomplete prediction method now raises an explicit error and retains the available fragment as comments. The separate `predict_with_sahi.py` script contains the sliced inference implementation.
