# FDU AI PJ1: Street View Digit Recognition

A PyTorch course project for MCHAR multi-digit recognition using DenseNet, EfficientNet and an ensemble.

## Files

`densenet.py` and `efficientnet.py` train and predict with the respective models.

`ensemble_efficientnet_and_densenet.py` loads two checkpoints for ensemble prediction.

## Dependencies

Python, PyTorch, torchvision, pandas, NumPy, Pillow, requests, matplotlib, tqdm and torchsummary are required.

Versions were not pinned. Choose compatible PyTorch and torchvision builds for the platform. The scripts use CUDA.

## Data and use

The training scripts read `mchar_data_list_0515.csv` and download and extract data from its links into `dataset/`.

The list, dataset, trained weights and report are not included. Obtain suitable data separately and check the paths before running.

From the project root, run `python densenet.py` or `python efficientnet.py`. Training writes checkpoints and predictions.

Check checkpoint and test data paths in the ensemble script before running it.

## Status

Dependencies were not installed and the scripts were not run during curation. Compatibility and results remain unverified.