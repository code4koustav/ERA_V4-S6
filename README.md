## ERA V4 — Session 6 (MNIST CNN Experiments)

![status](https://img.shields.io/badge/dataset-MNIST-blue) ![framework](https://img.shields.io/badge/framework-PyTorch-red) ![license](https://img.shields.io/badge/license-MIT-green)

This repository contains three iterative CNN model versions for MNIST classification along with utilities and experiment notebooks. The focus is on designing compact, well-regularized models and understanding their impact on accuracy and parameter count.


### Repository Contents

- `utils.py`: Data and training utilities
  - `download_MNIST_data()`: Downloads MNIST and applies train/test transforms (augmentation on train, normalization on both).
  - `data_loader(train, test, batch_size)`: Creates train/test `DataLoader`s with CUDA-aware settings.
  - `get_statistics(train, train_loader)`: Prints dataset stats and shows sample shapes; quick visual to verify inputs.
  - `train_model(model, device, train_loader, optimizer)`: One-epoch training loop using NLL loss, tqdm progress, and running accuracy.
  - `test_model(model, device, test_loader)`: Evaluation loop returning average loss and printing accuracy.

- `model_v1.py`: Baseline CNN
  - 7 Conv layers arranged in 3 blocks with two MaxPool transitions and a final GAP → Linear(24→10).
  - No batch norm or dropout. Uses `log_softmax` head (for NLL loss).

- `model_v2.py`: Regularized CNN (BN + Dropout)
  - Builds on v1 by adding BatchNorm and Dropout after each conv, keeping similar topology and GAP classifier.
  - Improves training stability and test accuracy significantly.

- `model_v3.py`: Lightweight CNN (<8k target params)
  - Reduces channels aggressively (6→8→10→12), uses BN+Dropout, and GAP; designed for parameter efficiency.
  - Intended to balance compactness with accuracy; paired with Adam optimizer and ReduceLROnPlateau scheduler in the notebook.

- `Experiment_1.ipynb`, `Experiment_2.ipynb`, `Experiment_3.ipynb`: Notebooks running each model version with data setup, model summary, and training/evaluation logs.

### How to Run

1. Install dependencies (PyTorch, torchvision, matplotlib, tqdm, torchsummary).
2. Run any experiment notebook (`Experiment_1.ipynb`, `Experiment_2.ipynb`, or `Experiment_3.ipynb`) or import the models and utilities in your own script.
3. Example (script):

```python
from utils import download_MNIST_data, data_loader, train_model, test_model
from model_v3 import Net
import torch.optim as optim, torch

train, test = download_MNIST_data()
train_loader, test_loader = data_loader(train, test, batch_size=64)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = Net().to(device)
optimizer = optim.Adam(model.parameters(), lr=0.001)
for epoch in range(1, 6):
    train_model(model, device, train_loader, optimizer)
    test_model(model, device, test_loader)
```

### Model Comparison

| Version | Params | Best Test Acc. | Key Features | Optimizer/Scheduler |
|---|---:|---:|---|---|
| v1 | 19,390 | ~11% (stalled) | 7 conv blocks, GAP, no BN/Dropout | SGD (momentum) |
| v2 | ~19,678 | 99.21% (≈epoch 14) | BN + Dropout after convs, GAP | SGD (momentum) |
| v3 | 4,290 | 98.31% (epoch 15) | Lightweight channels, BN + Dropout, GAP | Adam + ReduceLROnPlateau |

### Model Evolution and Evaluation

- **v1 (Baseline, no BN/Dropout)**
  - Params: 19,390 (from `torchsummary`)
  - Observed behavior (Experiment_1): Model did not learn; accuracy plateaued around 11% despite large capacity.
  - Key issue: Lack of normalization/regularization plus optimization settings likely hindered effective learning.

- **v2 (BN + Dropout regularization)**
  - Params: ~19,678 (from `torchsummary`)
  - Test accuracy progression (Experiment_2 excerpts):
    - Epoch 1: 94.97%
    - Epoch 3: 97.48%
    - Epoch 5: 98.53%
    - Best reported: 99.21% (around epoch 14 in the notebook summary)
  - Takeaway: BN and Dropout markedly improved optimization and generalization compared to v1.

- **v3 (Lightweight, Adam + LR scheduler)**
  - Target: < 8k params, > 99.4% test accuracy within 15 epochs
  - Actual (Experiment_3):
    - Params (from `torchsummary`): 4,290
    - Best test accuracy observed: 98.31% (epoch 15)
  - Optimizer/scheduler: Adam (lr=1e-3), `ReduceLROnPlateau` on validation loss.
  - Takeaway: Meets parameter budget but falls short of 99.4%; additional capacity or training tweaks may be needed.

### Model v3 Summary (from Experiment_3)

```text
----------------------------------------------------------------
        Layer (type)               Output Shape         Param #
================================================================
            Conv2d-1            [-1, 6, 28, 28]              60
       BatchNorm2d-2            [-1, 6, 28, 28]              12
         Dropout2d-3            [-1, 6, 28, 28]               0
            Conv2d-4            [-1, 6, 28, 28]             330
       BatchNorm2d-5            [-1, 6, 28, 28]              12
         Dropout2d-6            [-1, 6, 28, 28]               0
            Conv2d-7            [-1, 6, 28, 28]             330
       BatchNorm2d-8            [-1, 6, 28, 28]              12
         Dropout2d-9            [-1, 6, 28, 28]               0
        MaxPool2d-10            [-1, 6, 14, 14]               0
           Conv2d-11            [-1, 8, 14, 14]              56
      BatchNorm2d-12            [-1, 8, 14, 14]              16
        Dropout2d-13            [-1, 8, 14, 14]               0
           Conv2d-14            [-1, 8, 14, 14]             584
      BatchNorm2d-15            [-1, 8, 14, 14]              16
        Dropout2d-16            [-1, 8, 14, 14]               0
           Conv2d-17            [-1, 8, 14, 14]             584
      BatchNorm2d-18            [-1, 8, 14, 14]              16
        Dropout2d-19            [-1, 8, 14, 14]               0
        MaxPool2d-20              [-1, 8, 7, 7]               0
           Conv2d-21             [-1, 10, 7, 7]              90
      BatchNorm2d-22             [-1, 10, 7, 7]              20
        Dropout2d-23             [-1, 10, 7, 7]               0
           Conv2d-24             [-1, 10, 7, 7]             910
      BatchNorm2d-25             [-1, 10, 7, 7]              20
        Dropout2d-26             [-1, 10, 7, 7]               0
           Conv2d-27             [-1, 12, 7, 7]           1,092
        AvgPool2d-28             [-1, 12, 1, 1]               0
----------------------------------------------------------------
Total params: 4,290
```

### Model v3 Training Log (full)

Train: Loss=0.3676 Batch_id=937 Accuracy=63.21: 100%|██████████| 938/938 [00:24<00:00, 38.25it/s]

Test: Average loss: 0.2846, Accuracy: 9292/10000 (92.92%)

.......................................................................................................................................
Epoch : 2

Train: Loss=0.4298 Batch_id=937 Accuracy=88.19: 100%|██████████| 938/938 [00:24<00:00, 37.98it/s]

Test: Average loss: 0.1606, Accuracy: 9562/10000 (95.62%)

.......................................................................................................................................
Epoch : 3

Train: Loss=0.1392 Batch_id=937 Accuracy=90.75: 100%|██████████| 938/938 [00:25<00:00, 37.52it/s]

Test: Average loss: 0.1138, Accuracy: 9655/10000 (96.55%)

.......................................................................................................................................
Epoch : 4

Train: Loss=0.0540 Batch_id=937 Accuracy=92.41: 100%|██████████| 938/938 [00:25<00:00, 37.29it/s]

Test: Average loss: 0.1009, Accuracy: 9709/10000 (97.09%)

.......................................................................................................................................
Epoch : 5

Train: Loss=0.1061 Batch_id=937 Accuracy=93.27: 100%|██████████| 938/938 [00:25<00:00, 36.58it/s]

Test: Average loss: 0.0863, Accuracy: 9743/10000 (97.43%)

.......................................................................................................................................
Epoch : 6

Train: Loss=0.1294 Batch_id=937 Accuracy=93.65: 100%|██████████| 938/938 [00:25<00:00, 37.41it/s]

Test: Average loss: 0.0788, Accuracy: 9779/10000 (97.79%)

.......................................................................................................................................
Epoch : 7

Train: Loss=0.0504 Batch_id=937 Accuracy=94.26: 100%|██████████| 938/938 [00:25<00:00, 36.95it/s]

Test: Average loss: 0.0762, Accuracy: 9770/10000 (97.70%)

.......................................................................................................................................
Epoch : 8

Train: Loss=0.0890 Batch_id=937 Accuracy=94.69: 100%|██████████| 938/938 [00:25<00:00, 36.99it/s]

Test: Average loss: 0.0687, Accuracy: 9789/10000 (97.89%)

.......................................................................................................................................
Epoch : 9

Train: Loss=0.1024 Batch_id=937 Accuracy=94.86: 100%|██████████| 938/938 [00:25<00:00, 36.91it/s]

Test: Average loss: 0.0714, Accuracy: 9782/10000 (97.82%)

.......................................................................................................................................
Epoch : 10

Train: Loss=0.1928 Batch_id=937 Accuracy=95.12: 100%|██████████| 938/938 [00:25<00:00, 36.94it/s]

Test: Average loss: 0.0610, Accuracy: 9802/10000 (98.02%)

.......................................................................................................................................
Epoch : 11

Train: Loss=0.0807 Batch_id=937 Accuracy=95.36: 100%|██████████| 938/938 [00:25<00:00, 36.94it/s]

Test: Average loss: 0.0594, Accuracy: 9813/10000 (98.13%)

.......................................................................................................................................
Epoch : 12

Train: Loss=0.4812 Batch_id=937 Accuracy=95.34: 100%|██████████| 938/938 [00:25<00:00, 36.55it/s]

Test: Average loss: 0.0560, Accuracy: 9821/10000 (98.21%)

.......................................................................................................................................
Epoch : 13

Train: Loss=0.0851 Batch_id=937 Accuracy=95.50: 100%|██████████| 938/938 [00:25<00:00, 36.50it/s]

Test: Average loss: 0.0569, Accuracy: 9813/10000 (98.13%)

.......................................................................................................................................
Epoch : 14

Train: Loss=0.1026 Batch_id=937 Accuracy=95.72: 100%|██████████| 938/938 [00:25<00:00, 36.40it/s]

Test: Average loss: 0.0570, Accuracy: 9816/10000 (98.16%)

.......................................................................................................................................
Epoch : 15

Train: Loss=0.0800 Batch_id=937 Accuracy=95.81: 100%|██████████| 938/938 [00:25<00:00, 36.39it/s]

Test: Average loss: 0.0531, Accuracy: 9831/10000 (98.31%)

.......................................................................................................................................


