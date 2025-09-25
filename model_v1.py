import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torchvision import datasets, transforms
import matplotlib.pyplot as plt
from tqdm import tqdm

class Net(nn.Module):

    def __init__(self):
        super().__init__()

        # INPUT: 28x28, RF = 1, J = 1

        # CONVOLUTION LAYER 1
        self.conv1 = nn.Conv2d(in_channels=1, out_channels=12, kernel_size=(3,3), padding=1)
        # Output: 28x28, RF = 3 (1 + (3-1)*1)

        # CONVOLUTION LAYER 2
        self.conv2 = nn.Conv2d(12, 24, 3, padding=1)
        # Output: 28x28, RF = 5 (3 + (3-1)*1)

        # CONVOLUTION LAYER 3
        self.conv3  = nn.Conv2d(24, 36, 3, padding=1)
        # Output: 28x28, RF = 7 (5 + (3-1)*1)

        # TRANSITION LAYER 1
        self.pool1 = nn.MaxPool2d(2, 2)
        # Output: 14x14, RF = 8 (7 + (2-1)*1)

        self.conv_t1 = nn.Conv2d(36, 12, 1)
        # Output: 14x14, RF = 8 (1x1 conv does not change RF)

        # CONVOLUTION LAYER 4
        self.conv4 = nn.Conv2d(12, 12, 3, padding=1)
        # Output: 14x14, RF = 12 (8 + (3-1)*2)

        # CONVOLUTION LAYER 5
        self.conv5  = nn.Conv2d(12, 24, 3, padding=1)
        # Output: 14x14, RF = 16 (12 + (3-1)*2)

        # TRANSITION LAYER 2
        self.pool2 = nn.MaxPool2d(2, 2)
        # Output: 7x7, RF = 18 (16 + (2-1)*2)

        self.conv_t2  = nn.Conv2d(24, 12, 1)
        # Output: 7x7, RF = 18 (1x1 conv no change)

        # CONVOLUTION LAYER 6
        self.conv6 = nn.Conv2d(12, 12, 3, padding=1)
        # Output: 7x7, RF = 26 (18 + (3-1)*4)

        # CONVOLUTION LAYER 7
        self.conv7 = nn.Conv2d(12, 24, 3, padding=1)
        # Output: 7x7, RF = 34 (26 + (3-1)*4)

        self.gap = nn.AvgPool2d(7)
        # Output: 1x1
        # RF = 58 (34 + (7-1)*4), J=4
        
        self.linear1 = nn.Linear(24, 10)

    def forward(self, x):

        x = self.pool1(F.relu(self.conv3(F.relu(self.conv2(F.relu(self.conv1(x)))))))
        x = self.pool2(F.relu(self.conv5(F.relu(self.conv4(F.relu(self.conv_t1(x)))))))
        x = F.relu(self.conv7(F.relu(self.conv6(F.relu(self.conv_t2(x))))))
        x = self.gap(x)
        x = x.view(-1, 24)
        x = self.linear1(x)

        return F.log_softmax(x,dim=1)

