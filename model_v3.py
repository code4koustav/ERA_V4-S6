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

        drop_out_val = 0.05

        # INPUT: 28x28

        # CONVOLUTION LAYER 1
        self.conv1 = nn.Conv2d(1, 6, 3, padding=1) 
        self.bn1 = nn.BatchNorm2d(6)
        self.do1 = nn.Dropout2d(drop_out_val)

        # CONVOLUTION LAYER 2
        self.conv2 = nn.Conv2d(6, 6, 3, padding=1)
        self.bn2 = nn.BatchNorm2d(6)
        self.do2 = nn.Dropout2d(drop_out_val)

        # CONVOLUTION LAYER 3
        self.conv3 = nn.Conv2d(6, 6, 3, padding=1)
        self.bn3 = nn.BatchNorm2d(6)
        self.do3 = nn.Dropout2d(drop_out_val)

        # TRANSITION LAYER 1
        self.pool1 = nn.MaxPool2d(2, 2)
        self.conv_t1 = nn.Conv2d(6, 8, 1)
        self.bn_t1 = nn.BatchNorm2d(8)
        self.do_t1 = nn.Dropout2d(drop_out_val)

        # CONVOLUTION LAYER 4
        self.conv4 = nn.Conv2d(8, 8, 3, padding=1)
        self.bn4 = nn.BatchNorm2d(8)
        self.do4 = nn.Dropout2d(drop_out_val)

        # CONVOLUTION LAYER 5
        self.conv5 = nn.Conv2d(8, 8, 3, padding=1)
        self.bn5 = nn.BatchNorm2d(8)
        self.do5 = nn.Dropout2d(drop_out_val)

        # TRANSITION LAYER 2
        self.pool2 = nn.MaxPool2d(2, 2)
        self.conv_t2 = nn.Conv2d(8, 10, 1)
        self.bn_t2 = nn.BatchNorm2d(10)
        self.do_t2 = nn.Dropout2d(drop_out_val)

        # CONVOLUTION LAYER 6
        self.conv6 = nn.Conv2d(10, 10, 3, padding=1)
        self.bn6 = nn.BatchNorm2d(10)
        self.do6 = nn.Dropout2d(drop_out_val)

        # CONVOLUTION LAYER 7
        self.conv7 = nn.Conv2d(10, 12, 3, padding=1)

        # GAP
        self.gap = nn.AvgPool2d(7)

        # FINAL LINEAR LAYER
        self.linear1 = nn.Linear(12, 10)

    def forward(self, x):
        x = self.pool1(self.do3(self.bn3(F.relu(self.conv3(
                self.do2(self.bn2(F.relu(self.conv2(
                self.do1(self.bn1(F.relu(self.conv1(x)))))))))))))

        x = self.pool2(self.do5(self.bn5(F.relu(self.conv5(
                self.do4(self.bn4(F.relu(self.conv4(
                self.do_t1(self.bn_t1(F.relu(self.conv_t1(x)))))))))))))

        x = F.relu(self.conv7(
                self.do6(self.bn6(F.relu(self.conv6(
                self.do_t2(self.bn_t2(F.relu(self.conv_t2(x))))))))))

        x = self.gap(x)
        x = x.view(-1, 12)
        x = self.linear1(x)
        return F.log_softmax(x, dim=1)
