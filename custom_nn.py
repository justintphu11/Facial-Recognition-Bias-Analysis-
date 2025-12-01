import torch
import torch.nn as nn
import torch.nn.functional as F

class CelebACNN(nn.Module):
    def __init__(self, num_classes=40):
        super().__init__()
        self.conv_block1 = nn.Sequential(
            #This Conv2d layer increases the number of feature maps to 32
            nn.Conv2d(3, 32, kernel_size=3, stride=1, padding=1),
            #This BatchNorm layer normalizes the outputs of the Conv2d layer
            nn.BatchNorm2d(32),
            nn.ReLU(),
            #This MaxPool layer reduces the spatial dimensions by half
            nn.MaxPool2d(2),
            nn.Dropout(0.1)  # 🔹 Added small dropout in conv blocks
        )
        self.conv_block2 = nn.Sequential(
            #This Conv2d layer increases the number of feature maps to 64
            nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            #This MaxPool layer reduces the spatial dimensions by half
            nn.MaxPool2d(2),
            nn.Dropout(0.2)
        )
        self.conv_block3 = nn.Sequential(
            #This Conv2d layer increases the number of feature maps to 128
            nn.Conv2d(64, 128, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            #This MaxPool layer reduces the spatial dimensions by half
            nn.MaxPool2d(2),
            nn.Dropout(0.3)
        )
        #This means that the input image size is expected to be 64x64 pixels.
        self.fc1 = nn.Linear(128 * 8 * 8, 512)
        self.dropout = nn.Dropout(0.5)  # 🔹 Increased dropout for FC layers
        self.fc2 = nn.Linear(512, num_classes)

    def forward(self, x):
        x = self.conv_block1(x)
        x = self.conv_block2(x)
        x = self.conv_block3(x)
        x = x.view(x.size(0), -1)
        x = self.fc1(x)
        x = F.relu(x)
        x = self.dropout(x)
        x = self.fc2(x)
        return x