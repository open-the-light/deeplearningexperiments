import torch
import torch.nn as nn


class AlexNet(nn.Module):
    def __init__(self):
        super(AlexNet, self).__init__()

        self.convblock1 = nn.Sequential(
            nn.Conv2d(in_channels=3, out_channels=96, kernel_size=11, stride=4),
            nn.MaxPool2d(kernel_size=3, stride=2),
            nn.Conv2d(in_channels=96, out_channels=256, kernel_size=5, padding=2),
            nn.MaxPool2d(kernel_size=3, stride=2)
        )

        self.convblock2 = nn.Sequential(
            nn.Conv2d(in_channels=256, out_channels=384, kernel_size=3, padding=1),
            nn.Conv2d(in_channels=384, out_channels=384, kernel_size=3, padding=1),
            nn.Conv2d(in_channels=384, out_channels=256, kernel_size=3, padding=1),
            nn.MaxPool2d(kernel_size=3, stride=2)
        )

        self.classify_layer = nn.Sequential(
            nn.Flatten(),
            nn.Linear(in_features=5 * 5 * 256, out_features=512),
            nn.Dropout(),
            nn.Linear(in_features=512, out_features=512),
            nn.Dropout(),
            nn.Linear(in_features=512, out_features=10)
        )

    def forward(self, x):
        x = self.convblock1(x)
        x = self.convblock2(x)
        x = self.classify_layer(x)
        return x