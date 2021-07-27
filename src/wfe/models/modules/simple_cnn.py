from pytorch_lightning import LightningModule
from torch import nn


class CNN3D(LightningModule):
    def __init__(self, in_channels, relu_type=None, use_batch_norm=False, kernel_size=3, padding=1):
        super().__init__()
        self.conv = nn.Sequential(
            # input (B,T,H,W)
            nn.Conv3d(
                in_channels, out_channels=64,
                kernel_size=kernel_size,
                stride=1,
                padding=padding,
            ),  # (64,5,H,W)
            nn.ReLU(inplace=True),
            nn.Conv3d(
                in_channels=64, out_channels=64,
                kernel_size=kernel_size,
                stride=1,
                padding=padding,
            ),   # (64,5,H,W)
            nn.ReLU(inplace=True),
            nn.Conv3d(
                in_channels=64, out_channels=64,
                kernel_size=kernel_size,
                stride=1,
                padding=padding,
            ),   # (64,5,H,W)
            nn.ReLU(inplace=True),
            nn.Conv3d(
                in_channels=64, out_channels=1,
                kernel_size=kernel_size,
                stride=1,
                padding=padding,
            ),    # (1,5,H,W)
            # output 3d conv
            nn.ReLU(inplace=True),

            Lambda(lambda x: x.squeeze(1)),
            # reduce dimension
            nn.Conv2d(
                in_channels=5, out_channels=3,
                kernel_size=kernel_size,
                stride=1,
            ),  # input (1,5,100,100)  output (1,3,100,100)
            nn.ReLU(inplace=True),

            nn.Conv2d(
                in_channels=3, out_channels=1,
                kernel_size=kernel_size,
                padding=2,
            ),
            Lambda(lambda x: x.squeeze(1)),
            # input (1,3,100,100)  output (1,1,100,100)
            # nn.ReLU(inplace=True),
            # nn.Flatten(),
            # nn.Linear(in_features=48400, out_features=224*224),
        )

    def forward(self, x):
        res = self.conv(x)
        return res


class Lambda(nn.Module):
    def __init__(self, func):
        super().__init__()
        self.func = func

    def forward(self, x):
        return self.func(x)
