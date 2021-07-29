import torch
from torch import nn
from wfe.models.modules.conv_blocks import double_conv3D


class UNet3DEncoder(nn.Module):
    def __init__(
        self,
        in_channels,
        kernel_size=3,
        relu_type=None,
        use_batch_norm=False,
    ):
        """
        :param in_channels:
        :param n_class:
        :param pad_input_if_needed: inputs size should be divisible by 8
            (otherwise there is an error at concat). if true inputs are
            padded to fit this constraint.
        :param relu_type: str, one of {"ReLU"(default)|"PReLU"|"LeakyReLU"}.
        :param use_batch_norm: bool (default: False).
        """
        super().__init__()

        self.down_conv1 = double_conv3D(
            in_channels=in_channels,
            out_channels=64,
            kernel_size=kernel_size,
            relu_type=relu_type,
            use_batch_norm=use_batch_norm,
        )
        self.down_conv2 = double_conv3D(
            in_channels=64,
            out_channels=128,
            kernel_size=kernel_size,
            relu_type=relu_type,
            use_batch_norm=use_batch_norm,
        )
        self.down_conv3 = double_conv3D(
            in_channels=128,
            out_channels=256,
            kernel_size=kernel_size,
            relu_type=relu_type,
            use_batch_norm=use_batch_norm,
        )
        self.down_conv4 = double_conv3D(
            in_channels=256,
            out_channels=512,
            kernel_size=kernel_size,
            relu_type=relu_type,
            use_batch_norm=use_batch_norm,
        )
        self.max_pool1 = nn.MaxPool3d(kernel_size=(1, 2, 2), stride=(1, 2, 2))
        self.max_pool2 = nn.MaxPool3d(kernel_size=(1, 2, 2), stride=(1, 2, 2))
        self.max_pool3 = nn.MaxPool3d(kernel_size=(1, 2, 2), stride=(1, 2, 2))
        self.adaptive_avg_pool_3d = nn.AdaptiveAvgPool3d(1)
        self.head = nn.Linear(512, 1)

    def forward(self, x):
        x = self.down_conv1(x)
        x = self.max_pool1(x)
        x = self.down_conv2(x)
        x = self.max_pool2(x)
        x = self.down_conv3(x)
        x = self.max_pool3(x)
        x = self.down_conv4(x)
        x = self.adaptive_avg_pool_3d(x)
        x = torch.flatten(x)
        x = self.head(x)

        return x
