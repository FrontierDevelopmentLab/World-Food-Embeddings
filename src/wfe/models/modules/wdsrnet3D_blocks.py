import torch.nn.functional as F
from torch import nn
from torch.nn.utils import weight_norm


def conv3d_weightnorm(in_channels, out_channels, kernel_size, padding='same', **kwargs):
    return weight_norm(
        nn.Conv3d(
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=kernel_size,
            padding=padding,
            **kwargs,
        ),
    )


def conv2d_weightnorm(in_channels, out_channels, kernel_size, padding='same', **kwargs):
    return weight_norm(
        nn.Conv2d(
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=kernel_size,
            padding=padding,
            **kwargs,
        ),
    )


class LambdaLayer(nn.Module):
    def __init__(self, lambd):
        super().__init__()
        self.lambd = lambd

    def forward(self, x):
        return self.lambd(x)


def replicate_padding(pad=(1, 1, 1, 1, 1, 1)):
    return LambdaLayer(lambda x: F.pad(x, pad, mode='replicate'))


class ResBlockB(nn.Module):
    def __init__(self, in_channels, num_filters, expansion, kernel_size, linear=0.8):
        super().__init__()
        expansion = num_filters * expansion
        self.conv3d_1 = conv3d_weightnorm(
            in_channels, expansion, 1, padding='same',
        )
        self.conv3d_2 = conv3d_weightnorm(
            expansion, int(num_filters * linear), 1, padding='same',
        )
        self.conv3d_3 = conv3d_weightnorm(
            int(num_filters * linear), num_filters, kernel_size, padding='same',
        )
        self.relu = nn.ReLU()

    def forward(self, x_in):
        x = self.conv3d_1(x_in)
        x = self.relu(x)
        x = self.conv3d_2(x)
        x = self.conv3d_3(x)
        return x_in + x
