import numpy as np
from torch import nn


def choose_relu_type(relu_type=None):
    """
    A choice between different ReLU variants
    {"ReLU" (default), "PReLU", "LeakyReLU"}.
    """
    if relu_type is None or relu_type == 'ReLU':
        relu = nn.ReLU(inplace=True)
    elif relu_type == 'PReLU':
        relu = nn.PReLU()
    elif relu_type == 'LeakyReLU':
        nn.LeakyReLU(inplace=True)
    else:
        raise NotImplementedError(f'{relu_type}')
    return relu


def double_conv(
    in_channels,
    out_channels,
    kernel_size=3,
    relu_type=None,
    use_batch_norm=False,
):
    # padding same mode
    padding = kernel_size // 2
    relu = choose_relu_type(relu_type)
    if not use_batch_norm:
        bn = nn.Sequential()  # simulate the identity
    else:
        bn = nn.BatchNorm2d(out_channels)
    conv = nn.Sequential(
        nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=kernel_size,
            padding=padding,
        ),
        relu,
        nn.Conv2d(
            out_channels,
            out_channels,
            kernel_size=kernel_size,
            padding=padding,
        ),
        relu,
        bn,
    )
    return conv


def double_conv3D(
    in_channels,
    out_channels,
    kernel_size=3,
    relu_type=None,
    use_batch_norm=False,
):
    # padding same mode
    padding = tuple([np.array(kernel_size) // 2])
    relu = choose_relu_type(relu_type)
    if not use_batch_norm:
        bn = nn.Sequential()  # simulate the identity
    else:
        bn = nn.BatchNorm3d(out_channels)
    conv = nn.Sequential(
        nn.Conv3d(
            in_channels,
            out_channels,
            kernel_size=kernel_size,
            stride=1,
            padding=padding,
        ),
        relu,
        nn.Conv3d(
            out_channels,
            out_channels,
            kernel_size=kernel_size,
            stride=1,
            padding=padding,
        ),
        relu,
        bn,
    )
    return conv
