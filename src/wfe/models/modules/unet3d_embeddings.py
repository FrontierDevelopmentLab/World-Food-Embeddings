import numpy as np
import torch
from torch import nn


class UNet3DDownPath(nn.Module):
    def __init__(
        self,
        in_channels,
        kernel_size=3,
        relu_type=None,
        use_batch_norm=False,
        header=nn.Linear(512 * 5 * 224 * 224, out_features=1024),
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

        self.header = header

        self.dconv_down1 = double_conv3D(
            in_channels=in_channels,
            out_channels=64,
            kernel_size=kernel_size,
            relu_type=relu_type,
            use_batch_norm=use_batch_norm,
        )  # (3,5,224,224)  #(64,5,224,224)
        self.dconv_down2 = double_conv3D(
            in_channels=64,
            out_channels=128,
            kernel_size=kernel_size,
            relu_type=relu_type,
            use_batch_norm=use_batch_norm,
        )  # (64,5,224,224)  #(128,5,224,224)
        self.dconv_down3 = double_conv3D(
            in_channels=128,
            out_channels=256,
            kernel_size=kernel_size,
            relu_type=relu_type,
            use_batch_norm=use_batch_norm,
        )  # (128,5,224,224)  #(256,5,224,224)
        self.dconv_down4 = double_conv3D(
            in_channels=256,
            out_channels=512,
            kernel_size=kernel_size,
            relu_type=relu_type,
            use_batch_norm=use_batch_norm,
        )  # (256,5,224,224)  #(512,5,224,224)

    def upsample_clamp(self, x, min=0, max=255):
        s = self.upsample.scale_factor
        B, C, T, H, W = x.shape
        # x = x.contiguous().view(B, C*T, H, W)
        x = x.reshape(B, C * T, H, W)
        x = self.upsample(x)
        x = x.reshape(B, C, T, int(H * s[0]), int(W * s[1]))
        return x.clamp(min=min, max=max)

    def forward(self, x):

        conv1 = self.dconv_down1(x)
        x = self.maxpool(conv1)

        conv2 = self.dconv_down2(x)
        x = self.maxpool(conv2)

        conv3 = self.dconv_down3(x)
        x = self.maxpool(conv3)

        x = self.dconv_down4(x)
        embeddings = torch.flatten(x)

        if self.header:
            embeddings = self.header(x)

        return embeddings


class UNet3DUpPath(nn.Module):
    def __init__(
        self,
        encoder,
        time_window=5,
        kernel_size=3,
        n_class=1,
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
        self.encoder = encoder
        self.maxpool = nn.MaxPool3d(kernel_size=(1, 2, 2), stride=(1, 2, 2))
        self.upsample = nn.Upsample(
            scale_factor=(2, 2), mode='bicubic', align_corners=True,
        )

        self.dconv_up3 = double_conv3D(
            in_channels=256 + 512,
            out_channels=256,
            kernel_size=kernel_size,
            relu_type=relu_type,
            use_batch_norm=use_batch_norm,
        )
        self.dconv_up2 = double_conv3D(
            in_channels=128 + 256,
            out_channels=128,
            kernel_size=kernel_size,
            relu_type=relu_type,
            use_batch_norm=use_batch_norm,
        )
        self.dconv_up1 = double_conv3D(
            in_channels=64 + 128,
            out_channels=64,
            kernel_size=kernel_size,
            relu_type=relu_type,
            use_batch_norm=use_batch_norm,
        )  # (64,5,224,224)

        self.conv_last = nn.Conv3d(
            64,
            n_class,
            kernel_size=(time_window, 1, 1),
        )  # (1,1,224,224)
        # kernel_size=(1, 1, 1))

        self.module_shape = 8

    def upsample_clamp(self, x, min=0, max=255):
        s = self.upsample.scale_factor
        B, C, T, H, W = x.shape
        # x = x.contiguous().view(B, C*T, H, W)
        x = x.reshape(B, C * T, H, W)
        x = self.upsample(x)
        x = x.reshape(B, C, T, int(H * s[0]), int(W * s[1]))
        return x.clamp(min=min, max=max)

    def forward(self, *in_x):
        features = self.encoder(*in_x)
        features = features[1:]

        dconv_down4 = features[3]
        dconv_down3 = features[2]
        dconv_down2 = features[1]
        dconv_down1 = features[0]

        x = self.upsample_clamp(dconv_down4)

        x = torch.cat([x, dconv_down3], dim=1)  # concat on C dim

        x = self.dconv_up3(x)
        x = self.upsample_clamp(x)
        x = torch.cat([x, dconv_down2], dim=1)

        x = self.dconv_up2(x)
        x = self.upsample_clamp(x)
        x = torch.cat([x, dconv_down1], dim=1)

        x = self.dconv_up1(x)

        x = self.conv_last(x)
        out = x.squeeze(dim=1)  # squeeze singular time dimension

        return out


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
