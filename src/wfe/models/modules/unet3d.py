import numpy as np
import torch
from torch import nn


class UNet3D(nn.Module):

    def __init__(
        self,
        in_channels,
        time_window=5,
        kernel_size=3,
        n_class=1,
        pad_input_if_needed=False,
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

        self.dconv_down1 = double_conv3D(
            in_channels=in_channels, out_channels=64,
            kernel_size=kernel_size,
            relu_type=relu_type, use_batch_norm=use_batch_norm,
        )  # (3,5,224,224)  #(64,5,224,224)
        self.dconv_down2 = double_conv3D(
            in_channels=64, out_channels=128,
            kernel_size=kernel_size,
            relu_type=relu_type, use_batch_norm=use_batch_norm,
        )  # (64,5,224,224)  #(128,5,224,224)
        self.dconv_down3 = double_conv3D(
            in_channels=128, out_channels=256,
            kernel_size=kernel_size,
            relu_type=relu_type, use_batch_norm=use_batch_norm,
        )   # (128,5,224,224)  #(256,5,224,224)
        self.dconv_down4 = double_conv3D(
            in_channels=256, out_channels=512,
            kernel_size=kernel_size,
            relu_type=relu_type, use_batch_norm=use_batch_norm,
        )  # (256,5,224,224)  #(512,5,224,224)

        self.maxpool = nn.MaxPool3d(kernel_size=(1, 2, 2), stride=(1, 2, 2))
        self.upsample = nn.Upsample(scale_factor=(2, 2), mode='bicubic', align_corners=True)

        self.dconv_up3 = double_conv3D(
            in_channels=256+512, out_channels=256,
            kernel_size=kernel_size,
            relu_type=relu_type, use_batch_norm=use_batch_norm,
        )
        self.dconv_up2 = double_conv3D(
            in_channels=128+256, out_channels=128,
            kernel_size=kernel_size,
            relu_type=relu_type, use_batch_norm=use_batch_norm,
        )
        self.dconv_up1 = double_conv3D(
            in_channels=64+128, out_channels=64,
            kernel_size=kernel_size,
            relu_type=relu_type, use_batch_norm=use_batch_norm,
        )  # (64,5,224,224)

        self.conv_last = nn.Conv3d(
            64, n_class,
            kernel_size=(time_window, 1, 1),
        )  # (1,1,224,224)
        # kernel_size=(1, 1, 1))

        self.pad_input_if_needed = pad_input_if_needed

        self.module_shape = 8

    def forward(self, x):
        if self.pad_input_if_needed:
            # pad the input if needed so that its rows and cols are divisible by 8
            shape_tensor = np.array(list(x.shape))[-2:].astype(np.int64)
            shape_new_tensor = np.ceil(
                shape_tensor.astype(np.float32) /
                self.module_shape,
            ).astype(np.int64) * self.module_shape

            if np.all(shape_tensor == shape_new_tensor):
                return self.run_forward(x)

            pad_to_add = shape_new_tensor - shape_tensor
            # padding order: (left, right, top, bottom, front, back)
            pad = (0, pad_to_add[1], 0, pad_to_add[0], 0, 0)
            refl_pad_result = nn.functional.pad(x, pad=pad)
            #refl_pad_layer = torch.nn.ReflectionPad2d(padding=(0, pad_to_add[1], 0, pad_to_add[0]))
            #refl_pad_result = refl_pad_layer(x)

            pred_padded = self.run_forward(refl_pad_result)
            slice_ = (
                slice(None),  # B
                slice(None),  # C
                slice(None),  # T
                slice(0, shape_new_tensor[0] - pad_to_add[0]),  # H
                slice(0, shape_new_tensor[1] - pad_to_add[1]),
            )  # W

            return pred_padded[slice_]
        else:
            return self.run_forward(x)

    def upsample_clamp(self, x, min=0, max=255):
        s = self.upsample.scale_factor
        B, C, T, H, W = x.shape
        #x = x.contiguous().view(B, C*T, H, W)
        x = x.reshape(B, C*T, H, W)
        x = self.upsample(x)
        x = x.reshape(B, C, T, int(H*s[0]), int(W*s[1]))
        return x.clamp(min=min, max=max)

    def run_forward(self, x):

        conv1 = self.dconv_down1(x)
        x = self.maxpool(conv1)

        conv2 = self.dconv_down2(x)
        x = self.maxpool(conv2)

        conv3 = self.dconv_down3(x)
        x = self.maxpool(conv3)

        x = self.dconv_down4(x)
        x = self.upsample_clamp(x)
        x = torch.cat([x, conv3], dim=1)  # concat on C dim

        x = self.dconv_up3(x)
        x = self.upsample_clamp(x)
        x = torch.cat([x, conv2], dim=1)

        x = self.dconv_up2(x)
        x = self.upsample_clamp(x)
        x = torch.cat([x, conv1], dim=1)

        x = self.dconv_up1(x)

        x = self.conv_last(x)
        out = x.squeeze(dim=1)  # squeeze singular time dimension

        return out


def choose_relu_type(relu_type=None):
    '''
    A choice between different ReLU variants
    {"ReLU" (default), "PReLU", "LeakyReLU"}.
    '''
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
    in_channels, out_channels, kernel_size=3,
    relu_type=None, use_batch_norm=False,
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
            in_channels, out_channels,
            kernel_size=kernel_size, padding=padding,
        ),
        relu,
        nn.Conv2d(
            out_channels, out_channels,
            kernel_size=kernel_size, padding=padding,
        ),
        relu, bn,
    )
    return conv


def double_conv3D(
    in_channels, out_channels, kernel_size=3,
    relu_type=None, use_batch_norm=False,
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
            in_channels, out_channels,
            kernel_size=kernel_size,
            stride=1,
            padding=padding,
        ),
        relu,
        nn.Conv3d(
            out_channels, out_channels,
            kernel_size=kernel_size,
            stride=1,
            padding=padding,
        ),
        relu, bn,
    )
    return conv
