import numpy as np
import torch
from torch import nn

class SegmentationEncoder(torch.nn.Module):
    def __init__(self, backbone, feature_indices, feature_channels, diff=False):
        super().__init__()
        self.feature_indices = list(sorted(feature_indices))

        # A number of channels for each encoder feature tensor, list of integers
        self._out_channels = feature_channels  # [3, 16, 64, 128, 256, 512]

        # Default number of input channels in first Conv2d layer for encoder (usually 3)
        self._in_channels = 3

        # Define encoder modules below
        self.encoder = backbone

        self.diff = diff

    def forward(self, x1, x2):
        """Produce list of features of different spatial resolutions, each feature is a 4D torch.tensor of
        shape NCHW (features should be sorted in descending order according to spatial resolution, starting
        with resolution same as input `x` tensor).
        Input: `x` with shape (1, 3, 64, 64)
        Output: [f0, f1, f2, f3, f4, f5] - features with corresponding shapes
                [(1, 3, 64, 64), (1, 64, 32, 32), (1, 128, 16, 16), (1, 256, 8, 8),
                (1, 512, 4, 4), (1, 1024, 2, 2)] (C - dim may differ)
        also should support number of features according to specified depth, e.g. if depth = 5,
        number of feature tensors = 6 (one with same resolution as input and 5 downsampled),
        depth = 3 -> number of feature tensors = 4 (one with same resolution as input and 3 downsampled).
        """
        feats = [self.concatenate(x1, x2)]
        for i, module in enumerate(self.encoder.children()):
            x1 = module(x1)
            x2 = module(x2)
            if i in self.feature_indices:
                feats.append(self.concatenate(x1, x2))
            if i == self.feature_indices[-1]:
                break

        return feats

    def concatenate(self, x1, x2):
        if self.diff:
            return torch.abs(x1 - x2)
        else:
            torch.cat([x1, x2], 1)


class UNet3DEmbeddings(nn.Module):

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

        
        self.final_linear = nn.Linear(512*5*224*224, out_features=1024)

    def forward(self, x):

        conv1 = self.dconv_down1(x)
        x = self.maxpool(conv1)

        conv2 = self.dconv_down2(x)
        x = self.maxpool(conv2)

        conv3 = self.dconv_down3(x)
        x = self.maxpool(conv3)

        x = self.dconv_down4(x)
        x = torch.flatten(x)
        embeddings = self.final_linear(x)

        return embeddings


class UNet(nn.Module):
    def __init__(self, encoder, feature_channels, n_classes, concat_mult=2, bilinear=True, dropout_rate=0.5):
        """Simple segmentation network
        Args:
            encoder (torch Sequential): The pre-trained encoder
            feature_channels (list(int)): Number of channels per input feature
            n_classes (int): output number of classes
            concat_mult (int, optional): The amount of features being fused. Defaults to 2.
            bilinear (bool, optional): If use bilinear interpolation (I have defaulted to nearest since it has been shown to be better sometimes). Defaults to True.
        """
        super(UNet, self).__init__()
        self.n_classes = n_classes
        self.bilinear = bilinear
        factor = 2 if bilinear else 1
        self.feature_channels = feature_channels
        self.dropout = torch.nn.Dropout2d(dropout_rate)
        for i in range(0, len(feature_channels) - 1):
            if i == len(feature_channels) - 2:
                in_ch = feature_channels[i + 1] * concat_mult
            else:
                in_ch = feature_channels[i + 1] * concat_mult
            setattr(self, 'shrink%d' % i,
                    nn.Conv2d(in_ch, feature_channels[i] * concat_mult, kernel_size=3, stride=1, padding=1))
            setattr(self, 'shrink2%d' % i,
                    nn.Conv2d(feature_channels[i] * concat_mult * 2, feature_channels[i] * concat_mult, kernel_size=3, stride=1, padding=1, bias=False))
            setattr(self, 'batchnorm%d' % i,
                    nn.BatchNorm2d(feature_channels[i] * concat_mult))
        self.outc = OutConv(feature_channels[0] * concat_mult, n_classes)
        self.encoder = encoder

    def forward(self, *in_x):
        features = self.encoder(*in_x)
        features = features[1:]
        x = features[-1]
        for i in range(len(features) - 2, -1, -1):
            conv = getattr(self, 'shrink%d' % i)
            x = F.upsample_nearest(x, scale_factor=2)
            x = conv(x)
            if features[i].shape[-1] != x.shape[-1]:
                x2 = F.upsample_nearest(features[i], scale_factor=2)
            else:
                x2 = features[i]
            x = torch.cat([x, x2], 1)
            conv2 = getattr(self, 'shrink2%d' % i)
            x = conv2(x)
            bn = getattr(self, 'batchnorm%d' % i)
            x = bn(x)
            x = F.relu(x)
            x = self.dropout(x)
        x = F.upsample_nearest(x, scale_factor=2)
        logits = self.outc(x)
        return logits


class UNet3DUp(nn.Module):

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


    def forward(self, *in_x):
        features = self.encoder(*in_x)
        features = features[1:]
        x = features[-2] # We don't want the Linear layer
        x = self.upsample_clamp(x)
        x = torch.cat([x, features[2]], dim=1)  # concat on C dim

        x = self.dconv_up3(x)
        x = self.upsample_clamp(x)
        x = torch.cat([x, features[1]], dim=1)

        x = self.dconv_up2(x)
        x = self.upsample_clamp(x)
        x = torch.cat([x, features[0]], dim=1)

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
