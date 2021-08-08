from collections import OrderedDict

import numpy as np
import torch
from pytorch_lightning import LightningModule
from torch import nn
from torch.nn.modules.conv import Conv2d
from wfe.models.modules.wdsrnet3D_blocks import conv2d_weightnorm
from wfe.models.modules.wdsrnet3D_blocks import conv3d_weightnorm
from wfe.models.modules.wdsrnet3D_blocks import replicate_padding
from wfe.models.modules.wdsrnet3D_blocks import ResBlockB


class WDSRnet3D(LightningModule):
    def __init__(
        self,
        in_channels,
        num_filters,
        num_res_blocks,
        res_block_expansion,
        scale,
        timestamps,
        use_head=False,
        fc_output=128,
    ):
        super().__init__()
        self.save_hyperparameters()

        self.main_path = nn.Sequential(
            OrderedDict(
                [
                    (
                        'conv3d_1',
                        conv3d_weightnorm(
                            in_channels,
                            num_filters,
                            (3, 3, 3),
                            padding=(1, 1, 1),
                        ),
                    ),
                    ('relu1', nn.ReLU()),
                ],
            ),
        )
        for i in range(num_res_blocks):
            self.main_path.add_module(
                f'res_block_{i}',
                ResBlockB(num_filters, num_filters, res_block_expansion, kernel_size=3),
            )

        self.reduction = nn.Sequential()
        for i in range(0, np.floor_divide(timestamps, 3) + 1):
            self.reduction.add_module(
                f'reflective_padding_{i}',
                replicate_padding(pad=(1, 1, 1, 1, 0, 0)),
            )
            self.reduction.add_module(
                f'reduction_conv_{i}',
                conv3d_weightnorm(
                    num_filters,
                    num_filters,
                    (3, 3, 3),
                    padding=(0, 0, 0),
                ),
            )
            self.reduction.add_module(f'reducer_relu_{i}', nn.ReLU())

        # Upscaling main path
        self.reduction.add_module(
            f'reflective_padding_{i}',
            replicate_padding(pad=(2, 2, 2, 2, 0, 0)),
        )
        self.upscale_conv = conv3d_weightnorm(
            num_filters,
            scale ** 2,
            (3, 3, 3),
            padding=(0, 0, 0),
        )

        # Residual path
        self.residual_path = nn.Sequential(
            OrderedDict(
                [
                    (
                        'padding_2d',
                        replicate_padding(
                            pad=(
                                1,
                                1,
                                1,
                                1,
                            ),
                        ),
                    ),
                    (
                        'res_conv_1',
                        conv2d_weightnorm(
                            in_channels,
                            scale ** 2,
                            (3, 3),
                            padding=(0, 0),
                        ),
                    ),
                    ('res_relu', nn.ReLU()),
                    (
                        'res_conv_2',
                        conv2d_weightnorm(
                            scale ** 2,
                            scale ** 2,
                            (3, 3),
                            padding=(1, 1),
                        ),
                    ),
                ],
            ),
        )
        self.pixel_shuffle_main = torch.nn.PixelShuffle(scale)
        self.pixel_shuffle_res = torch.nn.PixelShuffle(scale)

        self.conv_head = nn.Sequential(
            OrderedDict(
                [
                    (
                        'head_conv_1',
                        Conv2d(in_channels=1, out_channels=64, kernel_size=3),
                    ),
                    ('head_relu_1', nn.ReLU()),
                    ('head_maxpool', nn.MaxPool2d(kernel_size=3, stride=2, padding=1)),
                    (
                        'head_conv_2',
                        Conv2d(
                            in_channels=64,
                            out_channels=128,
                            kernel_size=3,
                        ),
                    ),
                    ('head_relu_2', nn.ReLU()),
                ],
            ),
        )
        self.adaptive_avg_pool_2d = nn.AdaptiveAvgPool2d((1, 1))
        self.flatten = nn.Flatten()
        self.fc = nn.Linear(128, fc_output)

    def forward(self, x):
        mean_x = torch.mean(x, 2)
        m = self.main_path(x)
        m = self.reduction(m)

        m = self.upscale_conv(m)

        y = self.residual_path(mean_x)
        m = m.squeeze(2)
        m = self.pixel_shuffle_main(m)
        y = self.pixel_shuffle_res(y)
        output = y + m
        if self.hparams.use_head:
            output = self.conv_head(output)
            output = self.adaptive_avg_pool_2d(output)
            output = self.flatten(output)
            output = self.fc(output)
        return output
