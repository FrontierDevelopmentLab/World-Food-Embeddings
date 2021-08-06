from collections import OrderedDict

import numpy as np
import torch
from pytorch_lightning import LightningModule
from torch import nn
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
        avg_pooling_size=2048,
    ):
        super().__init__()

        self.main_path = nn.Sequential(
            OrderedDict(
                [
                    (
                        'conv3d_1',
                        conv3d_weightnorm(
                            in_channels,
                            num_filters,
                            (3, 3, 3),
                            padding='same',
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
                    padding='valid',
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
            padding='valid',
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
                            padding='valid',
                        ),
                    ),
                    ('res_relu', nn.ReLU()),
                    (
                        'res_conv_2',
                        conv2d_weightnorm(
                            scale ** 2,
                            scale ** 2,
                            (3, 3),
                            padding='same',
                        ),
                    ),
                ],
            ),
        )
        self.adaptive_avg_pool_3d = nn.AdaptiveAvgPool3d((avg_pooling_size, 1, 1))
        self.flatten = nn.Flatten()

    def forward(self, x):
        mean_x = torch.mean(x, 2)
        m = self.main_path(x)
        m = self.reduction(m)
        m = self.upscale_conv(m)
        y = self.residual_path(mean_x)
        output = y + m.squeeze()
        output = self.adaptive_avg_pool_3d(output)
        B, C = output.shape[:2]
        output = output.view(B, C)  # Nx512
        return output
