from collections import OrderedDict

import numpy as np
import torch
from kornia.enhance import Denormalize
from kornia.enhance import Normalize
from pytorch_lightning import LightningModule
from torch import nn
from wfe.models.modules.wdsrnet3D_blocks import conv2d_weightnorm
from wfe.models.modules.wdsrnet3D_blocks import conv3d_weightnorm
from wfe.models.modules.wdsrnet3D_blocks import replicate_padding
from wfe.models.modules.wdsrnet3D_blocks import ResBlockB


MEAN = np.array(
    [
        11.03733671,
        14.69613428,
        25.20824184,
        34.50902523,
        44.60979577,
        58.03253862,
        63.3552072,
        67.61532843,
        69.32204694,
        80.29227679,
        62.46002381,
    ],
)
STD = np.array(
    [
        5.00229073,
        6.73107834,
        8.90969467,
        14.2441251,
        13.10066785,
        14.27975005,
        16.09383907,
        17.49061356,
        15.26653132,
        20.10116717,
        20.07824982,
    ],
)


# MEAN = np.array(
#     [
#         780.0,
#         988.0,
#         1163.0,
#         1456.0,
#         1040.0,
#         1889.0,
#         2253.0,
#         2179.0,
#         771.0,
#         1332.0,
#         745.0,
#     ],
# )
# STD = np.array(
#     [
#         730.0,
#         637.0,
#         648.0,
#         613.0,
#          649.0, 834.0, 1029.0, 1315.0, 473.0, 751.0, 577.0,
#     ],
# )


class WDSRnetEncoder(LightningModule):
    def __init__(self, wdsr_model):
        super().__init__()
        self.save_hyperparameters()
        self.wdsr_model = wdsr_model

    def forward(self, x):

        mean_x = torch.median(x, 2)[0]
        mean_x = self.wdsr_model.normalize(mean_x)
        x = self.wdsr_model.normalize(x)

        m = self.wdsr_model.main_path(x)
        m = self.wdsr_model.reduction(m)

        m = self.wdsr_model.upscale_conv(m)

        y = self.wdsr_model.residual_path(mean_x)
        m = m.squeeze(2)
        m = self.wdsr_model.pixel_shuffle_main(m)
        y = self.wdsr_model.pixel_shuffle_res(y)
        output = y + m
        output = torch.reshape(
            output, (-1, self.wdsr_model.in_channels, output.shape[2], output.shape[3]),
        )
        output = self.wdsr_model.denormalize(output)
        return output


class WDSRnet3D(LightningModule):
    def __init__(
        self,
        in_channels,
        num_filters,
        num_res_blocks,
        res_block_expansion,
        scale,
        timestamps=15,
        avg_pooling=512,
        fc_output=128,
        out_classes=None,
        moco=False,
        **kwargs,
    ):
        super().__init__()
        self.save_hyperparameters()
        self.moco = moco
        print(self.moco)
        self.in_channels = in_channels
        self.normalize = Normalize(mean=MEAN, std=STD)
        self.timestamps = timestamps
        self.denormalize = Denormalize(
            mean=torch.as_tensor(MEAN), std=torch.as_tensor(STD),
        )
        self.main_path = nn.Sequential(
            OrderedDict(
                [
                    (
                        "conv3d_1",
                        conv3d_weightnorm(
                            in_channels, num_filters, (3, 3, 3), padding=(1, 1, 1),
                        ),
                    ),
                    ("relu1", nn.ReLU()),
                ],
            ),
        )
        for i in range(num_res_blocks):
            self.main_path.add_module(
                f"res_block_{i}",
                ResBlockB(num_filters, num_filters, res_block_expansion, kernel_size=3),
            )

        self.reduction = nn.Sequential()
        for i in range(0, np.floor_divide(self.timestamps, 3) + 1):
            self.reduction.add_module(
                f"reflective_padding_{i}", replicate_padding(pad=(1, 1, 1, 1, 0, 0)),
            )
            self.reduction.add_module(
                f"reduction_conv_{i}",
                conv3d_weightnorm(
                    num_filters, num_filters, (3, 3, 3), padding=(0, 0, 0),
                ),
            )
            self.reduction.add_module(f"reducer_relu_{i}", nn.ReLU())

        # Upscaling main path
        self.reduction.add_module(
            f"reflective_padding_{i}", replicate_padding(pad=(2, 2, 2, 2, 0, 0)),
        )
        self.upscale_conv = conv3d_weightnorm(
            num_filters, in_channels * scale ** 2, (3, 3, 3), padding=(0, 0, 0),
        )

        # Residual path
        self.residual_path = nn.Sequential(
            OrderedDict(
                [
                    ("padding_2d", replicate_padding(pad=(1, 1, 1, 1,),),),
                    (
                        "res_conv_1",
                        conv2d_weightnorm(
                            in_channels,
                            in_channels * scale ** 2,
                            (3, 3),
                            padding=(0, 0),
                        ),
                    ),
                    ("res_relu", nn.ReLU()),
                    (
                        "res_conv_2",
                        conv2d_weightnorm(
                            in_channels * scale ** 2,
                            in_channels * scale ** 2,
                            (3, 3),
                            padding=(1, 1),
                        ),
                    ),
                ],
            ),
        )
        self.pixel_shuffle_main = torch.nn.PixelShuffle(scale)
        self.pixel_shuffle_res = torch.nn.PixelShuffle(scale)

        if out_classes is not None:
            self.final_conv = nn.Sequential(
                OrderedDict(
                    [
                        (
                            "final_conv2d_1",
                            nn.Conv2d(
                                in_channels,
                                out_channels=64,
                                kernel_size=3,
                                padding=(1, 1),
                            ),
                        ),
                        (
                            "final_conv2d_2",
                            nn.Conv2d(
                                64, out_channels=64, kernel_size=3, padding=(1, 1),
                            ),
                        ),
                        ("final_relu_2", nn.ReLU()),
                        ("final_conv1x1", nn.Conv2d(64, out_classes, 1)),
                    ],
                ),
            )
        else:
            self.final_conv = None

        self.adaptive_avg_pool_3d = nn.AdaptiveAvgPool3d((1,1,avg_pooling))
        self.flatten = nn.Flatten()
        self.fc = nn.Linear(avg_pooling, fc_output)

    def forward(self, x):
        x = x[:, :, : self.timestamps]
        mean_x = torch.median(x, 2)[0]
        mean_x = self.normalize(mean_x)
        x = self.normalize(x)

        m = self.main_path(x)
        m = self.reduction(m)

        m = self.upscale_conv(m)

        y = self.residual_path(mean_x)

        m = m.squeeze(2)
        m = self.pixel_shuffle_main(m)
        y = self.pixel_shuffle_res(y)
        output = y + m
        output = torch.reshape(
            output, (-1, self.in_channels, output.shape[2], output.shape[3]),
        )
        if self.final_conv is not None:
            # if it's segmentation
            output = self.final_conv(output)
        elif self.moco:
            # If it's Moco
            output = self.adaptive_avg_pool_3d(output)
            output = self.flatten(output)
            output = self.fc(output)
        else:
            # If it's SR
            output = self.denormalize(output)
        return output

        # output = self.flatten(output)
        # output = self.fc(output)
