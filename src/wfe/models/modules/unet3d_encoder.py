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

        self.maxpool = nn.MaxPool3d(kernel_size=(1, 2, 2), stride=(1, 2, 2))
        self.adaptive_avg_pool_3d = nn.AdaptiveAvgPool3d(1)
        self.head = nn.Linear(512, 1000)

    def forward(self, x):

        conv1 = self.dconv_down1(x)
        x = self.maxpool(conv1)

        conv2 = self.dconv_down2(x)
        x = self.maxpool(conv2)

        conv3 = self.dconv_down3(x)
        x = self.maxpool(conv3)

        x = self.dconv_down4(x)
        x = self.adaptive_avg_pool_3d(x)
        x = self.head(x)

        return x
