import torch
from torch import nn
from wfe.models.modules.conv_blocks import double_conv3D


class UNet3D(nn.Module):
    def __init__(
        self,
        encoder,
        feature_channels,
        time_window=5,
        kernel_size=3,
        n_class=1,
        relu_type=None,
        use_batch_norm=False,
        dropout_rate=0.5,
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
        self.feature_channels = feature_channels

        self.dropout = torch.nn.Dropout3d(dropout_rate)
        for i in range(0, len(feature_channels) - 1):
            in_ch = feature_channels[i + 1]

            setattr(
                self,
                'shrink%d' % i,
                double_conv3D(
                    in_ch, feature_channels[i], kernel_size, relu_type, use_batch_norm,
                ),
            )
        self.outc = nn.Conv3d(
            feature_channels[0],
            n_class,
            kernel_size=(time_window, 1, 1),
        )
        self.encoder = encoder

    def forward(self, x):
        features = self.encoder(x)
        features = features[1:]
        x = features[-1]
        for i in range(len(features) - 2, -1, -1):
            conv = getattr(self, 'shrink%d' % i)
            x = self.upsample_clamp(x)
            x = conv(x)
            x = torch.cat([x, features[i]], 1)
            x = self.dropout(x)
        x = self.outc(x)
        out = x.squeeze(dim=1)
        return out

    def upsample_clamp(self, x, min=0, max=255):
        s = self.upsample.scale_factor
        B, C, T, H, W = x.shape
        # x = x.contiguous().view(B, C*T, H, W)
        x = x.reshape(B, C * T, H, W)
        x = self.upsample(x)
        x = x.reshape(B, C, T, int(H * s[0]), int(W * s[1]))
        return x.clamp(min=min, max=max)
