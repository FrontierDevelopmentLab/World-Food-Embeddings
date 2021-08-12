import torch
from torch import nn
from wfe.models.modules.conv_blocks import double_conv3D


class UNet3D(nn.Module):
    def __init__(
        self,
        encoder,
        time_window=12,
        kernel_size=3,
        n_class=1,
        relu_type=None,
        use_batch_norm=False,
        dropout_rate=0.5,
        freeze_encoder=False,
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
        self.dropout = torch.nn.Dropout3d(dropout_rate)
        self.freeze_encoder = freeze_encoder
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
        )
        self.upsample = nn.Upsample(
            scale_factor=(2, 2), mode='bicubic', align_corners=True,
        ) 
        print('unet 3d', self.freeze_encoder)
        if self.freeze_encoder:
            print('freezing encoder', self.freeze_encoder)
            for param_k in self.encoder.parameters():
                param_k.requires_grad = False  # not update by gradient
        else:
            print('not freezing encoder')
    def forward(self, x):

        conv_1 = self.encoder.down_conv1(x)
        x = self.encoder.max_pool1(conv_1)
        conv_2 = self.encoder.down_conv2(x)
        x = self.encoder.max_pool2(conv_2)
        conv_3 = self.encoder.down_conv3(x)
        x = self.encoder.max_pool3(conv_3)
        x = self.encoder.down_conv4(x)
        x = self.upsample_clamp2(x)
        x = torch.cat([x, conv_3], dim=1)  # concat on C dim
        x = self.dconv_up3(x)
        x = self.upsample_clamp(x)
        x = torch.cat([x, conv_2], dim=1)

        x = self.dconv_up2(x)
        x = self.upsample_clamp(x)
        x = torch.cat([x, conv_1], dim=1)

        x = self.dconv_up1(x)

        x = self.conv_last(x)
        out = x.squeeze(dim=1)  # squeeze singular time dimension

        return out

    def upsample_clamp(self, x, min=0, max=255):
        s = self.upsample.scale_factor
        B, C, T, H, W = x.shape
        # x = x.contiguous().view(B, C*T, H, W)
        x = x.reshape(B, C * T, H, W)
        x = self.upsample(x)
        x = x.reshape(B, C, T, int(H * s[0]), int(W * s[1]))
        return x.clamp(min=min, max=max)
    
    def upsample_clamp2(self, x, min=0, max=255):
        s = self.upsample.scale_factor
        B, C, T, H, W = x.shape
        # x = x.contiguous().view(B, C*T, H, W)
        x = x.reshape(B, C * T, H, W)
        upsample = nn.Upsample(
           size=(int(H * s[0]+1), int(W * s[1]+1)), mode='bicubic', align_corners=True,
        ) 
        x = upsample(x)
        x = x.reshape(B, C, T, int(H * s[0]+1), int(W * s[1]+1))
        return x.clamp(min=min, max=max)

    
