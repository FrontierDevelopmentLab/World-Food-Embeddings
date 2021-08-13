import torch
from torch import nn


class SeparableConv(nn.Module):
    def __init__(self, nin, nout, kernels_per_layer, dilation):
        super().__init__()
        self.depthwise = nn.Conv2d(
            nin, nin, kernel_size=3, padding=dilation,
            groups=int(nin / kernels_per_layer), dilation=dilation,
        )
        self.pointwise = nn.Conv2d(nin, nout, kernel_size=1)
        self.bn = nn.BatchNorm2d(nout)
        self.activation = nn.ReLU(inplace=True)

    def forward(self, x):
        out = self.depthwise(x)
        out = self.pointwise(out)
        out = self.bn(out)
        out = self.activation(out)
        return out


class Block(nn.Module):

    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv1 = SeparableConv(nin=in_channels, nout=out_channels, kernels_per_layer=1, dilation=1)
        self.conv2 = SeparableConv(nin=out_channels, nout=out_channels, kernels_per_layer=1, dilation=1)
        self.conv3 = SeparableConv(nin=out_channels, nout=out_channels, kernels_per_layer=1, dilation=2)
        self.pointwise = nn.Conv2d(in_channels, out_channels, kernel_size=1)

    def forward(self, x):
        x_pw = self.pointwise(x)
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.conv3(x)

        return torch.add(x, x_pw)


class XBlockEncoder(nn.Module):

    def __init__(self, in_channels, out_channels, bypass_channels, stem_channels, block_channels, block_n_channels):
        super().__init__()

        # build the stem and bypass
        self.stem = nn.Conv2d(in_channels, stem_channels, padding=1, kernel_size=3)
        self.bypass = nn.Conv2d(stem_channels, bypass_channels, kernel_size=1)

        # build the n-1th blocks
        self._blocks = []
        for c_in, c_out in zip([stem_channels]+block_channels[:-1], block_channels):
            self._blocks.append(Block(in_channels=c_in, out_channels=c_out))

        self.blocks = nn.Sequential(*self._blocks)

        # build the nth block
        self.block_n = nn.Sequential(
            Block(
                in_channels=bypass_channels +
                block_channels[-1], out_channels=block_n_channels,
            ),
        )

        # build the header
        self.header = nn.Conv2d(block_n_channels, out_channels, padding=0, kernel_size=1)

    def forward(self, x):
        x = self.stem(x)
        x_bypass = self.bypass(x)

        x = self.blocks(x)
        x = torch.cat((x_bypass, x), dim=1)
        x = self.block_n(x)

        logits = self.header(x)
        logits = logits.mean(dim=(2, 3))  # (B, out_channels) global average pooling

        return logits


class XBlockWFE(nn.Module):

    def __init__(self, in_channels, out_channels, bypass_channels, stem_channels, block_channels, block_n_channels):
        super().__init__()

        # build the stem and bypass
        self.stem = nn.Conv2d(in_channels, stem_channels, padding=1, kernel_size=3)
        self.bypass = nn.Conv2d(stem_channels, bypass_channels, kernel_size=1)

        # build the n-1th blocks
        self._blocks = []
        for c_in, c_out in zip([stem_channels]+block_channels[:-1], block_channels):
            self._blocks.append(Block(in_channels=c_in, out_channels=c_out))

        self.blocks = nn.Sequential(*self._blocks)

        # build the nth block
        self.block_n = nn.Sequential(
            Block(
                in_channels=bypass_channels +
                block_channels[-1], out_channels=block_n_channels,
            ),
        )

        # build the header
        self.header = nn.Conv2d(block_n_channels, out_channels, padding=0, kernel_size=1)
        #print ('n_blocks',len(self.blocks))

    def forward(self, x):

        x = self.stem(x)

        x_bypass = self.bypass(x)

        x = self.blocks(x)

        x = torch.cat((x_bypass, x), dim=1)

        x = self.block_n(x)

        logits = self.header(x)

        return logits
