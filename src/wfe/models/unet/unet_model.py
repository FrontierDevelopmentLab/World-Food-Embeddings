""" 
Full assembly of the parts to form the complete network 
from https://github.com/milesial/Pytorch-UNet
"""

import torch.nn.functional as F
import logging
import torch
import os
from tqdm import tqdm
from .unet_parts import *
from torch import Tensor
from .dice_loss import dice_coeff
from torch.utils.tensorboard import SummaryWriter
from torch import optim
from pytorch_lightning import Trainer

class UNet(nn.Module):
    def __init__(self, 
                 n_channels, n_classes, 
                 ):

        super().__init__()

        assert n_classes>1, "must have 2 or more classes"

        self.n_channels = n_channels
        self.n_classes = n_classes
        self.bilinear = True

        self.inc = DoubleConv(n_channels, 64)
        self.down1 = Down(64, 128)
        self.down2 = Down(128, 256)
        self.down3 = Down(256, 512)
        factor = 2 
        self.down4 = Down(512, 1024 // factor)
        self.up1 = Up(1024, 512 // factor)
        self.up2 = Up(512, 256 // factor)
        self.up3 = Up(256, 128 // factor)
        self.up4 = Up(128, 64)
        self.outc = OutConv(64, n_classes)

    def forward(self, x):
        x1 = self.inc(x)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)
        x5 = self.down4(x4)
        x = self.up1(x5, x4)
        x = self.up2(x, x3)
        x = self.up3(x, x2)
        x = self.up4(x, x1)
        logits = self.outc(x)
        return nn.Softmax2d()(logits)



