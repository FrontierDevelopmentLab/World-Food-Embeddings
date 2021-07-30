import numpy as np
import torch
from torch import Tensor, nn

from wfe.models.modules import moco2_module
from . import unet_model, unet_model_pl, unet_parts

import torch
from pytorch_lightning.callbacks import ModelCheckpoint

class SecoDown_UNetUp(nn.Module):
    
    def __init__(self, n_channels, n_classes, 
                       encoder,
                       image_key = 'image',
                       mask_key = 'mask',
                       lr = 0.0001
                 ):

        super().__init__()

        self.hparams = {'lr': lr}

        self.encoder = encoder
        
        self.tconv = unet_parts.DoubleConv(512, 512)
        self.up1 = unet_parts.Up(768, 512)
        self.up2 = unet_parts.Up(640, 256)
        self.up3 = unet_parts.Up(320, 128)
        self.up4 = unet_parts.Up(192, 64)
        self.up5 = unet_parts.Up(64, 64)

        self.outc = unet_parts.OutConv(64, n_classes)

        self.image_key = image_key
        self.mask_key = mask_key

        self.loss = nn.CrossEntropyLoss()        
        
    def forward(self, x):
        
        # feed the input image to the encoder
        encoder_outputs = {}
        for i,layer in enumerate(list(self.encoder.children())[:-1]):
            x = layer(x)
            encoder_outputs[i] = x
        
        # upsample unet with skipped connections from encoder
        xconv = self.tconv(encoder_outputs[7])
        xup1 = self.up1(xconv, encoder_outputs[6])
        xup2 = self.up2(xup1, encoder_outputs[5])
        xup3 = self.up3(xup2, encoder_outputs[4])
        xup4 = self.up4(xup3, encoder_outputs[2])
        xup5 = self.up5(xup4, None)
        
        logits = self.outc(xup5)
        return nn.Softmax2d()(logits)