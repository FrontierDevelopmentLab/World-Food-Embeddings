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
        self.up5 = unet_parts.Up(67, 64)

        self.outc = unet_parts.OutConv(64, n_classes)

        self.image_key = image_key
        self.mask_key = mask_key

        self.loss = nn.CrossEntropyLoss()        
        
    def forward(self, x):
        xinput = x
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
        xup5 = self.up5(xup4, xinput)
        
        logits = self.outc(xup5)
        return nn.Softmax2d()(logits)


    def configure_optimizers(self) -> dict:
        # self.hparams available because we called self.save_hyperparameters()

        optimizer = optim.RMSprop(self.parameters(), lr=self.hparams['lr'], weight_decay=1e-8, momentum=0.9)
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, 'min' if self.n_classes > 1 else 'max', patience=2)

        return {"optimizer": optimizer, "lr_scheduler": scheduler, "monitor": "val/loss"}



    def training_step(self, batch: tuple, batch_idx: int) -> Tensor:

        imgs = batch[self.image_key]
        true_masks = batch[self.mask_key]

        imgs       = imgs.type(torch.float32)
        true_masks = ((true_masks==3)|(true_masks==4)).type(torch.long)

        if len(true_masks.shape)==4:
            assert true_masks.shape[1] == 1, "4D masks must have only one channel"
            true_masks = true_masks[:,0,:,:]

        masks_pred = self(imgs)
        loss = self.loss(masks_pred, true_masks)
        return {'loss': loss}

    def validation_step(self, batch: tuple, batch_idx: int) -> Tensor:
        return self.training_step(batch, batch_idx)