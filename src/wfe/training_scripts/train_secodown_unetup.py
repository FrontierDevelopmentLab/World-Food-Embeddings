import os
os.environ['CUDA_VISIBLE_DEVICES']='1'
from torchsummary import summary
                                                                                            
import torch
from torch import Tensor

from wfe.models.unet import unet_model as unet
from wfe.models.unet import secodown
from wfe.datamodules import localchips_module as localchips

from wfe.models.modules import moco2_module

from progressbar import progressbar as pbar
import os, sys, random, warnings

import numpy as np
import pandas as pd

import matplotlib.pyplot as plt

from wfe.models.unet import unet_model, unet_model_pl
from pytorch_lightning.trainer import Trainer
from pytorch_lightning.loggers import TensorBoardLogger
from pytorch_lightning.callbacks import ModelCheckpoint
from pathlib import Path

print ("loading data in ram")
basedir = '/raid/wfe/data/SouthEngland_digimap_chips/'
dm = localchips.LocalChipsSegmentationDataModule(basedir)
dm.prepare_data()
dm.setup()

print ("loading encoder")
f = '/raid/wfe/models/seco_on_south_england_imagenet_normalization_128embdim_100pcttrain.ckpt'
encoder = moco2_module.MocoV2.load_from_checkpoint(f).encoder_q.cuda()
secounet = secodown.SecoDown_UNetUp (encoder=encoder, n_channels = 3, n_classes = 2, lr=0.0001).cuda()
aunet_pl = unet_model_pl.UNetLightning(backbone = secounet).cuda()


print("sending data to gpu")
for i in pbar(dm.train_dicts):
    i['image'] = i['image'].cuda()
    i['mask'] = i['mask'].cuda()
for i in pbar(dm.val_dicts):
    i['image'] = i['image'].cuda()
    i['mask'] = i['mask'].cuda()

dm.set_dataloaders_config(batch_size=64)
dm.set_dataloaders_config(num_workers=0)
dm.set_dataloaders_config(pin_memory=False)

print ("training")

logger = TensorBoardLogger(
    save_dir=str(Path.cwd() / 'logs' / 'unet'), name="south_england",
)

checkpoint_callback = ModelCheckpoint(filename='{epoch}', save_weights_only=True, monitor="val/loss")
trainer = Trainer(
    gpus=1,
    logger=logger,
    callbacks=[
        checkpoint_callback,
    ],
    max_epochs=2,
    accelerator='dp',
)
trainer.fit(aunet_pl, datamodule=dm)