

from torchsummary import summary
                                                                                            
import torch
from torch import Tensor
from torch.utils.data import DataLoader, TensorDataset

from importlib import reload

from wfe.models.unet import unet_model as unet

from progressbar import progressbar as pbar
import os, sys, random, warnings

import numpy as np
import pandas as pd

import matplotlib.pyplot as plt

from itertools import chain
from skimage.io import imread, imshow, imread_collection, concatenate_images
from skimage.transform import resize
from skimage.morphology import label

from wfe.models.unet import unet_model_pl
from pytorch_lightning.trainer import Trainer
from pytorch_lightning.loggers import TensorBoardLogger
from pytorch_lightning.callbacks import ModelCheckpoint
from pathlib import Path


def main():
    # Set some parameters
    IMG_WIDTH = 100
    IMG_HEIGHT = 100
    IMG_CHANNELS = 3
    TRAIN_PATH = '/raid/wfe/data/SE_digimap_chips_30UVA.30UVB.30UVC.30UVD/'
    TEST_PATH = TRAIN_PATH

    warnings.filterwarnings('ignore', category=UserWarning, module='skimage')
    seed = 42
    random.seed(seed)
    np.random.seed(seed)

    train_ids = os.listdir(TRAIN_PATH)

    X_train = []
    Y_train = []
    for id_ in pbar(train_ids[:4000]):
        X_train.append(imread(f'{TRAIN_PATH}/{id_}/image.png'))
        Y_train.append(imread(f'{TRAIN_PATH}/{id_}/mask.png'))
        
    X_train = np.r_[X_train]
    Y_train = np.r_[Y_train]

    print ("train shape", X_train.shape, Y_train.shape)

    # remove chips with zeros
    non_zeros = [np.mean(i==0)<.8 for i in Y_train]
    Y_train = Y_train[non_zeros]
    X_train = X_train[non_zeros]

    print ("train shape after removed zeros", X_train.shape, Y_train.shape)

    idxs_permutation = np.random.permutation(range(len(X_train)))
    n_train = int(len(idxs_permutation)*0.7)
    idxs_train = idxs_permutation[:n_train]
    idxs_val   = idxs_permutation[n_train:]
    vX_train   = X_train[idxs_train].transpose(0,3,1,2)
    vX_val     = X_train[idxs_val].transpose(0,3,1,2)
    vY_train   = Y_train[idxs_train][:,None,:,:]
    vY_val     = Y_train[idxs_val][:,None,:,:]

    print ("train/val split", vX_train.shape, vY_train.shape, vX_val.shape, vY_val.shape)

    def get_dataloaders(batch_size, train_shuffle=True, val_shuffle=False, num_workers=8, pin_memory=True):
        train_dl = DataLoader([{'image': Tensor(x), 'mask': Tensor(y)} \
                            for x,y in zip(vX_train, vY_train)], 
                            batch_size=batch_size, shuffle = train_shuffle, 
                            num_workers=num_workers,
                            pin_memory = pin_memory)
        
        val_dl   = DataLoader([{'image': Tensor(x), 'mask': Tensor(y)} \
                            for x,y in zip(vX_val, vY_val)], 
                            batch_size=batch_size, shuffle=val_shuffle, 
                            num_workers=num_workers,
                            pin_memory = pin_memory)
        
        return train_dl, val_dl


    train_dl, val_dl = get_dataloaders(batch_size=64, num_workers=2, pin_memory=True)
    aunet = unet.UNet(n_channels = 3, n_classes = 2, lr=0.0001)
    aunet_pl = unet_model_pl.UNetLightning(backbone = aunet)

    print ("XX num workers", train_dl.num_workers, val_dl.num_workers)

    logger = TensorBoardLogger(
        save_dir=str(Path.cwd() / 'logs' / 'unet'), name="south_england",
    )
    checkpoint_callback = ModelCheckpoint(filename='{epoch}', save_weights_only=True)

    trainer = Trainer(
        gpus=[3,4],
        #logger=logger,
        #callbacks=[
        #    checkpoint_callback,
        #],
        max_epochs=10,
        #weights_summary='full',
        accelerator='ddp',
    )
    print ("XX trainer accel", trainer.accelerator)
    from time import time
    start_time = time()
    trainer.fit(aunet_pl, train_dl, val_dl)
    elapsed_time = time() - start_time

    print (f"elapsed time {elapsed_time/60:.2f} mins" )


if __name__ == '__main__':
    main()
