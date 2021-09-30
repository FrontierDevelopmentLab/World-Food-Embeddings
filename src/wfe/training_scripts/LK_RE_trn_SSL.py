# Required libraries
import os
import tarfile
import json
import numpy as np
import pandas as pd
import pickle
import torch
from tqdm import tqdm

from pathlib import Path
from progressbar import progressbar as pbar
from skimage.io import imread
import matplotlib.pyplot as plt
from importlib import reload
import seaborn as sns
from sklearn.metrics import confusion_matrix
from joblib import delayed

from pytorch_lightning import Trainer
from pytorch_lightning.callbacks import ModelCheckpoint
from pytorch_lightning.loggers import TensorBoardLogger
from torchvision.transforms import Compose
from radiant_mlhub.client import _download as download_file
import torch

from wfe.data.utils import mParallel
from wfe.datamodules import radiant_earth_transforms  as retransforms
from wfe.models.re_supervised_cpxlstm_lightning import RESupLightning
from wfe.models.re_ssl_lightning import RESSLLightning
from wfe.models.xblock import xblock
import wfe.datamodules.datasets.radiant_earth_dataset as redata
import wfe.datamodules.radiant_earth_datamodule as redatamodule
from wfe.models.radiant_earth.conv_px_lstm import ConvPxLSTM

root = os.getcwd()

######################
### SETUP PARAMS #####
######################

CMAP = {
    0: [0, 0, 0],  # nodata
    1: [32, 218, 91],  # deciduous_forest
    2: [45, 119, 69],  # coniferous_forest
    3: [197, 133, 62],  # arable and horticulture
    4: [230, 229, 21],  # improved grassland
    5: [158, 197, 62],  # grassland
    6: [42, 192, 222],  # fen, bog saltmarsh
    7: [56, 179, 151],  # shrub and heath
    8: [124, 124, 124],  # rock
    9: [30, 50, 212],  # water
    10: [230, 20, 189],  # urban
    11: [230, 20, 111],  # suburban
}

params = dict(
    model_choice = 'conv_lstm',
    model = dict(
        conv_lstm = dict(
            input_dim=12, 
            hidden_dim=[36, 36, 36], 
            kernel_size=(3,3), 
            num_layers=3,
            header_dim=32,
            N_classes=1,
            pretrain_1d=True,
            batch_first=True, 
            bias=True, 
            return_all_layers=False
        ),
        conv_px_lstm = dict(
            encoder=dict(
                in_channels = 12,
                out_channels = 64,
                bypass_channels = 32,
                stem_channels = 32,
                block_channels = [16,16,16],
                block_n_channels = 64,
                pool=None,
                flatten=False
            ),
            LSTM = dict(
                hidden_size=20, 
                num_layers = 2, 
                dropout=0.1, 
                batch_first=True
            ),
            header= dict(
                hidden_dim=20,
                out_dim=10,
            ),
            activation=None,
            batch_size = 5,
            timestep=16,
            pixel_dim=256,
        )
    ),
    pretrain_batch_size = 8,
    batch_size = 8,
    vis_params = dict(
        CMAP = CMAP,
        N_SAMPLES = 16,
        VIS_BANDS = [3, 2, 1],
        NAMES = dict(zip(list(range(10)),[str(el) for el in range(10)])),
    ),
    lr=1e-3,
    N_classes = 10,
    EPOCHS=50,
    state_dict_path = os.path.join(root, 'data','re_ssl_rev_convlstm.pth'),
)

model = RESSLLightning(params)

###################
### SETUP DATA ####
###################

reload(retransforms)
pretrain_transforms = Compose(
    [
        retransforms.ItemFixTypes(),
        retransforms.ItemSelectBands(['B01', 'B02', 'B03', 'B04', 'B05', 'B06', 'B07', 'B08', 'B8A', 'B09', 'B11', 'B12']),
        retransforms.ItemPretrainRandReverse(likelihood=0.5),
        retransforms.ItemRandCrop(dim=32),
    ],
)

rdm = redatamodule.RadiantEarthDataModule(
            cache_path="/home/lucas/World-Food-Embeddings/data/cache/",
            generate_cache=False,
            transform = pretrain_transforms,
            batch_size = params['pretrain_batch_size'], 
            num_workers = 10,
            split = [90,10,0]
      )

rdm.prepare_data()
rdm.setup()

dl = rdm.train_dataloader()
print ('len dl',len(dl))

#######################
### now... PRETRAIN ###
#######################


logger = TensorBoardLogger('logs/tensorboard', name='re_ssl_convlstm-90-10')

checkpoint_callback = ModelCheckpoint(dirpath=os.path.join(root, 'data'), filename='re_convlstm_ssl_{epoch}')

trainer = Trainer(
    gpus=-1,
    logger=logger,
    num_sanity_val_steps=0,
    limit_train_batches=1.,
    limit_val_batches=1.,
    callbacks=[
        checkpoint_callback,
    ],
    max_epochs=10,#params['EPOCHS'],
    accelerator='ddp',
)


trainer.fit(model, datamodule=rdm)


# save output
torch.save(model.model.state_dict(), params['state_dict_path'])

# cleanup
del model
del rdm
torch.cuda.empty_cache()


########################
### NOW ... FINETUNE ###
########################

finetune_transforms = Compose(
    [
        retransforms.ItemFixTypes(),
        retransforms.ItemSelectBands(['B01', 'B02', 'B03', 'B04', 'B05', 'B06', 'B07', 'B08', 'B8A', 'B09', 'B11', 'B12']),
    ],
)

rdm = redatamodule.RadiantEarthDataModule(
            cache_path="/home/lucas/World-Food-Embeddings/data/cache/",
            generate_cache=False,
            transform = finetune_transforms,
            batch_size = params['batch_size'], 
            num_workers = 10,
            split = [40,10,0]
      )

rdm.prepare_data()
rdm.setup()

params['model']['conv_lstm']['N_classes']=10
params['model']['conv_lstm']['pretrain_1d']=False


model = RESupLightning(params)

pretrained_state = torch.load(params['state_dict_path'])

# filter the header
pretrained_state = {kk:vv for kk,vv in pretrained_state.items() if 'header' not in kk}

current_state_dict = model.model.state_dict()

current_state_dict.update(pretrained_state)

model.model.load_state_dict(current_state_dict)


logger = TensorBoardLogger('logs/tensorboard', name='re_sup_pretrained_convlstm-40-10')

checkpoint_callback = ModelCheckpoint(dirpath=os.path.join(root, 'data'), filename='re_convlstm_pre-sup_{epoch}')

trainer = Trainer(
    gpus=-1,
    logger=logger,
    num_sanity_val_steps=0,
    limit_train_batches=1.,
    limit_val_batches=1.,
    callbacks=[
        checkpoint_callback,
    ],
    max_epochs=params['EPOCHS'],
    accelerator='ddp',
)


trainer.fit(model, datamodule=rdm)
