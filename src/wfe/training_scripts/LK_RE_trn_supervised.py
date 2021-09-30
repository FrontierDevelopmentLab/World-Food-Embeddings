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
            N_classes=10,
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
)

model = RESupLightning(params)

###################
### SETUP DATA ####
###################

reload(retransforms)
transform = Compose(
    [
        retransforms.ItemFixTypes(),
        retransforms.ItemSelectBands(['B01', 'B02', 'B03', 'B04', 'B05', 'B06', 'B07', 'B08', 'B8A', 'B09', 'B11', 'B12']),
    ],
)

rdm = redatamodule.RadiantEarthDataModule(
            cache_path="/home/lucas/World-Food-Embeddings/data/cache/",
            generate_cache=False,
            transform = transform,
            batch_size = params['batch_size'], 
            num_workers = 10,
            split = [40,10,0]
      )

rdm.prepare_data()
rdm.setup()

######################
#### now... TRAIN ####
######################


logger = TensorBoardLogger('logs/tensorboard', name='re_sup_convlstm-40-10')

checkpoint_callback = ModelCheckpoint(dirpath=os.path.join(root, 'data'), filename='re_convlstm_sup_{epoch}')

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


#############################
### train by hand instead ###
#############################

"""
def train(model, loaders, optimizer,loss_fn, PARAMS, device, savepath, verbose=True):
    
    trn_dataloader = loaders.train_dataloader()
    val_dataloader = loaders.val_dataloader()
    
    n_iter = 0
    for epoch in range(1, PARAMS['EPOCHS'] + 1):
        
        if verbose:
            pbar = tqdm(desc = f'EPOCH:{epoch}', total=len(trn_dataloader)+len(val_dataloader))
            
        trn_loss = 0
        
        for batch_idx, batch in enumerate(trn_dataloader):
            
            model.train()
            
            X = batch['chip'].to(device)/255.
            Y = batch['labels'].to(device).long()
            

            # zero the parameter gradients
            optimizer.zero_grad()

            # forward + backward + optimize
            Y_hat = model(X)
            
            loss = loss_fn(Y_hat, Y)
            
            loss.backward()
            optimizer.step()
            

            with torch.cuda.device(device):
                torch.cuda.empty_cache()
                
            trn_loss += loss.detach().item()
                
            if verbose:
                pbar.update(1)#PARAMS['BATCH_SIZE'])
                pbar.set_description(f'EPOCH:{epoch}, trn_loss:{trn_loss:.3f}')
                    
            del loss, X, Y
        
        model.eval()
        with torch.no_grad():
            val_loss = 0
            for batch_idx, batch in enumerate(val_dataloader):

                X = batch['chip'].to(device)
                Y = batch['labels'].to(device).long()


                # zero the parameter gradients
                optimizer.zero_grad()

                # forward + backward + optimize
                Y_hat = model(X)

                loss = loss_fn(Y_hat, Y)
                
                val_loss += loss.detach().item()
                
                if verbose:
                    pbar.update(1)#PARAMS['BATCH_SIZE'])
                    pbar.set_description(f'EPOCH:{epoch}, trn_loss:{trn_loss:.3f}, val_loss:{val_loss:.3f}')
                
                del loss, X, Y
                
        if verbose:
            pbar.close()
        
        if str(device)=='cuda':
            with torch.cuda.device(device):
                torch.cuda.empty_cache()
                
            
    return model
                
                
device = torch.device('cuda')

model = ConvPxLSTM(params['model'])
    
model = model.to(device)
    
optimizer = torch.optim.Adam(params=model.parameters(), lr=params['lr'])

weights = np.ones(params['N_classes']).astype(np.float32)
weights[0]=0.

loss_fn = torch.nn.CrossEntropyLoss(weight=torch.from_numpy(weights).to(device))
    
model = train(model, rdm, optimizer, loss_fn, params, device=device, savepath=None, verbose=True)

"""