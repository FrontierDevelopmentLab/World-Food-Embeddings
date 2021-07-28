from pytorch_lightning import LightningDataModule
from torch.utils.data import DataLoader
import os
import numpy as np
from skimage.io import imread
from progressbar import progressbar as pbar
from torch import Tensor


class LocalChipsSegmentationDataModule(LightningDataModule):

    def __init__(self, basedir):
        super().__init__()
        self.basedir = basedir
        self.batch_size  = 16
        self.num_workers = 0
        self.pin_memory  = True

    def prepare_data(self):
        # only on one GPU
        
        ids = os.listdir(self.basedir)
        
        X = []
        Y = []
        for id_ in pbar(ids):
            X.append(imread(f'{self.basedir}/{id_}/image.png'))
            Y.append(imread(f'{self.basedir}/{id_}/label.png'))        

        non_zeros = [np.mean(i==0)<.8 for i in Y]
        Y = np.r_[Y][non_zeros]
        X = np.r_[X][non_zeros]
        
        idxs_permutation = np.random.permutation(range(len(X)))
        
        n_train = int(len(idxs_permutation)*0.7)
        idxs_train   = idxs_permutation[:n_train]
        idxs_val     = idxs_permutation[n_train:]
        self.X_train = X[idxs_train].transpose(0,3,1,2)
        self.X_val   = X[idxs_val].transpose(0,3,1,2)
        self.Y_train = Y[idxs_train][:,None,:,:]
        self.Y_val   = Y[idxs_val][:,None,:,:]
        

    def setup(self, stage=None):
        # on each GPU
        idxs = np.random.permutation(len(self.X_train))
        self.train_dicts = [{'image': Tensor(x), 'mask': Tensor(y)} \
                             for x,y in pbar(zip(self.X_train[idxs], self.Y_train[idxs]), max_value=len(self.X_train))]
        
        idxs = np.random.permutation(len(self.X_val))
        self.val_dicts = [{'image': Tensor(x), 'mask': Tensor(y)} \
                           for x,y in pbar(zip(self.X_val[idxs], self.Y_val[idxs]), max_value=len(self.X_val))]
        
    def set_dataloaders_config(self, batch_size=None,
                                     num_workers=None,
                                     pin_memory=None):
        if batch_size is not None:
            self.batch_size = batch_size
            
        if num_workers is not None:
            self.num_workers = num_workers
            
        if pin_memory is not None:
            self.pin_memory = pin_memory
        
    def train_dataloader(self):
        return DataLoader(self.train_dicts, 
                    batch_size=self.batch_size,
                    num_workers=self.num_workers,
                    pin_memory = self.pin_memory)        

    def val_dataloader(self):
        return DataLoader(self.val_dicts, 
                    batch_size=self.batch_size, 
                    num_workers=self.num_workers,
                    pin_memory = self.pin_memory)        
