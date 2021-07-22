import random
from typing import Optional, Callable

from pytorch_lightning import LightningDataModule
from torch.utils.data import DataLoader
from torchvision.transforms import functional as TF
from wfe.datamodules.datasets.csv_dataset import SentinelTimeSeriesCSVDatasetLabels
from wfe.datamodules.datasets.ts_dataset import SentinelTimeSeriesDataset
from wfe.datamodules import transforms as wfetransforms
from torchvision.transforms import Compose, ToTensor
import torch
import numpy as np
from torch.utils.data import Dataset
from wfe.datamodules.datasets.utils import *
import pandas  as pd
import dask.array as da




class SentinelDataModuleWithLabels(LightningDataModule):

    def __init__(self, 
                 csv_file: str,
                 chip_size: int,
                 labels_base_path: str,
                 token: Optional[str] = None,
                 batch_size = 32):
        super().__init__()
        self.csv_file = csv_file
        self.chip_size = chip_size
        self.labels_base_path = labels_base_path
        self.token = token
        self.batch_size = batch_size

    def setup(self, stage=None):
        
        transform = Compose([
                             wfetransforms.ItemBands([3,2,1]),
                             wfetransforms.ItemRemoveZeroRevisits(),
                             wfetransforms.ItemRandomRevisits(1),
                             wfetransforms.ItemSelectTimeStep(timestep_nb=0),
                             wfetransforms.SouthEnglandLabelsCropNoCrop(),
                             wfetransforms.ItemResize((128,128)),       
                             wfetransforms.ItemReshapeLabel(),
                             wfetransforms.ItemNumpyToTensor(), 
                             wfetransforms.ItemDropKey(key='timestamps')
                            ])        
        

        self.train_dataset = SentinelTimeSeriesCSVDatasetLabels( 
            self.csv_file,
            self.chip_size,
            self.labels_base_path,
            transform = transform,
            token=self.token
        )
        
        
        
        self.val_dataset = self.train_dataset
        
    def train_dataloader(self):
        return DataLoader(
            self.train_dataset,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=8,
            drop_last=True,
            pin_memory=True,
        )

    def val_dataloader(self):
        return DataLoader(
            self.val_dataset,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=8,
            drop_last=True,
            pin_memory=True,
        )
