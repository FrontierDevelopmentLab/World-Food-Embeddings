import os
# os.environ['CUDA_VISIBLE_DEVICES'] = '4,5,6,7'

from argparse import ArgumentParser

import numpy as np
import torch
import pandas as pd

import pytorch_lightning as pl
from pytorch_lightning import Trainer
from pytorch_lightning.callbacks import LearningRateMonitor
from pytorch_lightning.callbacks import ModelCheckpoint
from pytorch_lightning.loggers import WandbLogger
from pytorch_lightning.plugins.ddp_plugin import DDPPlugin
from torchvision.transforms import Compose

import wfe.datamodules.transforms as wfetransforms
from wfe.callbacks.wandb_callbacks import LogImagePredictions
from wfe.datamodules.datasets.sentinel_datasets import S2_MEAN
from wfe.datamodules.datasets.sentinel_datasets import S2_STD
from wfe.datamodules.sentinel_datamodule import SentinelSupervisedDataModule
from wfe.models.modules.unet3d_encoder import UNet3DEncoder
from wfe.models.segmentation_model import SegmentationModel



if __name__ == '__main__':

    pl.seed_everything(1337)

    ## Args ###################################################

    parser = ArgumentParser()
    parser = pl.Trainer.add_argparse_args(parser)  # Trainer-specific args
    #parser = LitModel.add_model_specific_args(parser)  # PL model-specific args
    parser = ArgumentParser(
        parents=[parser],
        conflict_handler='resolve',
        add_help=False,
    )
    parser.add_argument('--accelerator', type=str, default='ddp')
    parser.add_argument('--gpus', type=str, default="0")
    parser.add_argument('--max_epochs', type=int, default=200)
    parser.add_argument('--name', type=str, default='')
    parser.add_argument('--num_workers', default=30, type=int)
    parser.add_argument('--batch_size', default=16, type=int)
    args = parser.parse_args()
    print(args)


    ## Data ###################################################

    # Define some transforms
    transform = Compose(
        [
            wfetransforms.ItemBands([3, 2, 1]),
            wfetransforms.ComputeDaskToNumpy(['perc'], np.int16),
            wfetransforms.ItemRemoveEmptyRevisits(channels=[0, 1, 2]),
            wfetransforms.ItemBestRevisitsPerMonth(channels=[0, 1, 2]),
            wfetransforms.ComputeDaskToNumpy(['label', 'chip', 'mask'], np.int16),
            wfetransforms.SouthEnglandLabelsDigimapCropNoCrop(),
            wfetransforms.ItemToTensor(['chip', 'label'], torch.float32),
            wfetransforms.ItemNormalize(S2_MEAN[[3, 2, 1]], S2_STD[[3, 2, 1]]),
            wfetransforms.SupervisedTraining(),
        ],
    )

    # Instantiate the DataModule
    ssdm = SentinelSupervisedDataModule(
        zarr_root_dirs=[
            #'/raid/wfe/data/03_L1_South_England__2021-01-01__2021-05-30_nofilters',
            'gcs://wfe-main-eu-west4/data/south_england/s2_data/03_L1_South_England__2021-01-01__2021-05-30_nofilters',
        ],
        zarr_labels_root_dirs=[
            #'/raid/wfe/data/labels_se_digimap_2019_v2',
            'gcs://wfe-main-eu-west4/data/south_england/labels/labels_se_digimap_2019_v2'
        ],
        csv_file='south_england.csv.gz',
        zarr_patch_size=1000,
        chip_size=224,
        overwrite_csv=True,
        rechunk=False,
        transforms=transform,
        split=(70, 20, 10),  # train, val, test split
        batch_size=args.batch_size,
        num_workers=args.num_workers,
    )

    # Create CSV. This is a lightning standard, this will run only once
    ssdm.prepare_data()
    # Prepare the datasets. This is a lightning standard, this will run one time per GPU
    ssdm.setup()
    print(ssdm.batch_size)

    ## Model ##################################################

    encoder = UNet3DEncoder(in_channels=3)
    model_supervised = SegmentationModel(in_channels=3)


    ## Train ##################################################

    checkpoint_callback = ModelCheckpoint(dirpath='./checkpoints_dolo', filename='{epoch}')
    wandb_logger = WandbLogger(name='Supervised Unet3d scheduler', project='UNET3D', entity='wfe')

    trainer = pl.Trainer.from_argparse_args(
        args,
        #gpus=[1,2],
        #checkpoint_callback=checkpoint_callback,
        callbacks=[
            #scheduler,
            #LogImagePredictions(),
            LearningRateMonitor(logging_interval='step'),
        ],
        #logger=wandb_logger,
        #limit_train_batches=1.0,
        #limit_val_batches=1.0,
        #max_epochs=args.max_epochs,
        weights_summary='full',
        plugins=[DDPPlugin(find_unused_parameters=False)],
    )

    trainer.fit(model_supervised, datamodule=ssdm)
