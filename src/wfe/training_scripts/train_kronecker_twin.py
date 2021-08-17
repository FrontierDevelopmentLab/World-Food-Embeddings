from argparse import ArgumentParser

import numpy as np
import torch
from torch import nn
from torchvision.transforms import Compose

import pytorch_lightning as pl
from pytorch_lightning.callbacks import LearningRateMonitor
from pytorch_lightning.callbacks import ModelCheckpoint
from pytorch_lightning.loggers import WandbLogger
from pl_bolts.callbacks import ModuleDataMonitor

import wfe.datamodules.transforms as wfetransforms
from wfe.datamodules.datasets.sentinel_datasets import S2_MEAN, S2_MEAN_100
from wfe.datamodules.datasets.sentinel_datasets import S2_STD, S2_STD_100
from wfe.datamodules.sentinel_datamodule import SentinelDataModule
from wfe.models.kronecker_twin import KroneckerTwinLightning
from wfe.models.xblock.xblock import XBlockEncoder
from wfe.models.ssl_online import SSLOnlineEvaluator


if __name__ == '__main__':
    '''
    python train_kronecker_twin.py --gpus -1 --batch_size 4 --num_workers 20 --cache_path /mnt/cache/cache_100 --months 12 --max_epochs 1
    '''

    pl.seed_everything(1337)

    # Args ###################################################

    parser = ArgumentParser()
    parser = pl.Trainer.add_argparse_args(parser)  # Trainer-specific args
    parser = ArgumentParser(
        parents=[parser],
        conflict_handler='resolve',
        add_help=False,
    )
    parser.add_argument('--accelerator', type=str, default='ddp')
    parser.add_argument('--gpus', type=str, default=None)
    parser.add_argument('--max_epochs', type=int, default=1000)
    parser.add_argument('--name', type=str, default='')
    parser.add_argument('--num_workers', default=0, type=int)
    parser.add_argument('--batch_size', default=8, type=int)
    parser.add_argument('--online_max_epochs', type=int, default=5)
    parser.add_argument('--online_val_every_n_epoch', type=int, default=10)
    parser.add_argument('--cache_path', default=None, type=str)
    parser.add_argument('--chip_size', default=100, type=int)
    parser.add_argument('--months', default=24, type=int)
    parser.add_argument('--learning_rate', type=float, default=0.01)
    parser.add_argument('--log_every_n_steps', type=int, default=10)
    parser.add_argument('--debug', default=False, action='store_true')
    args = parser.parse_args()

    if args.debug:
        print('DEBUG MODE')
        args.fast_dev_run = True
        args.online_max_epochs = 1
        args.online_val_every_n_epoch = 1
        args.online_limit_train_batches = 1
        args.online_limit_val_batches = 1
        args.logger = None
    else:
        # TODO: SSLOnlineEvaluator.add_argparse_args
        args.online_limit_train_batches = 500//args.batch_size
        args.online_limit_val_batches = 500//args.batch_size

    # Data ###################################################

    BAND_IDX = [3, 2, 1, 0, 4, 5, 6, 7, 9, 10, 11]

    # Preprocessing transforms, including anything deterministic (might already be cached as numpy arrays)
    preprocess = Compose(
        [
            wfetransforms.ItemBands(BAND_IDX),
            wfetransforms.ComputeDaskToNumpy(['perc'], np.int16),
            wfetransforms.ItemRemoveEmptyRevisits(channels=BAND_IDX),
            wfetransforms.ItemBestRevisitsPerMonth(channels=BAND_IDX),
            wfetransforms.ComputeDaskToNumpy(['label', 'chip', 'mask'], np.int16),
            wfetransforms.ItemDropKey(['chip_start', 'patch_id']),
        ],
    )

    # Transforms that may include random augmentations
    transform = Compose(
        [
            wfetransforms.SouthEnglandLabelsDigimapCropNoCrop(),  # does to touch the chip
            wfetransforms.LabelsPctCrop(),  # does not touch the chip
            wfetransforms.ItemToTensor(['chip', 'label'], torch.float32),
            wfetransforms.ItemNormalize(S2_MEAN_100, S2_STD_100),
            wfetransforms.Permute(keys=['chip'], dims=[1, 0, 2, 3]),  # (C, T, H, W)
            wfetransforms.SliceMonths(months=args.months),
            #wfetransforms.TimeSeriesQueryAndKey(months=12),
            wfetransforms.ItemDropKey(['timestamps']),
        ],
    )

    # Setup DataModule
    dm = SentinelDataModule(
        zarr_root_dirs=[
            'gs://wfe-main-eu-west4/data/south_england/s2_data/04_L1_South_England__2019-01-01__2021-05-30',
        ],
        zarr_labels_root_dirs=[
            'gcs://wfe-main-eu-west4/data/south_england/labels/labels_se_digimap_2019_v2',
        ],
        csv_file='south_england.csv.gz',  # csv generate to store path|chip_slices
        zarr_patch_size=1000,  # original zarr dataset patch size
        chip_size=args.chip_size,  # chip size to extract
        overwrite_csv=True,  # If we want to overwrite the csv
        rechunk=False,  # Not working right now, but it'll rechunk the dataset
        preprocess=preprocess,
        transforms=transform,
        split=(90, 5, 5),  # train, val, test split
        batch_size=args.batch_size,  # this is the batch size that counts
        num_workers=args.num_workers,
        cache_path=args.cache_path,
    )
    dm.prepare_data()  # Create CSV. Runs once.
    dm.setup()  # Prepare datasets. Runs once per GPU.

    # Model ##################################################

    d = 32  # spatial embedding dim
    L = 16  # temporal embedding dim

    # Image encoder
    params_xblock = dict(
        in_channels=len(BAND_IDX),
        out_channels=d,
        #bypass_channels=48,
        #stem_channels=64,
        #block_channels=[64, 64, 64, 64, 64],
        #block_n_channels=32,
        bypass_channels=24,
        stem_channels=32,
        block_channels=[32, 32, 32, 32, 32],
        block_n_channels=16,
    )
    space_encoder = XBlockEncoder(**params_xblock)

    # Pixel-timeseries encoder
    time_encoder = nn.Sequential(
        nn.Linear(in_features=args.months, out_features=64),
        nn.ReLU(),
        nn.Linear(in_features=64, out_features=L),
    )

    model = KroneckerTwinLightning(
        space_encoder=space_encoder,
        time_encoder=time_encoder,
        learning_rate=args.learning_rate,
        learning_rate_decay=0.9,
        learning_rate_patience=1,
        momentum=0.9,
        weight_decay=1e-4,
    )

    # Train ##################################################

    wandb_logger = WandbLogger(project='KroneckerTwin', entity='wfe')
    experiment_name = args.name or wandb_logger.experiment.id

    checkpoint_callback = ModelCheckpoint(dirpath='./lightning_logs', filename='{epoch}', monitor='val/loss', mode='min')
    #    save_top_k=1,
    ##    verbose=True,
    #    filename=f'{experiment_name}_' + '{epoch:02d}-{val_loss:.3f}',
    #)

    online_evaluator = SSLOnlineEvaluator(
        z_dim=L * d,
        encoder_attr='kroneckertwin',
        batch_size=16,
        num_workers=4,
        max_epochs=args.online_max_epochs,
        check_val_every_n_epoch=args.online_val_every_n_epoch,
        only_device='cuda:0',
        limit_train_batches=args.online_limit_train_batches,
        limit_val_batches=args.online_limit_train_batches,
    )

    trainer = pl.Trainer.from_argparse_args(
        args,
        logger=wandb_logger,
        callbacks=[
            checkpoint_callback,
            LearningRateMonitor(logging_interval='step'),
            online_evaluator,
            ModuleDataMonitor(),
        ],
    )

    trainer.fit(model, datamodule=dm)
