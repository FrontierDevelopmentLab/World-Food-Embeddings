import os
from argparse import ArgumentParser

import numpy as np
import pytorch_lightning as pl
import torch
import wfe.datamodules.transforms as wfetransforms
from pytorch_lightning.callbacks import LearningRateMonitor
from pytorch_lightning.callbacks import ModelCheckpoint
from pytorch_lightning.loggers import WandbLogger
from pytorch_lightning.plugins.ddp_plugin import DDPPlugin
from torchvision.transforms import Compose
from wfe.datamodules.datasets.sentinel_datasets import S2_MEAN
from wfe.datamodules.datasets.sentinel_datasets import S2_STD
from wfe.datamodules.sentinel_datamodule import SentinelDataModule
from wfe.models.modules.unet3d_encoder import UNet3DEncoder
from wfe.models.segmentation_model import SegmentationModel


if __name__ == '__main__':
    '''
    ##
    python train_supervised.py --gpus -1 --batch_size 16 --num_workers 3 --cache_path /raid/cache_supervised/
    --visible_gpus '5,6,7' --experiment_name 'Supervised Unet3d 10%'
    --limit_train_batches 0.1 --limit_val_batches 0.1 --precision 16
    --checkpoint_name '01perc_prec16'


    '''
    pl.seed_everything(1337)

    parser = ArgumentParser()
    parser = pl.Trainer.add_argparse_args(parser)  # Trainer-specific args
    # parser = LitModel.add_model_specific_args(parser)  # PL model-specific args
    parser = ArgumentParser(
        parents=[parser],
        conflict_handler='resolve',
        add_help=False,
    )
    parser.add_argument('--accelerator', type=str, default='ddp')
    parser.add_argument('--experiment_name', type=str, default='supervised Unet3d')
    parser.add_argument('--gpus', type=str, default='0')
    parser.add_argument('--visible_gpus', type=str, default=None)
    parser.add_argument('--max_epochs', type=int, default=200)
    parser.add_argument('--name', type=str, default='')
    parser.add_argument('--num_workers', default=8, type=int)
    parser.add_argument('--batch_size', default=16, type=int)
    args = parser.parse_args()
    print(args)
    os.environ['CUDA_VISIBLE_DEVICES'] = args.visible_gpus
    # Define some transforms
    preprocess = Compose(
        [
            wfetransforms.ItemBands([3, 2, 1]),
            wfetransforms.ComputeDaskToNumpy(['perc'], np.int16),
            wfetransforms.ItemRemoveEmptyRevisits(channels=[0, 1, 2]),
            wfetransforms.ItemBestRevisitsPerMonth(channels=[0, 1, 2]),
            wfetransforms.ComputeDaskToNumpy(['label', 'chip', 'mask'], np.int16),
            wfetransforms.ItemDropKey(['chip_start', 'patch_id']),
            # wfetransforms.SaveCompressed(['chip'], 'cache_jupyter')
        ],
    )

    transform_supervised = Compose(
        [
            wfetransforms.SouthEnglandLabelsDigimapCropNoCrop(),
            wfetransforms.ItemToTensor(['chip', 'label'], torch.float32),
            wfetransforms.ItemNormalize(S2_MEAN[[3, 2, 1]], S2_STD[[3, 2, 1]]),
            wfetransforms.SliceMonths(months=24),  # we need two years, then will be split into q and k
            wfetransforms.Permute(keys=['chip'], dims=[1, 0, 2, 3]),  # (B, C, T, H, W)
            wfetransforms.TimeSeriesQueryAndKey(months=12),
            wfetransforms.ItemDropKey(['timestamps']),
        ],
    )

    ssdm = SentinelDataModule(
        zarr_root_dirs=[
            'gcs://fdl2021-wfe-data-dev/datasets/04_L1_South_England__2019-01-01__2021-05-30',
        ],
        zarr_labels_root_dirs=['gcs://wfe-main-eu-west4/data/south_england/labels/labels_se_digimap_2019_v2'],
        csv_file='south_england.csv.gz',
        zarr_patch_size=1000,
        chip_size=224,
        overwrite_csv=True,
        rechunk=False,
        preprocess=preprocess,
        transforms=transform_supervised,

        split=(80, 10, 10),  # 70%, 30%, 10% splits
        batch_size=args.batch_size,  # this is the batch size that counts
        num_workers=args.num_workers,
        cache_path=args.cache_path,
    )

    # Create CSV. This is a lightning standard, this will run only once
    ssdm.prepare_data()
    # Prepare the datasets. This is a lightning standard, this will run one time per GPU
    ssdm.setup()

    encoder = UNet3DEncoder(in_channels=3)
    model_supervised = SegmentationModel(in_channels=3)

    checkpoint_callback = ModelCheckpoint(dirpath='./checkpoints_supervised', filename='{epoch}')
    wandb_logger = WandbLogger(name=args.experiment_name, project='UNET3D', entity='wfe')

    trainer = pl.Trainer.from_argparse_args(
        args,
        callbacks=[
            checkpoint_callback,
            # LogImagePredictions(),
            LearningRateMonitor(logging_interval='step'),
        ],
        logger=wandb_logger,
        plugins=[DDPPlugin(find_unused_parameters=False)],
    )

    trainer.fit(model_supervised, datamodule=ssdm)
