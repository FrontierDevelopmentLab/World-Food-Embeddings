import os
from argparse import ArgumentParser
from copy import deepcopy

import numpy as np
import pytorch_lightning as pl
import torch
import wfe.datamodules.transforms as wfetransforms
from pytorch_lightning.callbacks import ModelCheckpoint
from pytorch_lightning.loggers import WandbLogger
from torchvision.transforms import Compose
from wfe.datamodules.datasets.sentinel_datasets import S2_MEAN, S2_MEAN_100
from wfe.datamodules.datasets.sentinel_datasets import S2_STD, S2_STD_100
from wfe.datamodules.sentinel_datamodule import SentinelDataModule
from wfe.models.moco2_timeseries import MocoV2
from wfe.models.segmentation_model import SegmentationModel

# GET THE BACKBONE
# load encoder and fine tune the unet!


if __name__ == '__main__':
    '''
    ## 6 mins / patch
    python train_downstream.py --gpus -1 --batch_size 4 --num_workers 3 --cache_path /raid/cache_supervised/
    --visible_gpus '5,6,7' --experiment_name 'embeddings+DS Unet3d 10%'
    --limit_train_batches 0.1 --limit_val_batches 0.1 --precision 16
    --checkpoint_name '01perc_prec16'

    python train_downstream.py --gpus -1 --batch_size 4 --num_workers 3
    --cache_path /mnt/cache/cache_supervised/  --visible_gpus '8,9,10,11,12,13,14,15'
    --experiment_name 'embeddings+DS Unet3d' --limit_train_batches 0.1 --limit_val_batches 0.1
    --precision 16 --checkpoint_name '01perc_prec16'
    '''

    pl.seed_everything(1337)

    # Args ###################################################

    parser = ArgumentParser()
    parser = pl.Trainer.add_argparse_args(parser)  # Trainer-specific args
    # parser = LitModel.add_model_specific_args(parser)  # PL model-specific args
    parser = ArgumentParser(
        parents=[parser],
        conflict_handler='resolve',
        add_help=False,
    )
    parser.add_argument('--accelerator', type=str, default='ddp')
    parser.add_argument('--gpus', type=str, default=None)
    parser.add_argument('--visible_gpus', type=str, default=None)
    parser.add_argument('--max_epochs', type=int, default=100)
    parser.add_argument('--name', type=str, default='')
    parser.add_argument('--experiment_name', type=str, default='embeddings+DS Unet3d')
    parser.add_argument('--checkpoint_name', type=str, default='')
    parser.add_argument('--num_workers', default=0, type=int)
    parser.add_argument('--batch_size', default=8, type=int)
    parser.add_argument('--cache_path', default=None, type=str)
    parser.add_argument('--chip_size', default=224, type=int)
    parser.add_argument('--freeze_encoder', default=True)
    parser.add_argument('--chip_size', default=224, type=int)
    args = parser.parse_args()
    print(args)

    os.environ['CUDA_VISIBLE_DEVICES'] = args.visible_gpus
    ckpt_path = 'gs://wfe-main-eu-west4/checkpoints/unsupervised-3d-unet-11band-100x100.ckpt'
   # ckpt_path = 'gs://wfe-main-eu-west4/checkpoints/unsupervised-3d-unet-0.8.ckpt'   #gs://wfe-main-eu-west4/checkpoints/unsupervised-3d-unet.ckpt'
    model_pretrained = MocoV2.load_from_checkpoint(ckpt_path)
    backbone = deepcopy(model_pretrained.encoder_q)
    # load 3d unet with pretrained backbone
    model_pretrained_backbone = SegmentationModel(in_channels=9, encoder=backbone, freeze_encoder= bool(args.freeze_encoder))

    # ADD IT TO THE FULL UNET

    checkpoint_callback = ModelCheckpoint(
        dirpath='./checkpoints_downstream' + args.checkpoint_name,
        filename='{epoch}',
    )  # train supervised model with froozen unet

    wandb_logger = WandbLogger(name=args.experiment_name, project='UNET3D', entity='wfe')

    trainer_downstream = pl.Trainer.from_argparse_args(
        args,
        gpus=args.gpus,
        accelerator=args.accelerator,
        logger=wandb_logger,
        checkpoint_callback=checkpoint_callback,
        max_epochs=args.max_epochs,
    )

    # DATASET FOR DOWNSTREAM

    # Define preprocess (to get numpy array)
    preprocess = Compose(
        [
            #wfetransforms.ItemBands([3, 2, 1]),
            wfetransforms.ItemBands([3,2,1,0,4,5,6,7,9,10,11]),
            wfetransforms.ComputeDaskToNumpy(['perc'], np.int16),
            wfetransforms.ItemRemoveEmptyRevisits(channels=[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10]),
            wfetransforms.ItemBestRevisitsPerMonth(channels=[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10]),
            wfetransforms.ComputeDaskToNumpy(['label', 'chip', 'mask'], np.int16),
            wfetransforms.ItemDropKey(['chip_start', 'patch_id']),
        ],
    )

    transform_supervised = Compose(
        [
            wfetransforms.SouthEnglandLabelsDigimapCropNoCrop(),
            wfetransforms.ItemToTensor(['chip', 'label'], torch.float32),
           # wfetransforms.ItemNormalize(S2_MEAN[[3, 2, 1]], S2_STD[[3, 2, 1]]),
            wfetransforms.ItemNormalize(S2_MEAN_100, S2_STD_100),
            wfetransforms.Permute(keys=['chip'], dims=[1, 0, 2, 3]),  # (B, C, T, H, W)
            wfetransforms.SliceMonths(months=12),  # we need two years, then will be split into q and k
            wfetransforms.ItemDropKey(['timestamps']),
        ],
    )

    # Instantiate the DataModule
    ssdm = SentinelDataModule(
        zarr_root_dirs=[
            'gs://wfe-main-eu-west4/data/south_england/s2_data/04_L1_South_England__2019-01-01__2021-05-30',
        ],
        zarr_labels_root_dirs=['gcs://wfe-main-eu-west4/data/south_england/labels/labels_se_digimap_2019_v2'],
        csv_file='south_england.csv.gz',
        zarr_patch_size=1000,
        chip_size=args.chip_size,
        overwrite_csv=True,
        rechunk=False,
        preprocess=preprocess,
        transforms=transform_supervised,

        split=(80, 19, 1),  # 70%, 30%, 10% splits
        batch_size=args.batch_size,  # this is the batch size that counts
        num_workers=args.num_workers,
        cache_path=args.cache_path,
    )

    # Create CSV. This is a lightning standard, this will run only once
    ssdm.prepare_data()
    # Prepare the datasets. This is a lightning standard, this will run one time per GPU
    ssdm.setup()

    # TRAIN DOWNSTREAM

    trainer_downstream.fit(model_pretrained_backbone, datamodule=ssdm)
