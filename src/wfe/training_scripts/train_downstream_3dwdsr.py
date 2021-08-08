import os
from argparse import ArgumentParser
from copy import deepcopy

import numpy as np
import pytorch_lightning as pl
import torch
import wfe.datamodules.transforms as wfetransforms
from pytorch_lightning.callbacks import LearningRateMonitor
from pytorch_lightning.callbacks import ModelCheckpoint
from pytorch_lightning.loggers import WandbLogger
from pytorch_lightning.plugins import DDPPlugin
from torchvision.transforms import Compose
from wfe.callbacks.wandb_callbacks import LogImagePredictions
from wfe.datamodules.datasets.sentinel_datasets import S2_MEAN
from wfe.datamodules.datasets.sentinel_datasets import S2_STD
from wfe.datamodules.sentinel_datamodule import SentinelDataModule
from wfe.models.modules.moco2_module import Moco_v2
from wfe.models.segmentation_model import SegmentationModel
from wfe.models.wdsrnet3D_model import WDSRnet3D

# GET THE BACKBONE
# load encoder and fine tune the unet!


if __name__ == '__main__':
    """
    ## 6 mins / patch
    python train_downstream.py --gpus -1 --batch_size 4 --num_workers 3 --cache_path /raid/cache_supervised/
    --visible_gpus '5,6,7' --run 'embeddings+DS Unet3d 10%'
    --limit_train_batches 0.1 --limit_val_batches 0.1 --precision 16
    --checkpoint_name '01perc_prec16'

    python train_downstream.py --gpus -1 --batch_size 4 --num_workers 3
    --cache_path /mnt/cache/cache_supervised/  --visible_gpus '8,9,10,11,12,13,14,15'
    --run 'embeddings+DS Unet3d' --limit_train_batches 0.1 --limit_val_batches 0.1
    --precision 16 --checkpoint_name '01perc_prec16'
    """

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
    parser.add_argument('--max_epochs', type=int, default=200)
    parser.add_argument('--name', type=str, default='')
    parser.add_argument('--num_workers', default=0, type=int)
    parser.add_argument('--batch_size', default=8, type=int)
    parser.add_argument('--online_max_epochs', type=int, default=5)
    parser.add_argument('--online_val_every_n_epoch', type=int, default=5)
    parser.add_argument('--cache_path', default=None, type=str)
    parser.add_argument('--chip_size', default=64, type=int)
    parser.add_argument('--prefetch_factor', default=1, type=int)
    parser.add_argument('--run', default='default', type=str)
    parser.add_argument('--project', default='default', type=str)
    parser.add_argument('--precision', default=32, type=int)
    parser.add_argument('--checkpoint', default='checkpoints', type=str)
    parser.add_argument('--ckpt_path', default=None, type=str)
    parser.add_argument('--learning_rate', default=0.03, type=float)
    parser.add_argument('--persistent_workers', default=0, type=int)
    parser.add_argument('--pin_memory', default=0, type=int)
    parser.add_argument('--visible_gpus', type=str, default=None)
    parser.add_argument('--limit_train_batches', type=float, default=1.0)
    parser.add_argument('--emb_dim', default=128, type=int)
    parser.add_argument('--num_negatives_factor', default=100, type=int)
    parser.add_argument('--pretrained', default=0, type=int)
    parser.add_argument('--max_train_size', default=1.0, type=float)
    parser.add_argument('--max_val_size', default=1.0, type=float)
    args = parser.parse_args()
    print(args)

    pin_memory = bool(args.pin_memory)
    persistent_workers = bool(args.persistent_workers)
    pretrained = bool(args.pretrained)

    os.environ['CUDA_VISIBLE_DEVICES'] = args.visible_gpus

    encoder = WDSRnet3D(
        in_channels=3,
        num_filters=64,
        num_res_blocks=8,
        res_block_expansion=6,
        scale=1,
        timestamps=11,
        use_head=True,
        fc_output=128,
    )
    if pretrained:
        ckpt_path = args.ckpt_path
        checkpoint = torch.load(args.ckpt_path)

        model_pretrained = Moco_v2(
            base_encoder=encoder, use_mlp=True, num_negatives=args.batch_size*args.num_negatives_factor,
        )
        model_pretrained = model_pretrained.load_state_dict(checkpoint['state_dict'])
        encoder = deepcopy(model_pretrained[0])

    model_pretrained_backbone = SegmentationModel(
        in_channels=encoder.hparams.in_channels,
        encoder=None,
        model_choice='WDSRnet3D',
        num_filters=encoder.hparams.num_filters,
        num_res_blocks=encoder.hparams.num_res_blocks,
        res_block_expansion=encoder.hparams.res_block_expansion,
        scale=encoder.hparams.scale,
        timestamps=encoder.hparams.timestamps,
        use_head=False,
        learning_rate=args.learning_rate,
    )

    # ADD IT TO THE FULL UNET

    checkpoint_callback = ModelCheckpoint(
        dirpath=args.checkpoint,
        filename='{epoch}-{val_loss:.2f}',
    )  # train supervised model with froozen unet

    wandb_logger = WandbLogger(name=args.run, project=args.project, entity='wfe')

    # DATASET FOR DOWNSTREAM

    # Define preprocess (to get numpy array)
    # Define preprocess (to get numpy array)
    preprocess = Compose(
        [
            wfetransforms.ItemBands([3, 2, 1]),
            wfetransforms.ComputeDaskToNumpy(['perc'], np.int16),
            wfetransforms.ItemRemoveEmptyRevisits(channels=[0, 1, 2]),
            wfetransforms.ItemBestRevisitsPerMonth(channels=[0, 1, 2]),
            wfetransforms.ComputeDaskToNumpy(['label', 'chip', 'mask'], np.int16),
            wfetransforms.ItemDropKey(['chip_start', 'patch_id']),
        ],
    )

    # Define some transforms
    transform = Compose(
        [
            wfetransforms.SouthEnglandLabelsDigimapCropNoCrop(),  # does to touch the chip
            wfetransforms.ItemToTensor(['chip', 'label'], torch.float32),
            wfetransforms.ItemNormalize(
                S2_MEAN[[3, 2, 1]],
                S2_STD[[3, 2, 1]],
                keys=['chip'],
            ),
            wfetransforms.Permute(
                keys=['chip'],
                dims=[1, 0, 2, 3],
            ),  # (B, C, T, H, W)
            wfetransforms.Slice((slice(None), slice(11)), keys=['chip']),
            wfetransforms.ItemDropKey(['timestamps', 'path']),
        ],
    )

    # Instantiate the DataModule
    ssdm = SentinelDataModule(
        zarr_root_dirs=[
            'gs://wfe-main-eu-west4/data/south_england/s2_data/04_L1_South_England__2019-01-01__2021-05-30',
        ],
        zarr_labels_root_dirs=[
            'gcs://wfe-main-eu-west4/data/south_england/labels/labels_se_digimap_2019_v2',
        ],
        csv_file='south_england.csv.gz',  # csv generate to store path|chip_slices
        zarr_patch_size=1000,  # original zarr dataset patch size
        chip_size=args.chip_size,  # chip size to extract
        overwrite_csv=False,  # Read the csv from the embeddings
        preprocess=preprocess,
        transforms=transform,
        batch_size=args.batch_size,  # this is the batch size that counts
        num_workers=args.num_workers,
        cache_path=args.cache_path,
        prefetch_factor=args.prefetch_factor,
        persistent_workers=persistent_workers,
        pin_memory=pin_memory,
        max_train_size=args.max_train_size,
        max_val_size=args.max_val_size,
    )

    # TRAIN DOWNSTREAM
    trainer_downstream = pl.Trainer.from_argparse_args(
        args,
        gpus=args.gpus,
        accelerator=args.accelerator,
        logger=wandb_logger,
        callbacks=[
            checkpoint_callback,
            LogImagePredictions(),
            LearningRateMonitor(logging_interval='step'),
        ],
        plugins=[DDPPlugin(find_unused_parameters=True)],
        max_epochs=args.max_epochs,
        precision=args.precision,
        limit_train_batches=args.limit_train_batches,
        profiler='simple',
    )

    trainer_downstream.fit(model_pretrained_backbone, datamodule=ssdm)
