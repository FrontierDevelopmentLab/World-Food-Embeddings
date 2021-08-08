import os
from argparse import ArgumentParser

import numpy as np
import pytorch_lightning as pl
import torch
import wfe.datamodules.transforms as wfetransforms
from loguru import logger
from pytorch_lightning.callbacks import LearningRateMonitor
from pytorch_lightning.callbacks import ModelCheckpoint
from pytorch_lightning.loggers import WandbLogger
from pytorch_lightning.plugins import DDPPlugin
from torchvision.transforms import Compose
from wfe.datamodules.sentinel_datamodule import SentinelDataModule
from wfe.models.modules.moco2_module import Moco_v2
from wfe.models.wdsrnet3D_model import WDSRnet3D

if __name__ == '__main__':
    """
    ## 6 mins / patch
    python train_embeddings_3D.py --gpus -1 --batch_size 8 --num_workers 8 --cache_path /mnt/cache --online_val_every_n_epoch 4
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
    parser.add_argument('--run', default=None, type=str)
    parser.add_argument('--project', default='default', type=str)
    parser.add_argument('--precision', default=32, type=int)
    parser.add_argument('--checkpoint', default='checkpoints', type=str)
    parser.add_argument('--learning_rate', default=0.03, type=float)
    parser.add_argument('--persistent_workers', default=0, type=int)
    parser.add_argument('--pin_memory', default=0, type=int)
    parser.add_argument('--visible_gpus', type=str, default=None)
    parser.add_argument('--limit_train_batches', type=float, default=1.0)
    parser.add_argument('--emb_dim', default=128, type=int)
    parser.add_argument('--num_negatives_factor', default=100, type=int)
    parser.add_argument('--max_train_size', default=1.0, type=float)
    parser.add_argument('--max_val_size', default=1.0, type=float)
    args = parser.parse_args()
    print(args)

    pin_memory = bool(args.pin_memory)
    persistent_workers = bool(args.persistent_workers)

    os.environ['CUDA_VISIBLE_DEVICES'] = args.visible_gpus
    # Data ###################################################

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
            # wfetransforms.ItemRandomChip(args.chip_size),
            wfetransforms.SouthEnglandLabelsDigimapCropNoCrop(),  # does to touch the chip
            wfetransforms.LabelsPctCrop(),  # does to touch the chip
            wfetransforms.ItemRandomNeighbour(1000),
            wfetransforms.ItemToTensor(['q', 'k', 'label'], torch.float32),
            wfetransforms.ItemNormalize(
                mean=[846.8923333, 1018.39123831, 1179.93251301],
                std=[700.13525823, 603.30089086, 655.0247928],
                keys=['q', 'k'],
            ),
            wfetransforms.Permute(
                keys=['q', 'k'],
                dims=[1, 0, 2, 3],
            ),  # (B, C, T, H, W)
            wfetransforms.Slice((slice(None), slice(11)), keys=['q', 'k']),
            wfetransforms.ItemDropKey(['timestamps', 'path']),
        ],
    )

    # Instantiate it (we are using here the Embeddings data module, without labels)
    sdm = SentinelDataModule(
        zarr_root_dirs=[
            'gs://wfe-main-eu-west4/data/south_england/s2_data/04_L1_South_England__2019-01-01__2021-05-30',
        ],
        zarr_labels_root_dirs=[
            'gcs://wfe-main-eu-west4/data/south_england/labels/labels_se_digimap_2019_v2',
        ],
        csv_file='south_england.csv.gz',  # csv generate to store path|chip_slices
        zarr_patch_size=1000,  # original zarr dataset patch size
        chip_size=args.chip_size,
        overwrite_csv=True,  # If we want to overwrite the csv
        rechunk=False,  # Not working right now, but it'll rechunk the dataset
        preprocess=preprocess,
        transforms=transform,
        split=(90, 5, 5),  # train, val, test split
        batch_size=args.batch_size,  # this is the batch size that counts
        num_workers=args.num_workers,
        cache_path=args.cache_path,
        prefetch_factor=args.prefetch_factor,
        persistent_workers=persistent_workers,
        pin_memory=pin_memory,
        max_train_size=args.max_train_size,
        max_val_size=args.max_val_size,
    )

    # Model ##################################################
    pooling_size = args.emb_dim
    encoder = WDSRnet3D(
        in_channels=3,
        num_filters=32,
        num_res_blocks=8,
        res_block_expansion=6,
        scale=1,
        timestamps=11,
        use_head=True,
        fc_output=128,
    )

    model = Moco_v2(
        learning_rate=args.learning_rate,
        base_encoder=encoder,
        num_negatives=args.batch_size * args.num_negatives_factor,
        use_mlp=True,
        emb_dim=args.emb_dim,
    )

    # Train ##################################################

    run = args.run
    if run is None:
        logger.info(f'Logging run: {run}')
        run = f'WDSRnet3D-{list(encoder.hparams.values())}'

    wandb_logger = WandbLogger(name=run, project=args.project, entity='wfe')

    checkpoint_callback = ModelCheckpoint(dirpath=args.checkpoint, filename='{epoch}')

    trainer = pl.Trainer.from_argparse_args(
        args,
        logger=wandb_logger,
        callbacks=[
            checkpoint_callback,
            # LogImagePredictions(),
            LearningRateMonitor(logging_interval='step'),
        ],
        plugins=[DDPPlugin(find_unused_parameters=False)],
        precision=args.precision,
        limit_train_batches=args.limit_train_batches,
        max_epochs=args.max_epochs,
    )

    trainer.fit(model, datamodule=sdm)
