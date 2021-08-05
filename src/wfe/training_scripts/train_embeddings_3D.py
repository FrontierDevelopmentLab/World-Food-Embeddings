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
from wfe.datamodules.sentinel_datamodule import SentinelSupervisedDataModule
from wfe.models.moco2_timeseries import MocoV2
from wfe.models.modules.unet3d_encoder import UNet3DEncoder
from wfe.models.ssl_online import SSLOnlineEvaluator


if __name__ == '__main__':
    '''
    ## 6 mins / patch
    python train_embeddings_3D.py --gpus -1 --batch_size 8 --num_workers 8 --cache_path /mnt/cache --online_val_every_n_epoch 4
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
    parser.add_argument('--max_epochs', type=int, default=200)
    parser.add_argument('--name', type=str, default='')
    parser.add_argument('--num_workers', default=0, type=int)
    parser.add_argument('--batch_size', default=8, type=int)
    parser.add_argument('--online_max_epochs', type=int, default=5)
    parser.add_argument('--online_val_every_n_epoch', type=int, default=5)
    parser.add_argument('--cache_path', default=None, type=str)
    parser.add_argument('--chip_size', default=224, type=int)
    args = parser.parse_args()
    print(args)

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
            # wfetransforms.SaveCompressed(['chip'], 'cache_jupyter')
        ],
    )

    # Define some transforms
    transform = Compose(
        [
            wfetransforms.SouthEnglandLabelsDigimapCropNoCrop(),  # does to touch the chip
            wfetransforms.LabelsPctCrop(),  # does to touch the chip
            wfetransforms.ItemToTensor(['chip', 'label'], torch.float32),
            wfetransforms.ItemNormalize(S2_MEAN[[3, 2, 1]], S2_STD[[3, 2, 1]]),
            wfetransforms.SliceMonths(months=24),  # we need two years, then will be split into q and k
            wfetransforms.Permute(keys=['chip'], dims=[1, 0, 2, 3]),  # (B, C, T, H, W)
            wfetransforms.TimeSeriesQueryAndKey(months=12),
            wfetransforms.ItemDropKey(['timestamps',])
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
    sdm.prepare_data()  # Create CSV. Runs only once.
    sdm.setup()  # Prepare datasets. Runs once per GPU.
    #breakpoint()

#     # Define preprocess (to get numpy array)
#     preprocess_SSL_evaluator = Compose(
#         [
#             wfetransforms.ItemBands([3, 2, 1]),
#             wfetransforms.ComputeDaskToNumpy(['perc'], np.int16),
#             wfetransforms.ItemRemoveEmptyRevisits(channels=[0, 1, 2]),
#             wfetransforms.ItemBestRevisitsPerMonth(channels=[0, 1, 2]),
#             wfetransforms.ComputeDaskToNumpy(['label', 'chip', 'mask'], np.int16),
#             wfetransforms.ItemDropKey(['chip_start', 'patch_id']),
#             # wfetransforms.SaveCompressed(['chip'], 'cache_jupyter')
#         ],
#     )

#     transform_SSL_evaluator = Compose(
#         [
#             wfetransforms.SouthEnglandLabelsDigimapCropNoCrop(),
#             wfetransforms.LabelsPctCrop(),
#             wfetransforms.ItemToTensor(['chip', 'label'], torch.float32),
#             wfetransforms.ItemNormalize(S2_MEAN[[3, 2, 1]], S2_STD[[3, 2, 1]]),
#             wfetransforms.SupervisedTraining(months=12),
#         ],
#     )

#     # DataModule for the SSL evaluator
#     ssdm_SSL_evaluator = SentinelSupervisedDataModule(
#         zarr_root_dirs=[
#             'gs://wfe-main-eu-west4/data/south_england/s2_data/04_L1_South_England__2019-01-01__2021-05-30',
#         ],
#         zarr_labels_root_dirs=[
#             'gcs://wfe-main-eu-west4/data/south_england/labels/labels_se_digimap_2019_v2',
#         ],
#         #csv_file='south_england.csv.gz',
#         csv_file='south_england_embs.csv.gz',  # ensures the same split as the unsupervised datamodule
#         overwrite_csv=False,  # IMPORTANT: do not overwrite the resused csv
#         zarr_patch_size=1000,
#         chip_size=args.chip_size,
#         rechunk=False,
#         preprocess=preprocess_SSL_evaluator,
#         transforms=transform_SSL_evaluator,
#         #split=(1, 1, 98),  # train, val, test split
#         split=(90, 5, 5),  # train, val, test split
#         batch_size=args.batch_size,
#         num_workers=args.batch_size,
#         cache_path=args.cache_path,
#     )
#     ssdm_SSL_evaluator.prepare_data()
#     ssdm_SSL_evaluator.setup()

    # Model ##################################################

    encoder = UNet3DEncoder(in_channels=3)
    model = MocoV2(
        base_encoder=encoder,
        encoder_output_dim=512,
        emb_dim=128,
        num_workers=8,
        num_negatives=(4 * args.batch_size * 16),  # multiple of effective batch size (with ddp, GPUS x batch_size)
        encoder_momentum=0.999,
        softmax_temperature=0.07,
        learning_rate=0.03,
        momentum=0.9,
        weight_decay=1e-4,
        batch_size=args.batch_size,
        emb_spaces=1,
    )

    # Train ##################################################

    wandb_logger = WandbLogger(name='Unsupervised Unet3d embeddings', project='UNET3D', entity='wfe')

    checkpoint_callback = ModelCheckpoint(dirpath='./checkpoints_unsupervised_3DUnet', filename='{epoch}')

    online_evaluator = SSLOnlineEvaluator(
        #datamodule=ssdm_SSL_evaluator,
        datamodule=sdm,
        z_dim=model.mlp_dim,
        max_epochs=args.online_max_epochs,
        check_val_every_n_epoch=args.online_val_every_n_epoch,
        only_device='cuda:0',
        limit_train_batches=1000//args.batch_size,
        limit_val_batches=1000//args.batch_size,
    )

    trainer = pl.Trainer.from_argparse_args(
        args,
        logger=wandb_logger,
        callbacks=[
            checkpoint_callback,
            # LogImagePredictions(),
            LearningRateMonitor(logging_interval='step'),
            online_evaluator,
        ],
        plugins=[DDPPlugin(find_unused_parameters=False)],
    )

    trainer.fit(model, datamodule=sdm)
