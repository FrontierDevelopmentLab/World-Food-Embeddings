import os
from argparse import ArgumentParser
from collections import OrderedDict
import pytorch_lightning as pl
import torch
import wfe.datamodules.radiant_earth_datamodule as redatamodule
import wfe.datamodules.transforms as wfetransforms
from pytorch_lightning.callbacks import LearningRateMonitor
from pytorch_lightning.callbacks import ModelCheckpoint
from pytorch_lightning.loggers import WandbLogger
from pytorch_lightning.plugins import DDPPlugin
from torchvision.transforms import Compose
from wfe.callbacks.wandb_callbacks import LogImagePredictionsRadiantEarth
from wfe.datamodules.datasets.sentinel_datasets import MEAN
from wfe.datamodules.datasets.sentinel_datasets import STD
from wfe.datamodules.sentinel_datamodule import SentinelDataModule
from wfe.models.radiant_earth_seg import RadiantEarthSegment
from wfe.models.modules.moco2_module import Moco_v2
from wfe.models.wdsrnet3D_model import WDSRnet3D


# from wfe.models.modules.moco2_module import Moco_v2


if __name__ == "__main__":
    """
    ## 6 mins / patch
    python train_embeddings_3D.py --gpus -1 --batch_size 8 --num_workers 8 --cache_path /mnt/cache --online_val_every_n_epoch 4
    """

    pl.seed_everything(1337)

    # Args ###################################################
    parser = ArgumentParser()
    # trainer args
    parser = pl.Trainer.add_argparse_args(parser)
    # model args
    parser = RadiantEarthSegment.add_model_specific_args(parser)

    parser = SentinelDataModule.add_argparse_args(parser)

    parser.add_argument("--run", default=None, type=str)
    parser.add_argument("--project", default="default", type=str)
    parser.add_argument("--visible_gpus", type=str, default=None)
    parser.add_argument("--checkpoint_dir", default="checkpoints", type=str)
    parser.add_argument("--input_channels", default=3, type=int)
    parser.add_argument("--criterion", default="cross_entropy", type=str)
    parser.add_argument("--num_classes", default=10, type=int)
    parser.add_argument("--timestamps", default=7, type=int)
    parser.add_argument("--load_ckpt", default=None, type=str)

    args = parser.parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = args.visible_gpus

    model = RadiantEarthSegment(**args.__dict__)

    print(args)

    # Data ###################################################

    # Define some transforms
    train_transform = Compose(
        [
            wfetransforms.ItemBands([0, 1, 2, 3, 4, 5, 6, 7, 9, 10, 11]),
            # wfetransforms.ItemBands([1, 2, 3, 4]),
            # wfetransforms.RescaleIntensity(),
            wfetransforms.ImageAug(),  # input: T, C, H, W
            wfetransforms.ItemNoFieldToZero(),
            wfetransforms.ItemToTensor(["chip", "labels", "field_ids"], torch.float32),
            # wfetransforms.ShiftLabels(),
            # wfetransforms.ItemNormalize(
            #     MEAN,
            #     STD,
            #     keys=["chip"],
            # ),
            wfetransforms.Permute(keys=["chip"], dims=[1, 0, 2, 3],),  # (C, T, H, W)
        ],
    )

    val_transform = Compose(
        [
            wfetransforms.ItemBands([0, 1, 2, 3, 4, 5, 6, 7, 9, 10, 11]),
            # wfetransforms.ItemBands([1, 2, 3, 4]), # T, C, H, W
            # wfetransforms.RescaleIntensity(),
            wfetransforms.ItemNoFieldToZero(),
            wfetransforms.ItemToTensor(["chip", "labels", "field_ids"], torch.float32),
            # wfetransforms.ShiftLabels(),
            # wfetransforms.ItemNormalize(
            #     MEAN,
            #     STD,
            #     keys=["chip"],
            # ),
            wfetransforms.Permute(keys=["chip"], dims=[1, 0, 2, 3],),  # (B, C, T, H, W)
        ],
    )

    # Instantiate it (we are using here the Embeddings data module, without labels)
    sdm = redatamodule.RadiantEarthDataModule(
        train_transform=train_transform,
        val_transform=val_transform,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        cache_path=args.cache_path,
    )

    run = args.run

    wandb_logger = WandbLogger(name=run, project=args.project, entity="wfe")

    checkpoint_callback = ModelCheckpoint(
        monitor="val_f_loss",
        dirpath=args.checkpoint_dir,
        filename="supervised-wdsr-patch-32-{epoch:02d}-{val_f_loss:.2f}",
        save_top_k=3,
        mode="min",
    )


    encoder = WDSRnet3D(
            int(args.input_channels),
            int(args.features_start),
            12,
            6,
            1,
            out_classes = args.num_classes,
            moco=False
        )

    if args.load_ckpt is not None:

        moco_model = Moco_v2.load_from_checkpoint(
            args.load_ckpt,
            **args.__dict__,
            base_encoder=encoder, 
            strict=False
            # num_classes=None,
            # input_channels=args.input_channels,
            # features_start=args.features_start,
        )

        model.model = moco_model.encoder_q

    trainer = pl.Trainer.from_argparse_args(
        args,
        accelerator="ddp",
        logger=wandb_logger,
        callbacks=[checkpoint_callback, LogImagePredictionsRadiantEarth(),],
        plugins=[DDPPlugin(find_unused_parameters=True)],
        precision=args.precision,
        max_epochs=args.max_epochs,
    )

    trainer.fit(model, datamodule=sdm)
