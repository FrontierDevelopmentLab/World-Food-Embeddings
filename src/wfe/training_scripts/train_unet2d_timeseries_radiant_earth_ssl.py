import os
from argparse import ArgumentParser

import pytorch_lightning as pl
import torch
import wfe.datamodules.radiant_earth_datamodule as redatamodule
import wfe.datamodules.transforms as wfetransforms
from pytorch_lightning.callbacks import ModelCheckpoint
from pytorch_lightning.loggers import WandbLogger
from pytorch_lightning.plugins import DDPPlugin
from torchvision.transforms import Compose
from wfe.callbacks.wandb_callbacks import LogImagePredictionsRadiantEarthSSL
from wfe.datamodules.sentinel_datamodule import SentinelDataModule
from wfe.models.radiant_earth_fill_holes import RadiantEarthFillHoles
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
    parser = RadiantEarthFillHoles.add_model_specific_args(parser)

    parser = SentinelDataModule.add_argparse_args(parser)

    parser.add_argument("--run", default=None, type=str)
    parser.add_argument("--project", default="default", type=str)
    parser.add_argument("--visible_gpus", type=str, default=None)
    parser.add_argument("--checkpoint_dir", default="checkpoints", type=str)
    parser.add_argument("--input_channels", default=3, type=int)
    parser.add_argument("--criterion", default="cross_entropy", type=str)
    parser.add_argument("--num_classes", default=10, type=int)
    parser.add_argument("--timestamps", default=7, type=int)
    parser.add_argument("--num_negatives_factor", default=100, type=int)

    args = parser.parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = args.visible_gpus

    model = RadiantEarthFillHoles(**args.__dict__)

    print(args)

    # Data ###################################################

    # Define some transforms
    train_transform = Compose(
        [
            wfetransforms.ItemBands([0, 1, 2, 3, 4, 5, 6, 7, 9, 10, 11]),
            # wfetransforms.ItemBands([1, 2, 3, 4]),
            # wfetransforms.RescaleIntensity(),
            wfetransforms.ImageAug(shuffle_time=True),
            wfetransforms.ChipAsTarget(),  # make labels = chip for SSL
            wfetransforms.KAug(),  # input: T, C, H, W
            # wfetransforms.Cutout(),
            # wfetransforms.ItemNoFieldToZero(),
            wfetransforms.ItemToTensor(["chip", "labels", "field_ids"], torch.float32),
            # wfetransforms.ShiftLabels(),
            # wfetransforms.ItemNormalize(
            #     MEAN,
            #     STD,
            #     keys=["chip"],
            # ),
            wfetransforms.Permute(
                keys=["chip", "labels"], dims=[1, 0, 2, 3],
            ),  # (C, T, H, W)
        ],
    )

    val_transform = Compose(
        [
            wfetransforms.ItemBands([0, 1, 2, 3, 4, 5, 6, 7, 9, 10, 11]),
            wfetransforms.ChipAsTarget(),  # make labels = chip for SSL
            wfetransforms.KAug(),
            # wfetransforms.ItemBands([1, 2, 3, 4]), # T, C, H, W
            # wfetransforms.RescaleIntensity(),
            # wfetransforms.Cutout(),  # make hole to fill
            # wfetransforms.ItemNoFieldToZero(),
            wfetransforms.ItemToTensor(["chip", "labels", "field_ids"], torch.float32),
            # wfetransforms.ShiftLabels(),
            # wfetransforms.ItemNormalize(
            #     MEAN,
            #     STD,
            #     keys=["chip"],
            # ),
            wfetransforms.Permute(
                keys=["chip", "labels"], dims=[1, 0, 2, 3],
            ),  # (B, C, T, H, W)
        ],
    )

    # Instantiate it (we are using here the Embeddings data module, without labels)
    sdm = redatamodule.RadiantEarthDataModule(
        train_transform=train_transform,
        val_transform=val_transform,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        cache_path=args.cache_path,
        ssl = True,
    )

    run = args.run

    wandb_logger = WandbLogger(name=run, project=args.project, entity="wfe")

    encoder = WDSRnet3D(
        int(args.input_channels), int(args.features_start), 12, 6, 1, moco=True
    )

    model = Moco_v2(
        learning_rate=args.lr,
        base_encoder=encoder,
        num_negatives=args.batch_size * args.num_negatives_factor,
        use_mlp=True,
    )

    checkpoint_callback = ModelCheckpoint(
        monitor="train_loss",
        dirpath=args.checkpoint_dir,
        filename="ssl-wdsr-patch-32-{epoch:02d}-{train_loss:.2f}",
        save_top_k=1,
        mode="min",
    )

    trainer = pl.Trainer.from_argparse_args(
        args,
        accelerator="ddp",
        logger=wandb_logger,
        callbacks=[checkpoint_callback],
        plugins=[DDPPlugin(find_unused_parameters=False)],
        precision=args.precision,
        max_epochs=args.max_epochs,
    )

    trainer.fit(model, datamodule=sdm)
