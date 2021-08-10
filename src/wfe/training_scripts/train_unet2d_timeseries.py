import os
from argparse import ArgumentParser

import pytorch_lightning as pl
import torch
import wfe.datamodules.transforms as wfetransforms
from pytorch_lightning.callbacks import LearningRateMonitor
from pytorch_lightning.callbacks import ModelCheckpoint
from pytorch_lightning.loggers import WandbLogger
from pytorch_lightning.plugins import DDPPlugin
from torchvision.transforms import Compose
from wfe.callbacks.wandb_callbacks import LogImagePredictions
from wfe.datamodules.sentinel_datamodule import SentinelDataModule
from wfe.models.modules.moco2_module import Moco_v2
from wfe.models.sem_segmentation_2d import SemSegment
from wfe.models.wdsrnet3D_model import WDSRnet3D


class WDSRnetEncoder(torch.nn.Module):
    def __init__(self, wdsr_model):
        super().__init__()
        self.wdsr_model = wdsr_model

    def forward(self, x):
        mean_x = torch.mean(x, 2)
        m = self.wdsr_model.main_path(x)
        m = self.wdsr_model.reduction(m)

        m = self.wdsr_model.upscale_conv(m)

        y = self.wdsr_model.residual_path(mean_x)
        m = m.squeeze(2)
        m = self.wdsr_model.pixel_shuffle_main(m)
        y = self.wdsr_model.pixel_shuffle_res(y)
        output = y + m
        return output


if __name__ == '__main__':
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
    parser = SemSegment.add_model_specific_args(parser)

    parser = SentinelDataModule.add_argparse_args(parser)

    parser.add_argument('--run', default=None, type=str)
    parser.add_argument('--project', default='default', type=str)
    parser.add_argument('--visible_gpus', type=str, default=None)
    parser.add_argument('--checkpoint_dir', default='checkpoints', type=str)
    parser.add_argument('--input_channels', default=3, type=int)
    parser.add_argument('--premodel_ckpt', default=None, type=str)

    seg_encoder = None
    args = parser.parse_args()
    if args.premodel_ckpt:
        encoder = WDSRnet3D(
            in_channels=11,
            num_filters=64,
            num_res_blocks=8,
            res_block_expansion=6,
            scale=1,
            timestamps=11,
            avg_pooling=1024,
            fc_output=128,
        )
        state = torch.load(args.premodel_ckpt)['state_dict']
        premodel = Moco_v2(base_encoder=encoder, num_negatives=40, use_mlp=True)
        premodel.load_state_dict(state)

        seg_encoder = WDSRnetEncoder(premodel.encoder_q)
        input_channels = 1
    # model
    model = SemSegment(num_classes=1, pre_model=seg_encoder, **args.__dict__)

    print(args)

    os.environ['CUDA_VISIBLE_DEVICES'] = args.visible_gpus
    # Data ###################################################

    # Define some transforms
    transform = Compose(
        [
            # wfetransforms.ItemRandomChip(args.chip_size),
            wfetransforms.SouthEnglandLabelsDigimapCropNoCrop(),  # does to touch the chip
            wfetransforms.ItemToTensor(['chip', 'label'], torch.float32),
            wfetransforms.ItemNormalize(
                mean=[
                    780.0,
                    988.0,
                    1163.0,
                    1456.0,
                    1040.0,
                    1889.0,
                    2253.0,
                    2179.0,
                    771.0,
                    1332.0,
                    745.0,
                ],
                std=[
                    730.0,
                    637.0,
                    648.0,
                    613.0,
                    649.0,
                    834.0,
                    1029.0,
                    1315.0,
                    473.0,
                    751.0,
                    577.0,
                ],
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

    # Instantiate it (we are using here the Embeddings data module, without labels)
    sdm = SentinelDataModule(
        transforms=transform,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        cache_path=args.cache_path,
    )

    # Train ##################################################

    run = args.run

    wandb_logger = WandbLogger(name=run, project=args.project, entity='wfe')

    checkpoint_callback = ModelCheckpoint(
        dirpath=args.checkpoint_dir, filename='{epoch}',
    )

    trainer = pl.Trainer.from_argparse_args(
        args,
        accelerator='ddp',
        logger=wandb_logger,
        callbacks=[
            checkpoint_callback,
            LogImagePredictions(),
            LearningRateMonitor(logging_interval='step'),
        ],
        plugins=[DDPPlugin(find_unused_parameters=False)],
        precision=args.precision,
        limit_train_batches=args.limit_train_batches,
        max_epochs=args.max_epochs,
    )

    trainer.fit(model, datamodule=sdm)
