import warnings
from argparse import ArgumentParser
from datetime import datetime

import numpy as np
import torchvision
import wfe.datamodules.transforms as wfetransforms
from pl_bolts.models.self_supervised.moco.callbacks import MocoLRScheduler
from pytorch_lightning import Trainer
from pytorch_lightning.callbacks import ModelCheckpoint
from pytorch_lightning.loggers import WandbLogger
from torchvision.transforms import Compose
from wfe.datamodules import sentinel_datamodule
from wfe.models.modules import seco_encoders
from wfe.models.modules.moco2_module import MocoV2

warnings.simplefilter('ignore', UserWarning)

warnings.filterwarnings('ignore')

# ------------------ example cmd line -------------------------------
# python src/wfe/training_scripts/train_seco.py --data_dir /home/jsgot/data-mozambique/s2_data/01_L1_MZ-Tete-Gaza__2020-01-01__2021-05-30/ --base_encoder seco_encoder_01 --chip_size 100 --sentinel_bands all --num_negatives=32 --replace_sampler_ddp True --batch_size=16 --num_workers=60 --emb_dim=1024 --max_epochs=1000 --emb_spaces=3
# -------------------------------------------------------------------

#  python src/wfe/training_scripts/train_seco.py --data_dir /home/jsgot/data-mozambique/s2_data/01_L1_MZ-Tete-Gaza__2020-01-01__2021-05-30/ --base_encoder seco_encoder_01 --chip_size 100 --sentinel_bands all --num_negatives=32 --replace_sampler_ddp True --batch_size=16 --num_workers=60 --emb_dim=1024 --max_epochs=1000 --emb_spaces=3

if __name__ == '__main__':

    parser = ArgumentParser()
    parser = Trainer.add_argparse_args(parser)
    parser = MocoV2.add_model_specific_args(parser)
    parser = ArgumentParser(
        parents=[parser],
        conflict_handler='resolve',
        add_help=False,
    )
    parser.add_argument('--gpus', type=int, default=1)
    parser.add_argument('--data_dir', type=str)
    parser.add_argument('--base_encoder', type=str, default='resnet18')
    parser.add_argument(
        '--data_mode',
        type=str,
        choices=['moco', 'moco_tp', 'seco', 'tsem', 's2ts'],
        default='seco',
    )
    parser.add_argument(
        '--sentinel_bands', type=str, choices=['rgb', 'all'], default='rgb',
    )
    parser.add_argument('--chip_size', type=int, default=224)
    parser.add_argument('--max_epochs', type=int, default=200)
    parser.add_argument('--schedule', type=int, nargs='*', default=[120, 160])
    parser.add_argument('--online_data_dir', type=str)
    parser.add_argument('--online_max_epochs', type=int, default=25)
    parser.add_argument('--online_val_every_n_epoch', type=int, default=25)
    parser.add_argument('--debug', action='store_true')
    parser.add_argument('--gpus', type=int, default=1)
    args = parser.parse_args()

    if args.sentinel_bands == 'rgb':
        bands = [3, 2, 1]  # rgb channels in order
    else:
        bands = [3, 2, 1, 0, 4, 5, 6, 7, 9, 10, 11]  # put rgb first

    if args.base_encoder in dir(torchvision.models):
        assert (
            args.chip_size == 224
        ), 'must use chip_size=224 for resnet or torchvision models'
        assert (
            args.sentinel_bands == 'rgb'
        ), "can only use 'sentinel_bands=rgb' if using torchvision models"
        base_encoder_fn = getattr(torchvision.models, args.base_encoder)
    elif args.base_encoder == 'seco_encoder_01':

        def base_encoder_fn(num_classes):
            return seco_encoders.Seco_Encoder_01(
                n_channels=len(bands),
                chip_size=args.chip_size,
                num_classes=num_classes,
            )

    print('args emb_dim', args.emb_dim)

    transform = Compose(
        [
            wfetransforms.ItemBands(bands),
            wfetransforms.ComputeDaskToNumpy(['perc'], np.int32),
            wfetransforms.ItemTopNRevisitsWith20pctZerosAtMost(topn=3),
            wfetransforms.ItemDropKey(
                ['timestamps', 'patch_id', 'chip_start', 'mask', 'perc'],
            ),
            wfetransforms.ComputeDaskToNumpy(['chip'], np.int16),
            wfetransforms.ItemSecoPrepareAllBands(),
        ],
    )

    # recommended call
    #  python -W ignore src/wfe/training_scripts/train_seco.py --data_dir '/raid/wfe/data/03_L1_South_England__2021-01-01__2021-05-30_nofilters' --base_encoder resnet18 --num_negatives=32 --replace_sampler_ddp True --batch_size=16 --num_workers=12 --gpus 1

    dm = sentinel_datamodule.SentinelDataModule(
        zarr_root_dirs=[args.data_dir],
        csv_file='data.csv.gz',
        zarr_patch_size=1000,
        chip_size=args.chip_size,
        overwrite_csv=True,
        rechunk=False,
        transforms=transform,
        split=(80, 19, 1),  # 70%, 30%, 10% splits
        batch_size=args.batch_size,
        num_workers=args.num_workers,
    )

    model = MocoV2(**vars(args), base_encoder_fn=base_encoder_fn)

    datestr = datetime.now().strftime('%Y-%m-%d_%H:%S')

    if args.debug:
        checkpoint_callback = None
    else:
        checkpoint_callback = ModelCheckpoint(
            dirpath='./seco_checkpoints',
            filename=f'seco_{datestr}_encoder={args.base_encoder}_bands={args.sentinel_bands}_embdim={args.emb_dim}_chip_size={args.chip_size}__{{epoch}}',
        )

    scheduler = MocoLRScheduler(
        initial_lr=args.learning_rate,
        schedule=args.schedule,
        max_epochs=args.max_epochs,
    )

    model.use_ddp = False
    model.use_ddp2 = False

    wandb_logger = WandbLogger(
        name=f'seco-mozambique_{datestr}_encoder={args.base_encoder}_bands={args.sentinel_bands}_embdim={args.emb_dim}_chip_size={args.chip_size}',
        project='seco',
        entity='wfe',
    )

    trainer = Trainer.from_argparse_args(
        args,
        gpus=args.gpus,  # ,5,6,7],
        logger=wandb_logger,
        limit_train_batches=1.0,
        callbacks=[
            scheduler,
            checkpoint_callback,
        ],
        max_epochs=args.max_epochs,
        weights_summary='full',
        accelerator='ddp',
    )
    trainer.fit(model, datamodule=dm)
