import os
import warnings
import numpy as np
from argparse import ArgumentParser

from pl_bolts.models.self_supervised.moco.callbacks import MocoLRScheduler
from pytorch_lightning import Trainer
from pytorch_lightning.callbacks import ModelCheckpoint
from pytorch_lightning.loggers import TensorBoardLogger
from pytorch_lightning.plugins import DDPPlugin
from pytorch_lightning.loggers import WandbLogger

from wfe.datamodules import sentinel_datamodule
from wfe.models.modules.moco2_module import MocoV2
#from wfe.seco.models.moco2_module import MocoV2
import wfe.datamodules.transforms as wfetransforms 

from torchvision.transforms import Compose
warnings.simplefilter('ignore', UserWarning)

import warnings
warnings.filterwarnings("ignore")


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
    parser.add_argument('--data_mode', type=str, choices=['moco', 'moco_tp', 'seco', 'tsem', 's2ts'], default='seco')
    parser.add_argument('--max_epochs', type=int, default=200)
    parser.add_argument('--schedule', type=int, nargs='*', default=[120, 160])
    parser.add_argument('--online_data_dir', type=str)
    parser.add_argument('--online_max_epochs', type=int, default=25)
    parser.add_argument('--online_val_every_n_epoch', type=int, default=25)
    parser.add_argument('--debug', action='store_true')
    args = parser.parse_args()

    transform=Compose([
            wfetransforms.ItemBands([3, 2, 1]),
            wfetransforms.ComputeDaskToNumpy(['perc'], np.int16),
            wfetransforms.ItemRemoveEmptyRevisits(channels=[0, 1, 2]),
            wfetransforms.ItemTopNRevisitsNoZeros(3, channels=[0, 1, 2]),
            wfetransforms.ItemDropKey(['timestamps', 'patch_id', 'chip_start', 'mask', 'perc']),
            wfetransforms.ComputeDaskToNumpy(['chip'], np.int16),
            wfetransforms.ItemSecoPrepared_norm() 
        ])

    # recommended call
    #  python -W ignore src/wfe/training_scripts/train_seco.py --data_dir '/raid/wfe/data/03_L1_South_England__2021-01-01__2021-05-30_nofilters'
    #          --base_encoder resnet18 --num_negatives=32 --replace_sampler_ddp True --batch_size=16 --num_workers=120

    dm = sentinel_datamodule.SentinelDataModule (
                zarr_root_dirs = ['/raid/wfe/data/03_L1_South_England__2021-01-01__2021-05-30_nofilters'],
                csv_file="south_england.csv.gz",
                zarr_patch_size=1000,
                chip_size=224,
                overwrite_csv=True,
                rechunk=False,
                transforms=transform,
                split=(100,0,0), #70%, 30%, 10% splits
                batch_size= args.batch_size,
                num_workers= args.num_workers
    )

    model = MocoV2(**vars(args), emb_spaces=3)

    #print ("XX", model.encoder_q)
    #alkdsjkl
    if args.debug:
        checkpoint_callback = None
    else:
        checkpoint_callback = ModelCheckpoint(dirpath='./seco_checkpoints', filename='{epoch}')

    scheduler = MocoLRScheduler(initial_lr=args.learning_rate, schedule=args.schedule, max_epochs=args.max_epochs)

    print('XX checkpoint dirpath', checkpoint_callback.dirpath)

    model.use_ddp=False
    model.use_ddp2=False

    from datetime import datetime
    datestr = datetime.now().strftime("%Y-%m-%d_%H:%S")

    wandb_logger = WandbLogger(name=f'seco_{datestr}', project='seco')

    trainer = Trainer.from_argparse_args(
        args,
        gpus = [2,3],
        logger=wandb_logger,
        limit_train_batches=1.,
        callbacks=[
            scheduler,
            checkpoint_callback
        ],
        max_epochs=args.max_epochs,
        weights_summary='full',
        accelerator = 'ddp'
    )
    trainer.fit(model, datamodule=dm)
