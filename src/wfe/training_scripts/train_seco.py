import os
import warnings
import numpy as np
from argparse import ArgumentParser

import torchvision

from pl_bolts.models.self_supervised.moco.callbacks import MocoLRScheduler
from pytorch_lightning import Trainer
from pytorch_lightning.callbacks import ModelCheckpoint
from pytorch_lightning.loggers import TensorBoardLogger
from pytorch_lightning.plugins import DDPPlugin
from pytorch_lightning.loggers import WandbLogger

#from wfe.datamodules import xsentinel_datamodule
from wfe.datamodules import sentinel_datamodule as xsentinel_datamodule
from wfe.models.modules.moco2_module import MocoV2
#from wfe.seco.models.moco2_module import MocoV2
import wfe.datamodules.transforms as wfetransforms 
from wfe.models.modules import seco_encoders

from torchvision.transforms import Compose
warnings.simplefilter('ignore', UserWarning)

import warnings
warnings.filterwarnings("ignore")

# ------------------ example cmd line -------------------------------
# python src/wfe/training_scripts/train_seco.py --data_dir /raid/wfe/data/04_L1_South_England__2019-01-01__2021-05-30/  
#                 --base_encoder seco_encoder_01 --chip_size 100 --sentinel_bands all --num_negatives=32 
#                 --replace_sampler_ddp True --batch_size=16 --num_workers=60 --emb_dim=1024 --max_epochs=1000 --emb_spaces=3
# -------------------------------------------------------------------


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
    parser.add_argument('--data_mode', type=str, choices=['moco', 'moco_tp', 'seco', 'tsem', 's2ts'], default='seco')
    parser.add_argument('--sentinel_bands', type=str, choices=['rgb', 'all'], default='rgb')
    parser.add_argument('--chip_size', type=int, default=224)
    parser.add_argument('--max_epochs', type=int, default=200)
    parser.add_argument('--transition_fc_dim', type=int, default=128)
    parser.add_argument('--schedule', type=int, nargs='*', default=[120, 160])
    parser.add_argument('--online_data_dir', type=str)
    parser.add_argument('--online_max_epochs', type=int, default=25)
    parser.add_argument('--online_val_every_n_epoch', type=int, default=25)
    parser.add_argument('--debug', action='store_true')
    args = parser.parse_args()

    if args.sentinel_bands == 'rgb':
        bands = [3,2,1] # rgb channels in order
    else:
        bands = [3,2,1,0,4,5,6,7,9,10,11] # put rgb first

    if args.base_encoder in dir(torchvision.models):
        assert args.chip_size == 224, "must use chip_size=224 for resnet or torchvision models"
        assert args.sentinel_bands == 'rgb', "can only use 'sentinel_bands=rgb' if using torchvision models"
        base_encoder_fn = getattr(torchvision.models, args.base_encoder)
    elif args.base_encoder == 'seco_encoder_01':
        base_encoder_fn = lambda num_classes: \
                            seco_encoders.Seco_Encoder_01(
                                n_channels=len(bands), 
                                chip_size=args.chip_size,
                                num_classes=num_classes,
                                transition_fc_dim = args.transition_fc_dim
                            )
    elif args.base_encoder == 'seco_encoder_xblock':
        base_encoder_fn = lambda num_classes: \
                            seco_encoders.Seco_Encoder_XBlockWFE(
                                n_channels=len(bands), 
                                chip_size=args.chip_size,
                                output_size=num_classes,
                                transition_fc_dim = args.transition_fc_dim
                            )

    else:
        raise ValueError(f'unrecognized base_encoder {args.base_encoder}')

    print ("args emb_dim", args.emb_dim)

    transform=Compose([
            wfetransforms.ItemBands(bands),
            wfetransforms.ComputeDaskToNumpy(['perc'], np.int32),
            wfetransforms.ItemTopNRevisitsWith20pctZerosAtMost(topn=3),
            wfetransforms.ItemDropKey(['timestamps', 'patch_id', 'chip_start', 'mask', 'perc']),
            wfetransforms.ComputeDaskToNumpy(['chip'], np.int16),
            wfetransforms.ItemSecoPrepareAllBands() 
        ])

    dm = xsentinel_datamodule.SentinelDataModule (
                zarr_root_dirs = [args.data_dir],
                csv_file="data.csv.gz",
                zarr_patch_size=1000,
                chip_size=args.chip_size,
                overwrite_csv=True,
                rechunk=False,
                transforms=transform,
                split=(80,19,1), #70%, 30%, 10% splits
                batch_size= args.batch_size,
                num_workers= args.num_workers
    )

    model = MocoV2(**vars(args), base_encoder_fn=base_encoder_fn)

    from datetime import datetime
    datestr = datetime.now().strftime("%Y-%m-%d_%H:%S")

    if args.debug:
        checkpoint_callback = None
    else:
        checkpoint_callback = ModelCheckpoint(
            dirpath='./seco_checkpoints', 
            filename=f'seco_{datestr}_encoder={args.base_encoder}_bands={args.sentinel_bands}_embdim={args.emb_dim}_chip_size={args.chip_size}__{{epoch}}'
        )

    scheduler = MocoLRScheduler(initial_lr=args.learning_rate, schedule=args.schedule, max_epochs=args.max_epochs)

    print('checkpoint dirpath', checkpoint_callback.dirpath)

    model.use_ddp=False
    model.use_ddp2=False

    wandb_logger = WandbLogger(
        name=f'seco_kenya_{datestr}_encoder={args.base_encoder}_embdim={args.emb_dim}', 
        project='seco', 
        entity="wfe",
        config = vars(args)
    )

    trainer = Trainer.from_argparse_args(
        args,
        gpus = [5,6,7],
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
