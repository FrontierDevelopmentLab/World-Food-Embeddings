import os
import warnings
import numpy as np
from argparse import ArgumentParser

from pl_bolts.models.self_supervised.moco.callbacks import MocoLRScheduler
from pytorch_lightning import Trainer
from pytorch_lightning.callbacks import ModelCheckpoint
from pytorch_lightning.loggers import TensorBoardLogger
from pytorch_lightning.plugins import DDPPlugin

from wfe.datamodules import sentinel_datamodule
from wfe.seco.models.moco2_module import MocoV2
import wfe.datamodules.transforms as wfetransforms 

from torchvision.transforms import Compose
warnings.simplefilter('ignore', UserWarning)

# test
####

# from models.ssl_online import SSLOnlineEvaluator


# def get_experiment_name(hparams):
#    data_name = os.path.basename(hparams.data_dir)
#   breakpoint()
#   name = f'{hparams.base_encoder}-{data_name}-{hparams.data_mode}-epochs={hparams.max_epochs}'
#    return name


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

    dm = sentinel_datamodule.SentinelDataModule (
                zarr_root_dirs = ['/raid/wfe/data/03_L1_South_England__2021-01-01__2021-05-30_nofilters'],
                csv_file="south_england.csv.gz",
                zarr_patch_size=1000,
                chip_size=224,
                overwrite_csv=True,
                rechunk=False,
                transforms=transform,
                split=(70,30,10), #70%, 30%, 10% splits
                batch_size=16,
                num_workers=120
    )

    model = MocoV2(**vars(args), emb_spaces=3)

    if args.debug:
        logger = None
        checkpoint_callback = None
    else:
        logger = TensorBoardLogger(
            save_dir=os.path.join(os.getcwd(), 'logs', 'pretrain'),
            #  name=get_experiment_name(args),
        )
        checkpoint_callback = ModelCheckpoint(dirpath='./checkpoints', filename='{epoch}')
    scheduler = MocoLRScheduler(initial_lr=args.learning_rate, schedule=args.schedule, max_epochs=args.max_epochs)

    # print('XX dirpath', checkpoint_callback.dirpath)

    # online_evaluator = SSLOnlineEvaluator(
    #    data_dir=args.online_data_dir,
    #    z_dim=model.mlp_dim,
    #    max_epochs=args.online_max_epochs,
    #    check_val_every_n_epoch=args.online_val_every_n_epoch
    # )
    model.use_ddp=False
    model.use_ddp2=False

    trainer = Trainer.from_argparse_args(
        args,
        gpus = [2,3,4,5],
        logger=logger,
        limit_train_batches=1.,
        checkpoint_callback=checkpoint_callback,
        callbacks=[
            scheduler,
            # online_evaluator
        ],
        max_epochs=args.max_epochs,
        weights_summary='full',
        accelerator = 'ddp'
#        plugins=[DDPPlugin(find_unused_parameters=False)],
    )
    trainer.fit(model, datamodule=dm)
