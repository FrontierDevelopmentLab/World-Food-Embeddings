import os
import warnings
import numpy as np
from argparse import ArgumentParser
from datetime import datetime
import json
import pickle

import torch
import torchvision
from torchvision.transforms import Compose

from pytorch_lightning import Trainer
from pytorch_lightning.callbacks import ModelCheckpoint
from pytorch_lightning.plugins import DDPPlugin
from pytorch_lightning.loggers import WandbLogger

from wfe.models.modules import xblocktc
from wfe.datamodules import sentinel_datamodule 
from wfe.datamodules.datasets import sentinel_datasets 
import wfe.datamodules.transforms as wfetransforms 

warnings.filterwarnings("ignore")

# ------------------ example cmd line for cache creation -------------------------------
# python src/wfe/training_scripts/train_xblocktc.py 
#          --only_create_cache true 
#          --data_dir gcs://wfe-main-eu-west4/data/kenya/s2_data/01_L1_kenya__2019-01-01__2021-05-30_ 
#          --labels_dir gcs://wfe-main-eu-west4/data/kenya/labels/radiant_earth 
#          --cache_path /wfe/data/kenya
# -------------------------------------------------------------------


if __name__ == '__main__':

    parser = ArgumentParser()
    parser = Trainer.add_argparse_args(parser)
    parser = xblocktc.XBlock_TimestepClassifier.add_model_specific_args(parser)
    parser = ArgumentParser(
        parents=[parser],
        conflict_handler='resolve',
        add_help=False,
    )
    parser.add_argument('--gpus', type=int, default=1)
    parser.add_argument('--data_dir', type=str, default=None)
    parser.add_argument('--labels_dir', type=str, default=None)
    parser.add_argument('--only_create_cache', type=bool, default=False)
    parser.add_argument('--chip_size', type=int, default=100)
    parser.add_argument('--cache_path', type=str, default = None)
    parser.add_argument('--cache_jobs', type=int, default = 24)

    parser.add_argument('--xblockmodel_class', type=str, default='XBlock_TimestepClassifier')

    parser.add_argument('--other_args', type=str, default="{}")

    parser.add_argument('--max_epochs', type=int, default=200)
    parser.add_argument('--prefix_id', type=str, default=None)
    parser.add_argument('--batch_size', type=int, default=4)
    parser.add_argument('--num_workers', type=int, default=0)
    parser.add_argument('--cache_jobs', type=int, default = 24)
    parser.add_argument('--debug', action='store_true')
    args = parser.parse_args()

    assert args.cache_path is not None, "must specify 'cache_path'"


    if args.only_create_cache:
        assert args.data_dir is not None, "to create cache must set 'data_dir'"
        assert args.chip_size is not None, "to create cache must set 'chip_size'"

        print ("---------- creating cache ----------------")
        bands = [3,2,1,0,4,5,6,7,9,10,11]
        # Define preprocess (to get numpy array)
        cache_preprocess = Compose(
                [
                    wfetransforms.ItemBands(bands),
                    wfetransforms.ComputeDaskToNumpy(['perc'], np.int16),
                    wfetransforms.ItemRemoveEmptyRevisits(channels=range(len(bands))),
                    wfetransforms.ItemBestRevisitsPerMonth(channels=range(len(bands)), years=[2019, 2020]),
                    wfetransforms.ItemDropKey(["path", "mask"]),
                    wfetransforms.ComputeDaskToNumpy(['label', 'chip'], np.int16),
                    wfetransforms.ItemTimestampsToStr()
                ],
            )

        dm = sentinel_datamodule.SentinelDataModule(
            transforms= None,
            batch_size= 32,
            cache_path = args.cache_path,
            generate_cache = True,
            cache_chip_size = 100,
            cache_preprocess = cache_preprocess,
            cache_zero_filter = .99,
            cache_jobs = args.cache_jobs,
            zarr_root=args.data_dir,
            zarr_labels_root=args.labels_dir
        )
        dm.prepare_data()
        print ("---------- done! -----------")
        quit()
    

    if args.prefix_id is None:
        args.prefix_id = args.cache_path.replace("/","_")

    transform = Compose(
        [
            wfetransforms.ItemDropKey(['path']),
            wfetransforms.ItemNormalize(
                mean=sentinel_datasets.MEAN,
                std=sentinel_datasets.STD,
                keys=['chip'],
                normalize_class=wfetransforms.Normalize_numpy
            ),
            wfetransforms.ItemSetCloudyRevisitsToZero()
        ],
    )

    dm = sentinel_datamodule.SentinelDataModule(
        transforms  = transform,
        batch_size  = args.batch_size,
        num_workers = args.num_workers,
        cache_path  = args.cache_path,
        seed        = np.random.randint(10000)
    )


    datestr = datetime.now().strftime("%Y-%m-%d_%H:%S")
    model_basename = f"{args.xblockmodel_class}_{datestr}_{args.prefix_id}"
    checkpoints_dir = f'./xblock_checkpoints'

    model_init_str = f"xblocktc.{args.xblockmodel_class}(n_channels = 11, **json.loads(args.other_args),**vars(args))"
    model = eval(model_init_str)

    with open(f"{checkpoints_dir}/{model_basename}_args.pkl", "wb") as f:
        pickle.dump([json.loads(args.other_args), vars(args)], f)


    if args.debug:
        checkpoint_callback = None
    else:
        checkpoint_callback = ModelCheckpoint(
            dirpath=checkpoints_dir, 
            filename=f'{model_basename}__{{epoch}}'
        )

    model.use_ddp=False
    model.use_ddp2=False

    wandb_logger = WandbLogger(
        name=model_basename, 
        project='xblock_models', 
        entity="wfe",
        config = vars(args)
    )

    trainer = Trainer.from_argparse_args(
        args,
        gpus = [0,1],
        logger=wandb_logger,
        limit_train_batches=1.,
        log_every_n_steps=1,
        callbacks=[
            checkpoint_callback
        ],
        max_epochs=args.max_epochs,
        accelerator = 'ddp'
    )
    trainer.step_checkpoint_model_path = f"{checkpoints_dir}/{model_basename}.ckpt"
    trainer.fit(model, datamodule=dm)
