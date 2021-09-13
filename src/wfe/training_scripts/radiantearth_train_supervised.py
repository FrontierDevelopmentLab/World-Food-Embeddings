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

from wfe.datamodules import radiant_earth_transforms  as retransforms
from wfe.models.radiant_earth import xblockre, unetre, fieldclassifier
import wfe.datamodules.radiant_earth_datamodule as redatamodule

warnings.filterwarnings("ignore")

# ------------------ example cmd line for cache creation -------------------------------
# python src/wfe/training_scripts/train_xblocktc.py 
#          --only_create_cache true 
#          --data_dir gcs://wfe-main-eu-west4/data/kenya/s2_data/01_L1_kenya__2019-01-01__2021-05-30_ 
#          --labels_dir gcs://wfe-main-eu-west4/data/kenya/labels/radiant_earth 
#          --cache_path /wfe/data/kenya
# -------------------------------------------------------------------

#os.environ['CUDA_VISIBLE_DEVICES']='2,3,4,5'

if __name__ == '__main__':

    parser = ArgumentParser()
    parser = Trainer.add_argparse_args(parser)
    #parser = xblockre.RadiantEarth_XBlock_Base.add_model_specific_args(parser)
    parser = fieldclassifier.CNNFieldClassifier.add_model_specific_args(parser)
    parser = ArgumentParser(
        parents=[parser],
        conflict_handler='resolve',
        add_help=False,
    )
    parser.add_argument('--gpus', type=int, default=1)
    parser.add_argument('--cache_path', type=str, default = None)

    parser.add_argument('--remodel_class', type=str, default='xblockre.RadiantEarth_XBlock_Segmenter')
    parser.add_argument('--selected_bands', type=str, default='B01,B02,B03,B04')

    parser.add_argument('--other_args', type=str, default="{}")

    parser.add_argument('--max_epochs', type=int, default=200)
    parser.add_argument('--prefix_id', type=str, default=None)
    parser.add_argument('--batch_size', type=int, default=4)
    parser.add_argument('--num_workers', type=int, default=0)
    parser.add_argument('--debug', action='store_true')
    args = parser.parse_args()

    assert args.cache_path is not None, "must specify 'cache_path'"

    if args.prefix_id is None:
        args.prefix_id = args.cache_path.replace("/","_")

    selected_bands = args.selected_bands.split(",")
    print ("selected bands", selected_bands)
    transform = Compose(
        [
            retransforms.ItemFixTypes(),
            retransforms.ItemNormalizeChannels0to1(),
            retransforms.ItemSelectBands(selected_bands)
#            retransforms.ItemSetNoFieldToZero(),
#            retransforms.ItemRevisitsMedian()
        ],
    )

    rdm = redatamodule.RadientEarthDataModule(
                cache_path=args.cache_path,
                generate_cache=False,
                transform = transform,
                batch_size = args.batch_size, 
                num_workers = args.num_workers,
        )


    datestr = datetime.now().strftime("%Y-%m-%d_%H:%S")
    model_basename = f"{args.remodel_class}_{datestr}_{args.prefix_id}"
    checkpoints_dir = f'./radiantearth_checkpoints'

    model_init_str = f"{args.remodel_class}(**json.loads(args.other_args),**vars(args))"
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
        project='radiant_earth_models', 
        entity="wfe",
        config = vars(args)
    )

    trainer = Trainer.from_argparse_args(
        args,
        gpus = [2,7],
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
    trainer.fit(model, datamodule=rdm)
