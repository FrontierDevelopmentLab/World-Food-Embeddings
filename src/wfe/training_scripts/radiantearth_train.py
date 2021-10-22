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
from wfe.models.radiant_earth import xblockre, fields
import wfe.datamodules.radiant_earth_datamodule as redatamodule

warnings.filterwarnings("ignore")

if __name__ == '__main__':

    # load args definition from specified class
    parser = ArgumentParser()
    parser.add_argument('--remodel_class', type=str, default='RadiantEarth_XBlock_Segmenter')
    args,_ = parser.parse_known_args()

    # now all the args
    parser = ArgumentParser()
    parser = Trainer.add_argparse_args(parser)
    parser = eval(f"{args.remodel_class}.add_model_specific_args(parser)")
    parser = ArgumentParser(
        parents=[parser],
        conflict_handler='resolve',
        add_help=False,
    )
    parser.add_argument('--gpus', type=str, default="0")
    parser.add_argument('--cache_path', type=str, default = None)

    parser.add_argument('--remodel_class', type=str, default='RadiantEarth_XBlock_Segmenter')
    parser.add_argument('--selected_bands', type=str, default='B01,B02,B03,B04,B05,B06,B07,B08,B8A,B09,B11,B12')

    parser.add_argument('--other_args', type=str, default="{}")

    parser.add_argument('--max_epochs', type=int, default=200)
    parser.add_argument('--prefix_id', type=str, default=None)
    parser.add_argument('--batch_size', type=int, default=4)
    parser.add_argument('--num_workers', type=int, default=0)
    parser.add_argument('--source_model_checkpoint', type=str, default=None)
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
            retransforms.ItemSelectBands(selected_bands),
            #retransforms.ItemAugmentPerRevisit(output_range=(0,255))
        ],
    )

    rdm = redatamodule.RadiantEarthDataModule(
                cache_path=args.cache_path,
                generate_cache=False,
                transform = transform,
                batch_size = args.batch_size, 
                num_workers = args.num_workers,
        )


    datestr = datetime.now().strftime("%Y-%m-%d_%H:%S")
    model_basename = f"{args.remodel_class}_{datestr}_{args.prefix_id}"
    checkpoints_dir = f'./radiantearth_checkpoints'

    if args.source_model_checkpoint is not None:
        print ("----- transferring weights from checkpoint ---- all model params will be ignored ---- ")
        source_model = fields.load_model(model_args_path=None, model_path=args.source_model_checkpoint)
        model = fields.transfer_model(source_model, eval(args.remodel_class))
        del(source_model)
        with open(f"{checkpoints_dir}/{model_basename}_args.pkl", "wb") as f:
            pickle.dump([{}, dict(model.hparams)], f)

    else:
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
        gpus = [int(i) for i in args.gpus.split(",")],
        logger=wandb_logger,
        log_every_n_steps=1,
        callbacks=[
            checkpoint_callback
        ],
        max_epochs=args.max_epochs,
        accelerator = 'ddp'
    )

    print ("XXX trainer limit_train_batches", trainer.limit_train_batches)
    trainer.step_checkpoint_model_path = f"{checkpoints_dir}/{model_basename}.ckpt"
    trainer.fit(model, datamodule=rdm)
