import os
import warnings
from argparse import ArgumentParser

import torch
from models.moco2_module import MocoV2
from pl_bolts.models.self_supervised.moco.callbacks import MocoLRScheduler
from pytorch_lightning import Trainer
from pytorch_lightning.callbacks import ModelCheckpoint
from pytorch_lightning.loggers import TensorBoardLogger
from pytorch_lightning.plugins.ddp_plugin import DDPPlugin
from torch.utils.data import DataLoader
from torchvision.transforms import Compose
from wfe.datamodules.datasets.ts_dataset import S2_MEAN
from wfe.datamodules.datasets.ts_dataset import S2_STD
from wfe.datamodules.datasets.ts_dataset import SentinelTimeSeriesDataset
from wfe.datamodules.datasets.utils import PadCollate
from wfe.datamodules.transforms import item_to_int16
from wfe.datamodules.transforms import ItemBands
from wfe.datamodules.transforms import ItemRandomChip
from wfe.datamodules.transforms import ItemRandomRevisits
from wfe.datamodules.transforms import ItemRemoveZeroRevisits
from wfe.datamodules.transforms import ItemSecoPrepared
from wfe.datamodules.transforms import ItemTopNRevisits
from wfe.datamodules.transforms import ItemToTensor
warnings.simplefilter('ignore', UserWarning)

# test
####

# from models.ssl_online import SSLOnlineEvaluator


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

    ds = SentinelTimeSeriesDataset(
        args.data_dir,
        transform=Compose([
            ItemRandomChip(100),
            ItemRandomRevisits(10),
            ItemBands([3, 2, 1]),
            item_to_int16,
            ItemRemoveZeroRevisits(channels=[0, 1, 2]),
            ItemTopNRevisits(3, channels=[0, 1, 2]),
            ItemToTensor(dtype=torch.float32),
            ItemSecoPrepared(mean=S2_MEAN[[1, 2, 3]], std=S2_STD[[1, 2, 3]]),
        ]),
    )
    datamodule = DataLoader(ds, batch_size=8, num_workers=16, collate_fn=PadCollate(dim=1), pin_memory=True)

    model = MocoV2(**vars(args), emb_spaces=datamodule.num_keys)

    if args.debug:
        logger = False
        checkpoint_callback = False
    else:
        logger = TensorBoardLogger(
            save_dir=os.path.join(os.getcwd(), 'logs', 'pretrain'),
            # name=get_experiment_name(args),
        )
        checkpoint_callback = ModelCheckpoint(filename='{epoch}')
    scheduler = MocoLRScheduler(initial_lr=args.learning_rate, schedule=args.schedule, max_epochs=args.max_epochs)
    # online_evaluator = SSLOnlineEvaluator(
    #    data_dir=args.online_data_dir,
    #    z_dim=model.mlp_dim,
    #    max_epochs=args.online_max_epochs,
    #    check_val_every_n_epoch=args.online_val_every_n_epoch
    # )

    trainer = Trainer.from_argparse_args(
        args,
        logger=logger,
        checkpoint_callback=checkpoint_callback,
        callbacks=[
            scheduler,
            # online_evaluator
        ],
        max_epochs=args.max_epochs,
        weights_summary='full',
        plugins=[DDPPlugin(find_unused_parameters=False)],
    )
    trainer.fit(model, datamodule=datamodule)
