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

from wfe.datamodules import sentinel_datamodule
from wfe.models.modules.moco2_module import MocoV2
#from wfe.seco.models.moco2_module import MocoV2
import wfe.datamodules.transforms as wfetransforms 
from wfe.models.xblock.xblock import XBlockWFE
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

    BAND_IDX = [0,1,2,3,4,5,6,7,9,10,11]
    
    config = dict(
        in_channels=11,
        out_channels=8,
        bypass_channels=48,
        stem_channels=64,
        block_channels=[64, 64, 64, 64, 64],
        block_n_channels=32,
        pool=8,
        flatten=True,
    )

    encoder = XBlockWFE(**config)

    transform = Compose(
        [
            wfetransforms.ItemBands(BAND_IDX),
            wfetransforms.ComputeDaskToNumpy(['perc'], np.int16),
            wfetransforms.ItemRemoveEmptyRevisits(channels=[0, 1, 2]),
            wfetransforms.ItemSelectSeco(),
            wfetransforms.ItemDropKey(keylist=['mask','perc','timestamps','chip_start']),
            wfetransforms.ItemLoadSeco(),
        ],
    )


    # recommended call
    #  python -W ignore src/wfe/training_scripts/train_seco.py --data_dir '/raid/wfe/data/03_L1_South_England__2021-01-01__2021-05-30_nofilters'
    #          --base_encoder resnet18 --num_negatives=32 --replace_sampler_ddp True --batch_size=16 --num_workers=120
    BATCH_SIZE=64

    dm = sentinel_datamodule.SentinelDataModule (
                zarr_root_dirs = [
                     '/mnt/disks/south_england_full/s2_data/04_L1_South_England__2019-01-01__2021-05-30'
                ],
                csv_file="data.csv.gz",
                zarr_patch_size=1000,
                chip_size=64,
                overwrite_csv=True,
                rechunk=False,
                transforms=transform,
                split=(80,19,1), #70%, 30%, 10% splits
                batch_size= BATCH_SIZE,
                num_workers=40
    )

    model = MocoV2(
        base_encoder_fn=XBlockWFE,
        base_encoder_params=config,
        emb_dim=512, 
        num_negatives=BATCH_SIZE*2*4, 
        emb_spaces=3, 
        elapsed_times=None,
        learning_rate = 0.001,
        momentum=0.9,
        encoder_momentum=0.999,
        softmax_temperature=0.07,
        weight_decay=1e-4,
    )

    from datetime import datetime
    datestr = datetime.now().strftime("%Y-%m-%d_%H:%S")

    root = os.getcwd()
    
    checkpoint_callback = ModelCheckpoint(dirpath=os.path.join(root,'data'), filename='seco_lk_{epoch}')

    scheduler = MocoLRScheduler(initial_lr=0.001, schedule=[120,160], max_epochs=1000)

    print('checkpoint dirpath', checkpoint_callback.dirpath)

    model.use_ddp=False
    model.use_ddp2=False

    logger = TensorBoardLogger("logs/tensorboard", name="seco")
    
    
    trainer = Trainer(
        gpus = [0],
        logger=logger,
        num_sanity_val_steps=0,
        limit_train_batches=1.,
        limit_val_batches=1.,
        callbacks=[
            scheduler,
            checkpoint_callback
        ],
        max_epochs=10,
        #accelerator = 'ddp',
        profiler='simple',
        #plugins=DDPPlugin(find_unused_parameters=False),
    )
    
    trainer.fit(model, datamodule=dm)
