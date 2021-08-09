from torchvision.transforms import Compose
import numpy as np
import torch
import torchsummary
from torch import Tensor, nn

from pytorch_lightning.callbacks import ModelCheckpoint
from pytorch_lightning.loggers import WandbLogger
from pytorch_lightning import Trainer

import wfe.datamodules.transforms as wfetransforms 
from wfe.datamodules import xsentinel_datamodule 
from wfe.models.modules.moco2_module import MocoV2
from wfe.models.modules import seco_encoders
from wfe.models.unet import unet_model, unet_model_pl, unet_parts

import matplotlib.pyplot as plt

from argparse import ArgumentParser
import warnings
warnings.filterwarnings("ignore")

# -------------------- example cmd line ---------------------------------------
#  python src/wfe/training_scripts/train_secoencoder_01_unet.py 
#            --pretrained_seco /raid/wfe/models/seco_on_south_england_2021-08-03_00:02_encoder=seco_encoder_01_bands=all_embdim=1024_chip_size=100__epoch=42.ckpt 
#            --data_dir /raid/wfe/data/04_L1_South_England__2019-01-01__2021-05-30/ 
#            --labels_dir /raid/wfe/data/labels_se_digimap_2019_v2 
#            --chip_size 100 --batch_size=16 --num_workers=80 --max_epochs=100 --replace_sampler_ddp True --pretrained_seco_freeze False
# -----------------------------------------------------------------------------


if __name__ == '__main__':

    parser = ArgumentParser()
    parser = Trainer.add_argparse_args(parser)

    parser = ArgumentParser(
        conflict_handler='resolve',
        parents=[parser],
        add_help=False,
    )
    parser.add_argument('--data_dir', type=str)
    parser.add_argument('--labels_dir', type=str)
    parser.add_argument('--chip_size', type=int, default=100)
    parser.add_argument('--max_epochs', type=int, default=200)
    parser.add_argument('--num_workers', type=int, default=0)
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--pretrained_seco', type=str, default='')
    parser.add_argument('--pretrained_seco_embsize', type=int, default=1024)
    parser.add_argument('--pretrained_seco_freeze', type=str, default=True, choices=['False', 'True'])
    parser.add_argument('--max_train_size', type=int, default=None)
    parser.add_argument('--max_val_size', type=int, default=None)
    args = parser.parse_args()    
    print ("-- pretrained_seco_freeze", args.pretrained_seco_freeze)
    print ("-- max_train_size", args.max_train_size)
    print ("-- max_val_size", args.max_val_size)
    bands = [3,2,1,0,4,5,6,7,9,10,11] # put rgb first

    transform=Compose([
            wfetransforms.ItemBands(bands),
            wfetransforms.ComputeDaskToNumpy(['perc'], np.int32),
            wfetransforms.ItemTopNRevisitsWith20pctZerosAtMost(topn=1),
            #wfetransforms.ItemDropKey(['timestamps', 'patch_id', 'chip_start', 'mask', 'perc']),
            wfetransforms.ItemDropKey(['timestamps', 'mask', 'perc']),
            wfetransforms.SouthEnglandLabelsDigimapCropNoCrop(),
            wfetransforms.ComputeDaskToNumpy(['chip', 'label'], np.int16),
            wfetransforms.ItemNormalizeAllbands() 
        ])

    dm = xsentinel_datamodule.SentinelSupervisedDataModule (
                zarr_root_dirs = [args.data_dir],
                zarr_labels_root_dirs = [args.labels_dir],
                csv_file="data.csv.gz",
                zarr_patch_size=1000,
                chip_size=args.chip_size,
                overwrite_csv=True,
                rechunk=False,
                transforms=transform,
                split=(80,19,1), #70%, 30%, 10% splits
                batch_size= args.batch_size,
                num_workers= args.num_workers,
                max_val_size = args.max_val_size,
                max_train_size = args.max_train_size,
    )

    unet = seco_encoders.UNet_With_SecoEncoder_01(chip_size=args.chip_size, n_channels=11, n_classes=2, image_key='chip', mask_key='label')

    # load pretrained model if specified
    if args.pretrained_seco!='':
        print ("loading pretrained seco")
        if args.pretrained_seco_freeze=='True':
            print ("freezing pretrained seco parameters")

        base_encoder_fn = lambda num_classes: seco_encoders.Seco_Encoder_01(n_channels=11, 
                                                                            chip_size=args.chip_size,
                                                                            num_classes=args.pretrained_seco_embsize)

        encoder_q = MocoV2.load_from_checkpoint(args.pretrained_seco, base_encoder_fn=base_encoder_fn).encoder_q

        for uparams, eparams in zip (unet.encoder.parameters(), encoder_q.parameters()):
            if (uparams.shape==eparams.shape):
                uparams.data.copy_(eparams.data)
                if args.pretrained_seco_freeze == 'True':
                        uparams.requires_grad = False            


    model = unet_model_pl.UNetLightning(backbone = unet)

    from datetime import datetime
    datestr = datetime.now().strftime("%Y-%m-%d_%H:%S")

    checkpoint_callback = ModelCheckpoint(dirpath='./unetseco_checkpoints', filename=f'unetseco_{datestr}_chip_size={args.chip_size}__{{epoch}}')

    print('checkpoint dirpath', checkpoint_callback.dirpath)

    model.use_ddp=False
    model.use_ddp2=False

    wandb_logger = WandbLogger(name=f'unetseco_{datestr}_chip_size={args.chip_size}', 
                               project='seco', entity="wfe",
                               config = vars(args))
    image_logger = unet_model_pl.LogImagePredictions(image_key='chip', mask_key='label')

    trainer = Trainer.from_argparse_args(
        args,
        gpus = [6], #[4,5,6,7], #,5,6,7],
        logger=wandb_logger,
        limit_train_batches=1.,
        callbacks=[
            checkpoint_callback,
            image_logger,
        ],
        max_epochs=args.max_epochs,
        accelerator = 'ddp',
        profiler='simple'

    )
    trainer.fit(model, datamodule=dm)