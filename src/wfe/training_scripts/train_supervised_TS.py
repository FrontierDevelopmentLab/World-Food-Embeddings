import os

import numpy as np
import torch
import wfe.datamodules.transforms as wfetransforms
from pytorch_lightning import Trainer
from pytorch_lightning.callbacks import LearningRateMonitor
from pytorch_lightning.callbacks import ModelCheckpoint
from pytorch_lightning.loggers import WandbLogger
from torchvision.transforms import Compose
from wfe.callbacks.wandb_callbacks import LogImagePredictions
from wfe.datamodules.datasets.sentinel_datasets import S2_MEAN
from wfe.datamodules.datasets.sentinel_datasets import S2_STD
from wfe.datamodules.sentinel_datamodule import SentinelSupervisedDataModule
from wfe.models.modules.unet3d_encoder import UNet3DEncoder
from wfe.models.segmentation_model import SegmentationModel

os.environ['CUDA_VISIBLE_DEVICES'] = '4,5,6,7'

# Define some transforms

if __name__ == '__main__':
    transform = Compose(
        [
            wfetransforms.ItemBands([3, 2, 1]),
            wfetransforms.ComputeDaskToNumpy(['perc'], np.int16),
            wfetransforms.ItemRemoveEmptyRevisits(channels=[0, 1, 2]),
            wfetransforms.ItemBestRevisitsPerMonth(channels=[0, 1, 2]),
            wfetransforms.ComputeDaskToNumpy(['label', 'chip', 'mask'], np.int16),
            wfetransforms.SouthEnglandLabelsDigimapCropNoCrop(),
            wfetransforms.ItemToTensor(['chip', 'label'], torch.float32),
            wfetransforms.ItemNormalize(S2_MEAN[[3, 2, 1]], S2_STD[[3, 2, 1]]),
            wfetransforms.SupervisedTraining(),
        ],
    )

    # Instantiate the DataModule
    ssdm = SentinelSupervisedDataModule(
        zarr_root_dirs=[
            'gcs://wfe-main-eu-west4/data/south_england/s2_data/03_L1_South_England__2021-01-01__2021-05-30_nofilters',
        ],
        zarr_labels_root_dirs=[
            'gcs://wfe-main-eu-west4/data/south_england/labels/labels_se_digimap_2019_v2',
        ],
        csv_file='south_england.csv.gz',
        zarr_patch_size=1000,
        chip_size=224,
        overwrite_csv=True,
        rechunk=False,
        transforms=transform,
        split=(70, 20, 10),  # 70%, 30%, 10% splits
        batch_size=16,
        num_workers=30,
    )

    # Create CSV. This is a lightning standard, this will run only once
    ssdm.prepare_data()

    # Prepare the datasets. This is a lightning standard, this will run one time per GPU
    ssdm.setup()
    print(ssdm.batch_size)
    encoder = UNet3DEncoder(in_channels=3)
    model_supervised = SegmentationModel(in_channels=3)
    # train_dataloader = ssdm.train_dataloader()
    # batch = next(iter(train_dataloader))
    # model_supervised.training_step(batch,0)

    checkpoint_callback = ModelCheckpoint(
        dirpath='./checkpoints_fran', filename='{epoch}',
    )

checkpoint_callback = ModelCheckpoint(dirpath='./checkpoints_fran', filename='{epoch}')

wandb_logger = WandbLogger(name='Supervised Unet3d scheduler', project='UNET3D', entity='wfe')

trainer = Trainer(
    gpus=4,
    accelerator='ddp',
    checkpoint_callback=checkpoint_callback,
    callbacks=[LogImagePredictions(), LearningRateMonitor(logging_interval='step')],
    logger=wandb_logger,
    limit_train_batches=1.0,
    limit_val_batches=1.0,

)


trainer.fit(model_supervised, datamodule=ssdm)
