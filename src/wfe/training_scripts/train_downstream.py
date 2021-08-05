import os
from copy import deepcopy

import numpy as np
import torch
import wfe.datamodules.transforms as wfetransforms
from pytorch_lightning import Trainer
from pytorch_lightning.callbacks import ModelCheckpoint
from pytorch_lightning.loggers import WandbLogger
from torchvision.transforms import Compose
from wfe.datamodules.datasets.sentinel_datasets import S2_MEAN
from wfe.datamodules.datasets.sentinel_datasets import S2_STD
from wfe.datamodules.sentinel_datamodule import SentinelSupervisedDataModule
from wfe.models.moco2_timeseries import MocoV2
from wfe.models.segmentation_model import SegmentationModel
os.environ['CUDA_VISIBLE_DEVICES'] = '8,9,10,11,12,13,14,15'
#os.environ['CUDA_VISIBLE_DEVICES'] = '15'
# GET THE BACKBONE
# load encoder and fine tune the unet!
#ckpt_path = './checkpoints_unsupervised_3DUnet/epoch=1.ckpt'
ckpt_path = 'gs://wfe-main-eu-west4/checkpoints/unsupervised-3d-unet.ckpt'
model_pretrained = MocoV2.load_from_checkpoint(ckpt_path)
backbone = deepcopy(model_pretrained.encoder_q)
# load 3d unet with pretrained backbone
model_pretrained_backbone = SegmentationModel(in_channels=3, encoder=backbone)

# ADD IT TO THE FULL UNET

checkpoint_callback = ModelCheckpoint(
    dirpath='./checkpoints_downstream',
    filename='{epoch}',
)  # train supervised model with froozen unet


wandb_logger = WandbLogger(name='embeddings+DS Unet3d', project='UNET3D', entity='wfe')

trainer_downstream = Trainer(
    gpus=-1,
    accelerator='ddp',
    logger=wandb_logger,
    checkpoint_callback=checkpoint_callback,
    limit_train_batches=1.0,
    limit_val_batches=1.0,
    max_epochs=100,
)

# DATASET FOR DOWNSTREAM


# Define preprocess (to get numpy array)
preprocess = Compose(
    [
        wfetransforms.ItemBands([3, 2, 1]),
        wfetransforms.ComputeDaskToNumpy(['perc'], np.int16),
        wfetransforms.ItemRemoveEmptyRevisits(channels=[0, 1, 2]),
        wfetransforms.ItemBestRevisitsPerMonth(channels=[0, 1, 2]),
        wfetransforms.ComputeDaskToNumpy(['label', 'chip', 'mask'], np.int16),
        wfetransforms.ItemDropKey(['chip_start', 'patch_id']),
        # wfetransforms.SaveCompressed(['chip'], 'cache_jupyter')
    ],
)


transform_supervised = Compose(
    [
        wfetransforms.SouthEnglandLabelsDigimapCropNoCrop(),
        wfetransforms.ItemToTensor(['chip', 'label'], torch.float32),
        wfetransforms.ItemNormalize(S2_MEAN[[3, 2, 1]], S2_STD[[3, 2, 1]]),
        wfetransforms.SupervisedTraining(months=12),
    ],
)

# Instantiate the DataModule
ssdm = SentinelSupervisedDataModule(
    zarr_root_dirs=[
        'gcs://fdl2021-wfe-data-dev/datasets/04_L1_South_England__2019-01-01__2021-05-30',
    ],
    zarr_labels_root_dirs=['gcs://wfe-main-eu-west4/data/south_england/labels/labels_se_digimap_2019_v2'],
    csv_file='south_england.csv.gz',
    zarr_patch_size=1000,
    chip_size=224,
    overwrite_csv=True,
    rechunk=False,
    preprocess=preprocess,
    transforms=transform_supervised,
    cache_path='/mnt/cache/cache_supervised/',
    split=(80, 10, 10),  # 70%, 30%, 10% splits
    batch_size=4,
    num_workers=8,
)

# Create CSV. This is a lightning standard, this will run only once
ssdm.prepare_data()
# Prepare the datasets. This is a lightning standard, this will run one time per GPU
ssdm.setup()


# TRAIN DOWNSTREAM

trainer_downstream.fit(model_pretrained_backbone, datamodule=ssdm)
