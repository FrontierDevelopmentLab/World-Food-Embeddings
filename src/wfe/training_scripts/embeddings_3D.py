import os

import numpy as np
import torch
import wfe.datamodules.transforms as wfetransforms
from pytorch_lightning import Trainer
from pytorch_lightning.callbacks import ModelCheckpoint
from pytorch_lightning.loggers import WandbLogger
from torchvision.transforms import Compose
from wfe.datamodules.sentinel_datamodule import SentinelDataModule
from wfe.models.moco2_timeseries import MocoV2
from wfe.models.modules.unet3d_encoder import UNet3DEncoder


# Define some transforms

if __name__ == '__main__':
    os.environ['CUDA_VISIBLE_DEVICES'] = '1,2,3,4,5,6'
    transform = Compose([
        wfetransforms.ItemBands([3, 2, 1]),
        wfetransforms.ComputeDaskToNumpy(['perc'], np.int16),
        wfetransforms.ItemRemoveEmptyRevisits(channels=[0, 1, 2]),
        wfetransforms.ItemBestRevisitsPerMonth(channels=[0, 1, 2]),
        wfetransforms.ComputeDaskToNumpy(['chip'], np.int16),
        wfetransforms.ItemToTensor(['chip'], dtype=torch.float32),
        wfetransforms.TimeSeriesTransform1(),

    ])

    # Instantiate it (we are using here the Embeddings data module, without labels)
    sdm = SentinelDataModule(
        zarr_root_dirs=[
            'gcs://wfe-main-eu-west4/data/south_england/s2_data/03_L1_South_England__2021-01-01__2021-05-30_nofilters',
        ],
        csv_file='south_england_embs.csv.gz',  # csv generate to store path|chip_slices
        zarr_patch_size=1000,  # original zarr dataset patch size
        chip_size=224,  # chip size to extract
        overwrite_csv=True,  # If we want to overwrite the csv
        rechunk=False,  # Not working right now, but it'll rechunk the dataset
        transforms=transform,
        split=(70, 20, 10),  # 70%, 30%, 10% splits
        batch_size=8, num_workers=30,  # this is the batch size that counts.
    )

    # Create CSV. This is a lightning standard, this will run only once
    sdm.prepare_data()
    # Prepare the datasets. This is a lightning standard, this will run one time per GPU
    sdm.setup()

    encoder = UNet3DEncoder(in_channels=3)
    model = MocoV2(
        base_encoder=encoder,
        encoder_output_dim=512,
        emb_dim=128,
        num_workers=30,
        num_negatives=48,
        encoder_momentum=0.999,
        softmax_temperature=0.07,
        learning_rate=0.03,
        momentum=0.9,
        weight_decay=1e-4,
        batch_size=8,
        emb_spaces=1,
    )

    wandb_logger = WandbLogger(name='Unsupervised Unet3d embeddings', project='UNET3D', entity='wfe')
    checkpoint_callback = ModelCheckpoint(dirpath='./checkpoints_unsupervised_3DUnet', filename='{epoch}')
    trainer = Trainer(
        gpus=[0, 1, 2, 3, 4, 5],
        accelerator='ddp',
        checkpoint_callback=checkpoint_callback,
        limit_train_batches=1.0,
        logger=wandb_logger,
        max_epochs=200,
    )

    trainer.fit(model, datamodule=sdm)
