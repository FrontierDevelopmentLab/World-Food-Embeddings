import os
from copy import deepcopy

import numpy as np
import torch
import wfe.datamodules.transforms as wfetransforms
from torchvision.transforms import Compose
from tqdm import tqdm
from wfe.datamodules.datasets.sentinel_datasets import S2_MEAN
from wfe.datamodules.datasets.sentinel_datasets import S2_STD
from wfe.datamodules.sentinel_datamodule import SentinelDataModule
from wfe.models.moco2_timeseries import MocoV2

os.environ['CUDA_VISIBLE_DEVICES'] = '0'

ckpt_path = 'gs://wfe-main-eu-west4/checkpoints/unsupervised-3d-unet.ckpt'
model_pretrained = MocoV2.load_from_checkpoint(ckpt_path)
backbone = deepcopy(model_pretrained.encoder_q)
# load 3d unet with pretrained backbone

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
        wfetransforms.ItemToTensor(['chip', 'label'], torch.float32),
        wfetransforms.ItemNormalize(S2_MEAN[[3, 2, 1]], S2_STD[[3, 2, 1]]),
        wfetransforms.SliceMonths(months=24),  # we need two years, then will be split into q and k
        wfetransforms.Permute(keys=['chip'], dims=[1, 0, 2, 3]),  # (B, C, T, H, W)
        wfetransforms.TimeSeriesQueryAndKey(months=12),
        wfetransforms.ItemDropKey(['timestamps']),
    ],
)

# Instantiate the DataModule
ssdm = SentinelDataModule(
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

    split=(80, 10, 10),  # 70%, 30%, 10% splits
    batch_size=2,  # this is the batch size that counts
    num_workers=10,
    cache_path='/mnt/cache/cache_supervised/',
)

# Create CSV. This is a lightning standard, this will run only once
ssdm.prepare_data()
# Prepare the datasets. This is a lightning standard, this will run one time per GPU
ssdm.setup()

# TRAIN DOWNSTREAM

train_dataloader = ssdm.train_dataloader()
#batch = next(iter(train_dataloader))


embeddings = []
labels_distributions = []
with torch.no_grad():
    for i in tqdm(range(900)):
        batch = next(iter(train_dataloader))
        emb = backbone(batch[0])
        embeddings.append(emb.detach().numpy())
        for j in range(2):
            label = batch[1][j]
            label_distribution = {k: v/np.product(label.shape) for k, v in zip(*np.unique(label, return_counts=True))}
            labels_distributions.append(label_distribution)


np.save('embeddings.npy', embeddings)
np.save('labels_distributions.npy', labels_distributions)
