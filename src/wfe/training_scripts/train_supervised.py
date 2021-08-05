import os
import warnings

import numpy as np
import torch
import wfe.datamodules.transforms as wfetransforms
from pytorch_lightning import Trainer
from pytorch_lightning.callbacks import ModelCheckpoint
from pytorch_lightning.loggers import TensorBoardLogger
from torchvision.transforms import Compose
from wfe.datamodules import sentinel_datamodule
from wfe.datamodules.datasets.sentinel_datasets import S2_MEAN
from wfe.datamodules.datasets.sentinel_datasets import S2_STD
from wfe.models import supervised_seg_lightning
from wfe.models.xblock.xblock import XBlockWFE
warnings.simplefilter('ignore', UserWarning)

warnings.filterwarnings('ignore')

GROUPS = {
    0: [],  # nodata
    1: [1],  # deciduous_forest
    2: [2],  # coniferous_forest
    3: [3],  # arable and horticulture
    4: [4],  # improved grassland
    5: [5, 6, 7],  # grassland
    6: [8, 11, 19],  # fen, bog saltmarsh
    7: [9, 10],  # shrub and heath
    8: [12, 15, 16, 17, 18],  # rock
    9: [13, 14],  # water
    10: [20],  # urban
    11: [21],  # suburban
}

GROUPS_CMAP = {
    0: [0, 0, 0],  # nodata
    1: [32, 218, 91],  # deciduous_forest
    2: [45, 119, 69],  # coniferous_forest
    3: [197, 133, 62],  # arable and horticulture
    4: [230, 229, 21],  # improved grassland
    5: [158, 197, 62],  # grassland
    6: [42, 192, 222],  # fen, bog saltmarsh
    7: [56, 179, 151],  # shrub and heath
    8: [124, 124, 124],  # rock
    9: [30, 50, 212],  # water
    10: [230, 20, 189],  # urban
    11: [230, 20, 111],  # suburban

}

GROUPS_NAMES = {
    0: 'no_data',
    1: 'deciduous_forest',
    2: 'coniferous_forest',
    3: 'arable_horticulture',
    4: 'improved_grassland',
    5: 'grassland',
    6: 'fen/bog/saltmarsh',
    7: 'shrub/heath',
    8: 'rock',
    9: 'water',
    10: 'urban',
    11: 'suburban',
}

BAND_IDX = [0, 1, 2, 3, 4, 5, 6, 7, 9, 10, 11]

VIS_PARAMS = {
    'GROUPS': GROUPS,
    'CMAP': GROUPS_CMAP,
    'NAMES': GROUPS_NAMES,
    'N_SAMPLES': 16,
    'VIS_BANDS': [3, 2, 1],
}


root = os.getcwd()


transform = Compose(
    [
        wfetransforms.ItemBands(BAND_IDX),
        wfetransforms.ComputeDaskToNumpy(['perc'], np.int16),
        wfetransforms.ItemRemoveEmptyRevisits(channels=[0, 1, 2]),
        wfetransforms.ItemTopNRevisitsNoZeros(1, channels=[0, 1, 2]),
        wfetransforms.ComputeDaskToNumpy(['label', 'chip', 'mask'], np.int16),
        wfetransforms.ItemSouthEnglandRegroup(groups=GROUPS),
        wfetransforms.ItemToTensor(['chip'], torch.float32),
        wfetransforms.ItemToTensor(['label'], torch.long),
        wfetransforms.ItemNormalize(S2_MEAN[BAND_IDX], S2_STD[BAND_IDX]),
        wfetransforms.ItemSqueeze(['chip']),
        wfetransforms.ItemDropKey(keylist=['mask', 'perc', 'timestamps', 'patch_id', 'chip_start']),

    ],
)

# recommended call
#  python -W ignore src/wfe/training_scripts/train_seco.py --data_dir '/raid/wfe/data/03_L1_South_England__2021-01-01__2021-05-30_nofilters'
#          --base_encoder resnet18 --num_negatives=32 --replace_sampler_ddp True --batch_size=16 --num_workers=120

# Instantiate the DataModule
ssdm = sentinel_datamodule.SentinelDataModule(
    zarr_root_dirs=[
        '/mnt/disks/data/s2_data/03_L1_South_England__2021-01-01__2021-05-30_nofilters',
    ],
    zarr_labels_root_dirs=['/mnt/disks/data/labels/labels_se_digimap_2019_v2'],
    csv_file='south_england.csv.gz',
    zarr_patch_size=1000,
    chip_size=128,
    overwrite_csv=True,
    rechunk=False,
    transforms=transform,
    split=(70, 20, 10),  # 70%, 30%, 10% splits
    batch_size=256,
    num_workers=8,
)

# Create CSV. This is a lightning standard, this will run only once
ssdm.prepare_data()

# Prepare the datasets. This is a lightning standard, this will run one time per GPU
ssdm.setup()

# model_config=dict(
#     stem=dict(stem_channels=32, out_channels=32, expand_ratio=1),
#     num_stages=3,
#     stages_spec=dict(
#         num_modules=(2, 4, 2),
#         num_branches=(2, 3, 4),
#         num_blocks=(2, 2, 2),
#         module_type=('LITE', 'LITE', 'LITE'),
#         with_fuse=(True, True, True),
#         reduce_ratios=(8, 8, 8),
#         num_channels=(
#             (40, 80),
#             (40, 80, 160),
#             (40, 80, 160, 320),
#         )),
#     with_head=False,
# )
# config = {}
# config['NUM_CLASSES'] = len(GROUPS.keys())
# config['PRETRAINED'] = None
# config['NUM_INBANDS'] = len(BAND_IDX)
# config['MODEL'] = {'EXTRA': {'FINAL_CONV_KERNEL': 1,
#       'STAGE1': {'BLOCK': 'BOTTLENECK',
#                  'FUSE_METHOD': 'SUM',
#                  'NUM_BLOCKS': [1],
#                  'NUM_CHANNELS': [32],
#                  'NUM_MODULES': 1,
#                  'NUM_BRANCHES': 1
#                 },
#       'STAGE2': {'BLOCK': 'BASIC',
#                  'FUSE_METHOD': 'SUM',
#                  'NUM_BLOCKS': [2, 2],
#                  'NUM_BRANCHES': 2,
#                  'NUM_CHANNELS': [16, 32],
#                  'NUM_MODULES': 1
#                 },
#       'STAGE3':{'BLOCK': 'BASIC',
#                 'FUSE_METHOD': 'SUM',
#                 'NUM_BLOCKS': [2, 2, 2],
#                 'NUM_BRANCHES': 3,
#                 'NUM_CHANNELS': [16, 32, 64],
#                 'NUM_MODULES': 1
#                },
#        'STAGE4': {'BLOCK': 'BASIC',
#                  'FUSE_METHOD': 'SUM',
#                  'NUM_BLOCKS': [2, 2, 2, 2],
#                  'NUM_BRANCHES': 4,
#                  'NUM_CHANNELS': [16, 32, 64, 128],
#                  'NUM_MODULES': 1
#                  }}}


#backbone = LiteHRNet(extra=model_config, in_channels=11)
#backbone = UNet(len(BAND_IDX), len(GROUPS.keys()))
#backbone = HighResolutionNet(config)

params = dict(
    in_channels=len(BAND_IDX),
    out_channels=len(GROUPS.keys()),
    bypass_channels=48,
    stem_channels=64,
    block_channels=[64, 64, 64, 64, 64],
    block_n_channels=32,
)

backbone = XBlockWFE(**params)


backbone.hparams = {
    'lr': 0.0001,
}

model = supervised_seg_lightning.SupervisedSegLightning(
    backbone=backbone,
    image_key='chip',
    target_key='label',
    vis_params=VIS_PARAMS,
)

logger = TensorBoardLogger('logs/tensorboard', name='XBlock')

checkpoint_callback = ModelCheckpoint(dirpath=os.path.join(root, 'data'), filename='xblock_{epoch}')

trainer = Trainer(
    gpus=-1,
    logger=logger,
    num_sanity_val_steps=0,
    limit_train_batches=1.,
    limit_val_batches=1.,
    callbacks=[
        checkpoint_callback,
    ],
    max_epochs=5,
    accelerator='dp',
)


trainer.fit(model, datamodule=ssdm)
