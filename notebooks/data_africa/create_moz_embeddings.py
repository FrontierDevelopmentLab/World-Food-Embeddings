
import os
import pickle
import warnings

import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
import wfe.datamodules.transforms as wfetransforms
from IPython import get_ipython
from IPython.core.display import HTML, display
from joblib import Parallel, delayed
from pytorch_lightning.callbacks import ModelCheckpoint
from skimage.exposure import rescale_intensity
from torch import Tensor
from torchvision.transforms import Compose
from wfe.data.utils import mParallel
from wfe.datamodules import sentinel_datamodule
from wfe.datamodules.datasets.sentinel_datasets import S2_MEAN, S2_STD
from wfe.models.modules import seco_encoders
from wfe.models.modules.moco2_module import MocoV2

# get_ipython().run_line_magic('load_ext', 'autoreload')
# get_ipython().run_line_magic('autoreload', '2')
# # %matplotlib inline


display(HTML("<style>.container { width:100% !important; }</style>"))

warnings.filterwarnings('ignore')


region_patches_gdf = gpd.read_file(
    "/home/jsgot/data-mozambique/s2_data/01_L1_MZ-Tete-Gaza__2020-01-01__2021-05-30/region_patches.gpkg").set_index("patch_id")


# Load region
input_data_path = '/home/jsgot/data-mozambique/s2_data/01_L1_MZ-Tete-Gaza__2020-01-01__2021-05-30'


bands = [3, 2, 1, 0, 4, 5, 6, 7, 9, 10, 11]  # put rgb first
band_names = ['B01', 'B02', 'B03', 'B04', 'B05', 'B06',
              'B07', 'B08', 'B8A', 'B09', 'B11', 'B12',
              ]
nbands = len(bands)

transform = Compose([
    wfetransforms.ItemBands(bands),
    wfetransforms.ComputeDaskToNumpy(['perc'], np.int16),
    wfetransforms.ItemTopNRevisitsWith20pctZerosAtMost(topn=7),
    #wfetransforms.ComputeDaskToNumpy(['chip'], np.int16),
])

# Load input data
dm = sentinel_datamodule.SentinelDataModule(
    zarr_root_dirs=[input_data_path],
    #zarr_labels_root_dirs = [label_path],
    csv_file="mozambique.csv.gz",
    zarr_patch_size=1000,
    chip_size=100,
    overwrite_csv=True,
    rechunk=False,
    transforms=transform,
    split=(100, 0, 0),  # 70%, 30%, 10% splits
    batch_size=4,
    num_workers=0
)
# Create CSV. This is a lightning standard, this will run only once
dm.prepare_data()
# Prepare the datasets. This is a lightning standard, this will run one time per GPU
dm.setup()
# print(len(dm.train_dataset))


print(len(dm.train_dataset))


# dm.chip_size


# dm.batch_size


item = dm.train_dataset[0]


c = item['chip']
# c.shape


img = item['chip'][0, [0, 1, 2], :, :].transpose(1, 2, 0).compute()
rgb = rescale_intensity(img/10000)


def base_encoder_fn(num_classes): return seco_encoders.Seco_Encoder_01(n_channels=11,
                                                                       chip_size=100,
                                                                       num_classes=1024)


model_path = 'gs://wfe-main-eu-west4/checkpoints/seco_on_south_england_2021-08-03_00:02_encoder=seco_encoder_01_bands=all_embdim=1024_chip_size=100__epoch=42.ckpt'
model = MocoV2.load_from_checkpoint(
    model_path, base_encoder_fn=base_encoder_fn).cpu()


item = dm.train_dataset[2]
item['patch_id'], item['chip_start'], item['chip'].shape


def encode_and_save_item(dfidx, dest_dir):
    row = dm.train_dataset._df.iloc[dfidx]

    fname = f"{dest_dir}/{row.patch_id}__{row.chip_start}.pkl"
    if os.path.isfile(fname):
        return

    item = dm.train_dataset[dfidx]

    item['chip'] = item['chip'].compute()
    # item['label'] = item['label'].compute()
    eq = model.encoder_q(Tensor(item['chip'].astype(np.int32), device="cpu"))
    item['encoding_h0'] = model.heads_k[0](eq).detach().numpy()
    item['encoding_h1'] = model.heads_k[1](eq).detach().numpy()
    item['encoding_h2'] = model.heads_k[2](eq).detach().numpy()
    item['encoding_q'] = eq.detach().numpy()

    if 'mask' in item.keys():
        del(item['mask'])

    with open(fname, "wb") as f:
        pickle.dump(item, f)


dest_dir = '/home/jsgot/data-mozambique/s2_data/embeddings'

mParallel(n_jobs=80, verbose=30)(delayed(encode_and_save_item)(i, dest_dir)
                                 for i in range(1182, len(dm.train_dataset)))
