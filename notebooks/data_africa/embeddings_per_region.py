import os
import pickle

import geopandas as gpd
import numpy as np
import wfe.datamodules.transforms as wfetransforms
from joblib import delayed
from torch import Tensor
from torchvision.transforms import Compose
from wfe.data.utils import mParallel
from wfe.datamodules import sentinel_datamodule
# from wfe.datamodules.datasets.sentinel_datasets import S2_MEAN, S2_STD
from wfe.models.modules import seco_encoders
from wfe.models.modules.moco2_module import MocoV2

# from pytorch_lightning.callbacks import ModelCheckpoint


def create_embeddings(
    s2_input_data: str,
    model_path: str,
    dest_dir: str,
):

    bands = [3, 2, 1, 0, 4, 5, 6, 7, 9, 10, 11]  # put rgb first
    transform = Compose([
        wfetransforms.ItemBands(bands),
        wfetransforms.ComputeDaskToNumpy(['perc'], np.int16),
        wfetransforms.ItemTopNRevisitsWith20pctZerosAtMost(topn=7),
        # wfetransforms.ComputeDaskToNumpy(['chip'], np.int16),
    ])

    # Load input data
    dm = sentinel_datamodule.SentinelDataModule(
        zarr_root_dirs=[s2_input_data],
        # zarr_labels_root_dirs = [label_path],
        csv_file="mozambique.csv.gz",
        zarr_patch_size=1000,
        chip_size=100,
        overwrite_csv=True,
        rechunk=False,
        transforms=transform,
        split=(99, 1, 1),  # 70%, 30%, 10% splits
        batch_size=4,
        num_workers=0
    )
    # Create CSV. This is a lightning standard, this will run only once
    dm.prepare_data()
    # Prepare the datasets. This is a lightning standard, this will run one time per GPU
    dm.setup()

    # load checkpoint
    def base_encoder_fn(num_classes): return seco_encoders.Seco_Encoder_01(n_channels=11,
                                                                           chip_size=100,
                                                                           num_classes=1024)
    model = MocoV2.load_from_checkpoint(
        model_path, base_encoder_fn=base_encoder_fn).cpu()

    def encode_and_save_item(dfidx, dest_dir):
        row = dm.train_dataset._df.iloc[dfidx]

        fname = f"{dest_dir}/{row.patch_id}__{row.chip_start}.pkl"
        if os.path.isfile(fname):
            return

        item = dm.train_dataset[dfidx]

        item['chip'] = item['chip'].compute()

        eq = model.encoder_q(
            Tensor(item['chip'].astype(np.int32), device="cpu"))
        item['encoding_h0'] = model.heads_k[0](eq).detach().numpy()
        item['encoding_h1'] = model.heads_k[1](eq).detach().numpy()
        item['encoding_h2'] = model.heads_k[2](eq).detach().numpy()
        item['encoding_q'] = eq.detach().numpy()

        if 'mask' in item.keys():
            del(item['mask'])

        with open(fname, "wb") as f:
            pickle.dump(item, f)

    # write in parallel:
    mParallel(n_jobs=80, verbose=30)(delayed(encode_and_save_item)(i, dest_dir) for i in range(0, len(dm.train_dataset)))  # noqa


def extract_tile_ids_with_shpfile(
        shp_path: str,
        region_patch_file: str,
        county_of_interest: str,
        df_county_column: str):
    """provides patch_ids within a region to query embeddings e.g.

    Args:
        shp_path (str): shapefile path containing the counties/region
        region_patch_file (str): region_patches gpkg, tiler output file
        county_of_interest (str): name of county
        df_county_column (str): columns with counties

    Returns:
        list : list of patch IDs within region
    """
    print("Loading shapefile.. \n ")
    moz_shp = gpd.read_file(shp_path)
    # convert shapefile to common crs
    moz_shp.to_crs('EPSG:4326')

    # intersect geoms
    # output of the tiler:
    print("Loading tiler output: region patches .. \n ")
    region_patches_gdf_no_crs = gpd.read_file(
        region_patch_file).set_index("patch_id")
    # set crs to 4326
    region_patches_gdf = region_patches_gdf_no_crs.set_crs(
        'epsg:4326', allow_override=True)

    regional_df_subset = moz_shp[moz_shp[df_county_column]
                                 == county_of_interest]

    intersection = gpd.overlay(
        region_patches_gdf, regional_df_subset, how='intersection')

    list_of_patch_IDs_within_region = intersection["tile_name"]

    return list_of_patch_IDs_within_region


if __name__ == "__main__":

    # extract_tile_ids_with_shpfile(
    #     shp_path=r'C:\Users\jsgot\dev\FDL\DATA\mozambique_shp\moz_admbnda_adm1_ine_20190607.shp',
    #     region_patch_file=r"C:\Users\jsgot\dev\FDL\DATA\region_patches_mozambique.gpgk",  # noqa
    #     county_of_interest='Gaza',
    #     df_county_column="ADM1_PT",
    # )

    create_embeddings(
        s2_input_data='/home/jsgot/data-mozambique/s2_data/01_L1_MZ-Tete-Gaza__2020-01-01__2021-05-30',
        model_path='/home/jsgot/World-Food-Embeddings/seco_checkpoints/Mozambique_seco_2021-08-10_05:53_encoder=seco_encoder_01_bands=all_embdim=1024_chip_size=100__epoch=46.ckpt',
        dest_dir='/home/jsgot/data-mozambique/embeddings_mozambique-seco',
    )
