

import geopandas as gpd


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


# if __name__ == "__main__":

    # extract_tile_ids_with_shpfile(
    #     shp_path=r'C:\Users\jsgot\dev\FDL\DATA\mozambique_shp\moz_admbnda_adm1_ine_20190607.shp',
    #     region_patch_file=r"C:\Users\jsgot\dev\FDL\DATA\region_patches_mozambique.gpgk",  # noqa
    #     county_of_interest='Gaza',
    #     df_county_column="ADM1_PT",
    # )
