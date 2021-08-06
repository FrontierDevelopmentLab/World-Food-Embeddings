import click
from wfe.data.labels_to_bucket import array_from_gpkg


@click.command()
@click.option(
    "-l",
    "--label_polygons",
    type=str,
)
@click.option(
    "-b",
    "--bucket_ds_path",
    type=str,
)
@click.option(
    "-r",
    "--region_patches_gdf",
    type=str,
)
@click.option(
    "-c",
    "--column_name",
    type=str,
    default="lucode_int",
)
@click.option(
    "-ch",
    "--chunk_size_m",
    type=int,
    default=10000,
)
@click.option(
    "-p",
    "--patch_size_m",
    type=int,
    default=10000,
)
@click.option(
    "-co",
    "--correct_crs",
    type=bool,
    default=False,
)
@click.option(
    "-p",
    "--scale",
    type=int,
    default=10,
)
@click.option(
    "-m",
    "--map_codes",
    type=bool,
    default=False,
)
def main(label_polygons, bucket_ds_path, region_patches_gdf,
         column_name, chunk_size_m, patch_size_m,
         correct_crs, scale, map_codes):
    array_from_gpkg(label_polygons, bucket_ds_path, region_patches_gdf,
                    column_name, chunk_size_m, patch_size_m,
                    correct_crs, scale, map_codes)


if __name__ == "__main__":
    main()


# Example usage:
# /opt/conda/bin/python labels_to_bucket_cmd_tool.py
#  -l home/jupyter/World-Food-Embeddings/DATA/region_patches.gpkg
#  -r home/jupyter/World-Food-Embeddings/DATA/region_patches.gpkg'
#  -b fdl2021-wfe-data-dev/datasets/labels_test  # noqa
