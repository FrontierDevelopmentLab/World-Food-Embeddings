from typing import Union

import geopandas as gpd
from sentinelhub import CRS
from sentinelhub import UtmZoneSplitter
from shapely import geometry


def shp_to_utm_tiles(shp: Union[geometry.Polygon, geometry.MultiPolygon], patch_size_m: int) -> gpd.GeoDataFrame:
    """Create a geopandas GeoDataFrame for an input shapely Polygon or MultiPolygon

    Args:
        shp (shapely.geometry.Polygon or shapely.geometry.MultiPolygon): input shapely polygon or
                                                                         multipolygon with lon,lat wgs84 coordinates
        patch_size_m (int): patch size in meters.
    """

    # split the shape using utm zones with sentinelhub's splitter
    utm_zone_splitter = UtmZoneSplitter([shp], CRS.WGS84, (patch_size_m, patch_size_m))

    # get the list of bbox geometries
    bboxes = utm_zone_splitter.get_bbox_list()

    # convert bboxes to WGS84 features and then cast to GeoDataFrame
    gdf = gpd.GeoDataFrame.from_features(
        [{'geometry': b.transform(CRS.WGS84).geojson, 'properties': {}} for b in bboxes],
    )

    return gdf
