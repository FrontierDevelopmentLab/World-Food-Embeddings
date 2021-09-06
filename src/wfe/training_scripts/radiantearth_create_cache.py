import wfe.datamodules.datasets.radiant_earth_dataset as redata
import wfe.datamodules.radiant_earth_datamodule as redatamodule
from wfe.datamodules import radiant_earth_transforms  as retransforms
import psutil
from loguru import logger

def create_cache():
    basedir="/wfe/data/rearth"
    ctrain = redata.RadiantEarthSourceDataset('/wfe/data/rearth', 'train', chipid_prefix="TR")

    from torchvision.transforms import Compose
    cache_preprocess = Compose(
        [
            retransforms.ItemRemoveCloudyTimesteps(),
            retransforms.ItemMedianPerMonth(),
            retransforms.ItemFillMissingMonths()
        ],
    )

    rdm = redatamodule.RadientEarthDataModule(
                radiant_earth_source_dataset=ctrain,
                cache_path=f"{basedir}/cache/train",
                cache_jobs=5,
                generate_cache=True,
                cache_preprocess = cache_preprocess
        )

    rdm.prepare_data()    

if __name__ == "__main__":

    logger.info(f"cpu count {psutil.cpu_count()}")
    logger.info(f"cpu affinity {psutil.Process().cpu_affinity()}")

    create_cache()
