import wfe.datamodules.datasets.radiant_earth_dataset as redata
import wfe.datamodules.radiant_earth_datamodule as redatamodule
from wfe.datamodules import radiant_earth_transforms  as retransforms
import psutil
from loguru import logger

def create_cache(target='train'):
    assert target in ['train', 'test'], f"invalid target {target}"

    basedir="/wfe/data/rearth"
    ctrain = redata.RadiantEarthSourceDataset('/wfe/data/rearth', target, chipid_prefix="TR" if target=="train" else "TS") 

    from torchvision.transforms import Compose
    cache_preprocess = Compose(
        [
            retransforms.ItemRemoveCloudyTimesteps(),
            retransforms.ItemMedianPerMonthPeriod(periods_per_month=2),
            retransforms.ItemFillMissingMonths()
        ],
    )

    rdm = redatamodule.RadiantEarthDataModule(
                radiant_earth_source_dataset=ctrain,
                cache_path=f"{basedir}/cache/{target}",
                cache_jobs=1,
                generate_cache=True,
                cache_preprocess = cache_preprocess
        )

    rdm.prepare_data()    

if __name__ == "__main__":

    logger.info(f"cpu count {psutil.cpu_count()}")
    logger.info(f"cpu affinity {psutil.Process().cpu_affinity()}")

    create_cache()
