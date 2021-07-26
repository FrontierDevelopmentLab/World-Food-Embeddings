# import torch
import torch
from pytorch_lightning import LightningDataModule
from torchvision.transforms import Compose
from wfe.datamodules.datasets.ts_dataset import SentinelTimeSeriesDataset
from wfe.datamodules.transforms import item_to_int16
from wfe.datamodules.transforms import ItemBands
from wfe.datamodules.transforms import ItemBestRevisitsPerMonth
from wfe.datamodules.transforms import ItemRandomChip
from wfe.datamodules.transforms import ItemRemoveEmptyRevisits
from wfe.datamodules.transforms import ItemSecoPrepared_norm
from wfe.datamodules.transforms import ItemTopNRevisitsNoZeros
from wfe.datamodules.transforms import ItemToTensor
from wfe.datamodules.transforms import TimeSeriesTransform1
from wfe.seco.utils.data import InfiniteDataLoader
# from wfe.datamodules.transforms import ItemRemoveZeroRevisits
# from wfe.datamodules.datasets.ts_dataset import S2_MEAN
# from wfe.datamodules.datasets.ts_dataset import S2_STD
# from wfe.datamodules.transforms import ItemNormalize
# from wfe.datamodules.transforms import ItemRandomRevisits
# from wfe.datamodules.transforms import ItemSecoPrepared
# from wfe.datamodules.transforms import ItemTopNRevisits
# from wfe.datamodules.transforms import ItemRandomRevisits
# from wfe.datamodules.datasets.utils import PadCollate
# from pl_bolts.models.self_supervised.moco.transforms import Moco2TrainImagenetTransforms
# from utils.transforms import ApplyN


class TimeSeriesEmbeddingsBaseDataModule(LightningDataModule):

    def __init__(self, data_dir, bands=None, batch_size=32, num_workers=16, seed=42):
        super().__init__()
        self.data_dir = data_dir
        self.bands = bands
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.seed = seed

        self.train_dataset = None

    def setup(self, stage=None):
        train_transforms = self.train_transform() if self.train_transforms is None else self.train_transforms
        self.train_dataset = self.get_dataset(root=self.data_dir, bands=self.bands, transform=train_transforms)

    @staticmethod
    def get_dataset(root, bands, transform):
        raise NotImplementedError

    @staticmethod
    def train_transform():
        raise NotImplementedError

    def train_dataloader(self):
        return InfiniteDataLoader(
            dataset=self.train_dataset,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=self.num_workers,
            pin_memory=True,
            drop_last=True,
        )


class SentinelTimeSeriesDatamodule(LightningDataModule):

    def __init__(self, data_dir, bands=None, batch_size=32, num_workers=16, seed=42):
        super().__init__()
        self.data_dir = data_dir
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.seed = seed
        self.train_dataset = None

    def setup(self, stage=None):
        self.train_dataset = self.get_dataset(root=self.data_dir)

    @staticmethod
    def get_dataset(root):
        return SentinelTimeSeriesDataset(
            root, transform=Compose([
                ItemRandomChip(224),
                ItemBands([3, 2, 1]),
                ItemRemoveEmptyRevisits(channels=[0, 1, 2]),
                item_to_int16,
                #ItemRemoveZeroRevisits(channels=[0, 1, 2]),
                ItemTopNRevisitsNoZeros(3, channels=[0, 1, 2]),
                # ItemToTensor(dtype=torch.float32),
                ItemSecoPrepared_norm(),
            ]),
        )

    def train_dataloader(self):
        return InfiniteDataLoader(
            dataset=self.train_dataset,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=self.num_workers,
            pin_memory=True,
            drop_last=True,
        )


# SentinelTimeSeriesDataset(
#                 root, transform=Compose([
#                 ItemRandomChip(224),
#                 ItemBands([3, 2, 1]),
#                 item_to_int16,
#                 ItemRemoveZeroRevisits(channels=[0, 1, 2]),
#                 ItemTopNRevisits(3, channels=[0, 1, 2]),
#                 ItemToTensor(dtype=torch.float32),
#                 ItemSecoPrepared(mean=S2_MEAN[[1, 2, 3]], std=S2_STD[[1, 2, 3]]),
#             ]),


class SentinelTimeSeries3DCNNDatamodule(LightningDataModule):

    def __init__(self, data_dir, bands=None, batch_size=32, num_workers=16, seed=42):
        super().__init__()
        self.data_dir = data_dir
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.seed = seed
        self.train_dataset = None

    def setup(self, stage=None):
        self.train_dataset = self.get_dataset(root=self.data_dir)

    @staticmethod
    def get_dataset(root):
        return SentinelTimeSeriesDataset(
            root, transform=Compose([
                ItemRandomChip(224),
                ItemBands([3, 2, 1]),
                ItemRemoveEmptyRevisits(channels=[0, 1, 2]),
                item_to_int16,
                ItemBestRevisitsPerMonth(channels=[0, 1, 2]),
                #ItemTopNRevisitsNoZeros(20, channels=[0, 1, 2]),
                ItemToTensor(dtype=torch.float32),
                TimeSeriesTransform1(),

            ]),
        )

    def train_dataloader(self):
        return InfiniteDataLoader(
            dataset=self.train_dataset,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=self.num_workers,
            pin_memory=True,
            drop_last=True,
        )
