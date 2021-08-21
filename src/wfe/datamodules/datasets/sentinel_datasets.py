from typing import Callable
from typing import List
from typing import Optional

import numpy as np
import pickle, os
from torch.utils.data import Dataset

MEAN = [
    780.0,
    988.0,
    1163.0,
    1456.0,
    1040.0,
    1889.0,
    2253.0,
    2179.0,
    771.0,
    1332.0,
    745.0,
]
STD = [
    730.0,
    637.0,
    648.0,
    613.0,
    649.0,
    834.0,
    1029.0,
    1315.0,
    473.0,
    751.0,
    577.0,
]


class SentinelTimeSeriesDataset(Dataset):
    """A dataset that reads from cache in local disk."""

    def __init__(
        self,
        chip_files: List[str],
        transform: Optional[Callable] = None,
    ):
        super().__init__()
        self.transform = transform
        self.chip_files = chip_files

    def __getitem__(self, index: int):
        chip_path = self.chip_files[index]
        chip = np.load(chip_path)['arr_0']
        timestamps = list(np.load(chip_path.replace('chip', 'timestamps'), allow_pickle=True)['arr_0'])

        sample = {
            'chip': chip,
            'path': chip_path,
            'timestamps': timestamps,
        }

        label_file = chip_path.replace('chip', 'label')
        if os.path.isfile(label_file):
            label = np.load(label_file)['arr_0']
            sample['label'] = label

        metadata_path = chip_path.replace("chip.npz", "metadata.pkl")
        if os.path.isfile(metadata_path):
            with open(metadata_path, "rb") as f:
                sample['metadata'] = pickle.load(f)
            
            for k,v in sample['metadata'].items():
                if isinstance(v, np.ndarray) and v.dtype==np.float64:
                    sample['metadata'][k] = v.astype(np.float32)


        if self.transform:
            sample = self.transform(sample)

        return sample

    def __len__(self):
        return len(self.chip_files)
