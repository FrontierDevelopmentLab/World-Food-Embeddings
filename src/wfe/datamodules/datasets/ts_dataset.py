from datetime import datetime

import zarr
from torch.utils.data import Dataset

RGB_BANDS = ['B4', 'B3', 'B2']


def get_zarr_arrays_by_name(name, zarr_group):
    return list(filter(lambda item: item[0] == name, zarr_group.arrays(recurse=True)))


def get_tile_from_zarr_array(zarr_array):
    return zarr_array.name.split('/')[1]


def convert_timestamps_to_dates(timestamps):
    return list(map(lambda x: datetime.strptime(x, '%Y-%m-%d %H:%M:%S.%f'), timestamps))


class SentinelTimeSeriesDataset(Dataset):
    def __init__(self, root_dir, transform=None):
        super().__init__()
        self.root_dir = root_dir

        self.zarr_root = zarr.open_consolidated(self.root_dir)

        self.patches = get_zarr_arrays_by_name('data', self.zarr_root)
        self.masks = get_zarr_arrays_by_name('mask', self.zarr_root)

        # Creates a tile timestamps dict {tile_name: [ time1, time2, ..., timeN]}
        self.timestamps_dict = {
            get_tile_from_zarr_array(item[1]): convert_timestamps_to_dates(item[1][:])
            for item in get_zarr_arrays_by_name('timestamps', self.zarr_root)
        }
        self.transform = transform

    def __getitem__(self, index):

        patch = self.patches[index][1]
        mask = self.masks[index][1]

        tile = get_tile_from_zarr_array(patch)
        timestamps = self.timestamps_dict[tile]

        sample = {'patch': patch, 'mask': mask, 'timestamps': timestamps}

        if self.transform:
            sample = self.transform(sample)

        return sample

    def __len__(self):
        return len(self.patches)
