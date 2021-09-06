
import numpy as np
months = ['2017-04', '2017-05', '2017-06', '2017-07', '2017-08', '2017-09', '2017-10', '2017-11']

class ItemRemoveCloudyTimesteps:

    def __call__(self, item: dict):
        noclouds_idxs = item['timesteps_withno_clouds']==1

        item['chip'] = item['chip'][noclouds_idxs]
        item['timesteps'] = item['timesteps'][noclouds_idxs]
        item['timesteps_withno_clouds'] = item['timesteps_withno_clouds'][noclouds_idxs]
        return item


class ItemMedianPerMonth:

    def __call__(self, item: dict):
        km = np.zeros((len(months), *item['chip'].shape[1:])).astype(np.uint8)
        kt = []
        for i,m in enumerate(months):
            
            mt = [i.startswith(m) for i in item['timesteps']]
            if sum(mt)>0:
                km[i] = np.mean(item['chip'][mt], axis=0).astype(int)
                kt.append(m)
            else:
                kt.append("none")

        item['chip'] = km
        item['timesteps'] = np.r_[kt]
        return item

class ItemFillMissingMonths:
    """
    fills missing months with the img from the previously non empty month
    """

    def __call__(self, item: dict):

        ts = item['timesteps']

        if np.alltrue(ts=="none"):
            print(f"warning chip {item['chip_id']} has no valid moth")
            return item

        # set first month in case it is empty
        if ts[0]=="none":
            idx = np.argwhere(ts!="none")[0]
            item['chip'][0] = item['chip'][idx]
            ts[0] = months[0]
            print (f"filling timestep at position zero from position {idx} on chip {item['chip_id']}")
            
        # if any month is missing copy the previous one
        for i in range(1, len(ts)):
            if ts[i]=="none":
                item['chip'][i] = item['chip'][i-1]
                ts[i] = months[i]

        return item

class ItemFixTypes:

    def __call__(self, item: dict):
        try:
            item['timesteps'] = np.r_[[int(i[5:7]) if i!="none" else -1 for i in item['timesteps']]].astype(np.uint8)
            item['field_ids'] = item['field_ids'].astype(np.int64)
            if 'timesteps_withno_clouds':
                del(item['timesteps_withno_clouds'])
            return item
        except ValueError as e:
            print ("XX", item['chip_id'])
            print ("XX", item['timesteps'])
            raise e
