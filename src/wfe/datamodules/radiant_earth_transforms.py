
import numpy as np
months = ['2017-04', '2017-05', '2017-06', '2017-07', '2017-08', '2017-09', '2017-10', '2017-11']

class ItemRemoveCloudyTimesteps:

    def __call__(self, item: dict):
        noclouds_idxs = item['timesteps_withno_clouds']==1

        item['chip'] = item['chip'][noclouds_idxs]
        item['timesteps'] = item['timesteps'][noclouds_idxs]
        return item


class ItemMedianPerMonth:

    def __call__(self, item: dict):
        km = np.zeros((len(months), *item['chip'].shape[1:])).astype(int)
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
            print(f"warning chip {item['chipid']} has no valid moth")
            return item

        # set first month in case it is empty
        if ts[0]=="none":
            item['chip'][0] = item['chip'][np.argwhere(ts!="none")[0]]
            ts[0] = months[0]
            print ("copying at zero from", np.argwhere(ts!="none")[0])
            
        # if any month is missing copy the previous one
        for i in range(1, len(ts)):
            if ts[i]=="none":
                item['chip'][i] = item['chip'][i-1]
                ts[i] = months[i]

        return item