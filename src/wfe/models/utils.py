import pickle
import numpy as np
from skimage.exposure import rescale_intensity

def print_children_device(x, indent=""):
    print (indent + x._get_name(), "--", x.weight.device if 'weight' in dir(x) and x.weight is not None else "")
    for c in x.children():
        print_children_device(c, indent=indent + "  ")


class ElapsedTimes:
    def __init__(self):
        self.start_times = {}
        self.elapsed_times = {}

    def start(self, key):
        self.start_times[key] = time()

    def stop(self, key):
        if key not in self.elapsed_times.keys():
            self.elapsed_times[key] = 0

        if key in self.start_times.keys():
            self.elapsed_times[key] += time() - self.start_times[key]

    def save(self):
        fname = f'elapsed_times_pid_{os.getpid()}.json'
        with open(fname, "w") as f:
            json.dumps(f, self.elapsed_times)


    def __repr__(self):
        return str(self.elapsed_times)


def sumdicts(d1, d2):
    r = d1.copy()
    for k,v in d2.items():
        if k in r.keys():
            r[k] += v
        else:
            r[k] = v
    return r

def sumdictlist(dict_list):
    r = {}
    for d in dict_list:
        r = sumdicts(r, d)
        
    return r

def sort_timesteps(c):
    """
    c: array [timesteps, channels, H, W]
    
    returns: argsort timesteps by closest to ref
    """
    ds = []

    for t in range(len(c)):
        rgb = c[t,[0,1,2],:,:].transpose(1,2,0)
        rgb = rescale_intensity(rgb/10000)

        # distance of RGB channels to ref
        d = np.linalg.norm(rgb.mean(axis=(0,1)) - np.r_[0.15,0.3,0.4])

        # if any RGB channel is too spread out, discard the image
        p = np.percentile(rgb, [1,99], axis=(0,1))
        spread = np.sum( (p[1] - p[0])>.5)<2

        ds.append(d if (spread and d<.4) else np.inf)

    return np.argsort(ds)[np.sort(ds)!=np.inf]

def get_encoding(fdir, file, feature_names, select_best_timestep=True):

    """
    retrieves the encoding stored in a file previously generated
    from model inference 
    """
    with open(f"{fdir}/{file}", 'rb') as f:
        item = pickle.load(f)

    # compute the distribution of the label
    label = item['label']
    label_distribution = {k:v/np.product(label.shape) \
                          for k,v in zip(*np.unique(label, return_counts=True))}
        
    c = item['chip']
    
    if select_best_timestep:
        # take the closest timestep to a standard reference
        t = sort_timesteps(c)
        if len(t)>0:
            t = t[0]

            r =  {
                'label_distribution': label_distribution, 
                'timestamp'   : item['timestamps'][t],
                'chip_id'     : item['patch_id']+"::"+item['chip_start'],
                'chip'        : item['chip'][t],
                'label'       : item['label']
                }
            for feature_name in feature_names:
                r[feature_name] = item[feature_name][t]
            return r
        else:
            return None

    else:
        item['label_distribution'] = label_distribution
        return item