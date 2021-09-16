
import numpy as np
from typing import List
from PIL import Image
from skimage.filters import gaussian
from torchvision import transforms
import os, pickle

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
        item['timesteps'] = np.r_[[int(i[5:7]) if i!="none" else -1 for i in item['timesteps']]].astype(np.uint8)
        item['field_ids'] = item['field_ids'].astype(np.int64)
        if 'timesteps_withno_clouds':
            del(item['timesteps_withno_clouds'])
        return item


class ItemStandardizeChannels:

    def __call__(self, item: dict):
        c = item['chip']
        m = c.mean(axis=(2,3))
        s = c.std(axis=(2,3))
        s[s==0] = 1e-5
        item ['chip'] = (c-m[:,:,None, None])/s[:,:,None,None]
        return item



class ItemNormalizeChannels0to1:

    def __call__(self, item: dict):
        c = item['chip']
        cmax = c.max(axis=(2,3))[:,:,None, None].astype(np.float32)
        cmin = c.min(axis=(2,3))[:,:,None, None].astype(np.float32)
        crange = cmax-cmin
        crange[crange==0] = 1e-5
        item ['chip'] = (c-cmin)/crange
        return item

class ItemSetNoFieldToZero:
    def __call__(self, item: dict):
        c = item['chip']
        f = item['field_ids']
        fzero = f==0
        for t in range(c.shape[0]):
            for b in range(c.shape[1]):
                c[t,b,:,:][fzero]=0
        item['chip'] = c
        item['labels'][fzero] = 0 # just in case
        return item

class ItemRevisitsMedian:

    def __call__(self, item: dict):
        item['chip'] = np.median(item['chip'], axis=0)[None,:,:,:]
        return item

# inverts the order of the dimensions
flip = lambda x: x.transpose(range(len(x.shape))[::-1])


class ItemExtractFields:

    def __init__(self, padding=0):
        self.padding = padding

    def __call__(self, item: dict):

        f = item['field_ids']
        c = item['chip']

        fids = np.unique(f)
        fids = fids[fids!=0]

        r = []

        for fid in fids:            
            # find the bbox corners
            fidxs = np.argwhere(f==fid)           
            corner1 = fidxs.min(axis=0)
            corner2 = fidxs.max(axis=0)

            # adjust bbox for padding
            corner1 -= self.padding
            corner2 += self.padding

            corner1[corner1<0]=0
            
            h,w = item['chip'].shape[-2:]
            if corner2[0]>h:
                corner2[0]=h

            if corner2[1]>w:
                corner2[1]=w

            # get the field bounding box image
            cf = flip(flip(c)[corner1[1]:(corner2[1]+1), corner1[0]:(corner2[0]+1)])
            ff = f[corner1[0]:(corner2[0]+1), corner1[1]:(corner2[1]+1)] 

            data = { 
                        'field_id': fid,
                        'chip_id': item['chip_id'],
                        'field_content': cf,
                        'field_mask': ff,
                    }

            if 'labels' in item.keys() and item['labels'] is not None:
                l = item['labels']
                lf = l[corner1[0]:(corner2[0]+1), corner1[1]:(corner2[1]+1)] 
                data['label'] = l[f==fid].mean()
                data['label_mask'] = lf

            if 'pixel_embedding' in item.keys() and item['pixel_embedding'] is not None:
                e = item['pixel_embedding']
                ef = flip(flip(e)[corner1[1]:(corner2[1]+1), corner1[0]:(corner2[0]+1)])
                data['pixel_embedding'] = ef

            r.append(data)

        item['fields'] = r

        return item

class ItemSelectBands:
    
    def __init__(self, selected_bands: List[str]):
        
        self.selected_bands = selected_bands
        
    def __call__(self, item):
        
        c = item['chip']
        selected_bands_idxs = np.r_[[i in self.selected_bands for i in item['bands']]]
        assert np.sum(selected_bands_idxs)>0, "no bands found"
        
        item['chip'] = c[:, selected_bands_idxs,:,:]
        return item


class ItemAugmentPerRevisit:
    
    def __init__(self, prob_colorjitter=0.8, prob_gaussianblur=0.2, prob_flip=0.5, output_range=None):
        self.prob_colorjitter = prob_colorjitter
        self.prob_gaussianblur = prob_gaussianblur
        self.prob_flip = prob_flip
        self.output_range = output_range
        
    def __call__(self, item: dict):
        """
        assumes a 4d structure: revisit x bands x H x W
        """
        c = item['chip'].astype(np.float32)
        for i in range(len(c)):
            
            c[i] = allbands_augment(c[i], self.prob_colorjitter, self.prob_gaussianblur, self.prob_flip, self.output_range)
            
        item['chip'] = c
        return item


def allbands_random_flip(img, prob, verbose=False):
    # assumes a 3d structure with channels (bands) in the first dimension
    # input and output are np arrays
    if np.random.random() < prob:
        if verbose:
            print('random flip')

        # choose to flip hor or vert
        if np.random.random() < 0.5:
            img = img[:, ::-1, :]
        else:
            img = img[:, :, ::-1]

    return img


def allbands_random_colorjitter(img, prob, verbose=False):
    # assumes: - a 3d structure with channels (bands) in the first dimension
    #          - image has been normalized to 0,1
    # performs: - color jitter independantly on each band
    # returns: - an image normalized to 0,1
    # input and output are np arrays
    if np.random.random() < prob:
        if verbose:
            print('color jitter')
        img = (img * 255).astype(np.uint8)
        for i in range(img.shape[0]):
            pimg = Image.fromarray(img[i])
            img[i] = np.array(transforms.ColorJitter(0.4, 0.4, 0.4, 0.1)(pimg))
        img = img.astype(np.float32) / 255

    return img


def allbands_random_gaussian_blur(img, prob, verbose=False):
    # assumes a 3d structure with channels (bands) in the first dimension
    # gaussian blur on each band independantly
    # input and output are np arrays
    if np.random.random() < prob:
        if verbose:
            print('gaussian blur')
        kg = img.copy()
        for i in range(len(kg)):
            kg[i] = gaussian(img[i], sigma=2)
        img = kg
    return img


def allbands_to_range(img, output_range):
        
    imin, imax = output_range
    img = (img-img.min())/(img.max()-img.min()+1e-7)
    img = img*(imax-imin) + imin
    
    return img

def allbands_augment(k, prob_colorjitter=0.8, prob_gaussianblur=0.2, prob_flip=0.5, output_range=None, verbose=False):

    output_range = (np.min(k), np.max(k)) if output_range is None else output_range
    
    k = allbands_to_range(k, (0,1))
    k = allbands_random_colorjitter(k, prob_colorjitter, verbose)
    k = allbands_to_range(k, output_range)
    k = allbands_random_gaussian_blur(k, prob_gaussianblur, verbose)
    k = allbands_to_range(k, output_range)
    k = allbands_random_flip(k, prob=prob_flip, verbose=verbose)
    k = allbands_to_range(k, output_range)

    return k


class ItemAddEmbedding:
    
    def __init__(self, basedir):
        self.basedir = basedir
        
    def __call__(self, item: dict):
        
        fname = f"{self.basedir}/{item['chip_id']}.pkl"
        if os.path.isfile(fname):
            with open(fname, "rb") as f:
                item['pixel_embedding'] = pickle.load(f)
            
        return item