import torch
import numpy as np
from typing import List
from PIL import Image
from skimage.filters import gaussian
from torchvision import transforms
import os, pickle

months = ['2017-04', '2017-05', '2017-06', '2017-07', '2017-08', '2017-09', '2017-10', '2017-11']

class ItemRandCrop:
    
    def __init__(self,dim):
        self.dim = dim
        
    def __call__(self, item:dict):
        
        offset_x = np.random.choice(item['chip'].shape[2]-self.dim)
        offset_y = np.random.choice(item['chip'].shape[3]-self.dim)
            
        # use reverse the chip index
        item['chip'] = item['chip'][:,:,offset_x:offset_x+self.dim,offset_y:offset_y+self.dim]
        item['labels'] = item['labels'][offset_x:offset_x+self.dim,offset_y:offset_y+self.dim]
        item['field_ids'] = item['field_ids'][offset_x:offset_x+self.dim,offset_y:offset_y+self.dim]
            
        return item

class ItemPretrainRandReverse:
    
    def __init__(self,likelihood):
        self.likelihood = likelihood
        
    def __call__(self, item:dict):
        
        if np.random.rand()>self.likelihood:
            
            # use reverse the chip index
            item['chip'] = item['chip'][::-1,...].copy()
            item['timesteps'] = item['timesteps'][::-1].copy()
            
            item['pretrain_label'] = np.array([1], dtype=np.float32)
            
        else:
            item['pretrain_label'] = np.array([0], dtype=np.float32)
            
        return item
    
class ItemPretrainRandSwaps:
    
    def __init__(self,likelihood,n_swaps):
        self.likelihood = likelihood
        self.n_swaps = n_swaps
        
    def __call__(self, item:dict):
        
        if np.random.rand()>self.likelihood:
            
            # create reorder indexes
            idxs = np.arange(item['chip'].shape[0]).astype(float)
            
            targets = np.random.choice(item['chip'].shape[0], self.n_swaps)
            sources = np.random.choice(item['chip'].shape[0], self.n_swaps)
            
            idxs[targets] = np.nan
            np.insert(idxs,targets,sources)
            idxs = idxs[~np.isnan(idxs)].astype(int)
            
            # use reordered index
            item['chip'] = item['chip'][idxs,...]
            item['timesteps'] = item['timesteps'][idxs]
            
            item['pretrain_label'] = np.array([1], dtype=np.float32)
            
        else:
            item['pretrain_label'] = np.array([0], dtype=np.float32)
            
        return item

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

class ItemMedianPerMonthPeriod:

    def __init__(self, periods_per_month):
        self.periods_per_month = periods_per_month

    def __call__(self, item: dict):
        km = []
        kt = []
        for m in months:

            mt = [i.startswith(m) for i in item['timesteps']]
            
            idxs = np.argwhere(mt)[:,0]
            idxs_sets = np.array_split(idxs, self.periods_per_month)
            for n,idx_set in enumerate(idxs_sets):
                if len(idx_set)>0:
                    km.append(np.median(item['chip'][idx_set], axis=0).astype(int))
                    kt.append(f"{m}_P{n:02d}")
                else:
                    km.append(np.zeros(item['chip'].shape[1:]).astype(int))
                    kt.append("None")
                
        item['chip'] = np.r_[km]
        item['timesteps'] = np.r_[kt]
        return item

class ItemFillMissingMonths:
    """
    fills missing months interpolating prevs and next
    """

    def __call__(self, item: dict):

        ts = np.r_[[i.lower() for i in item['timesteps']]]

        if np.alltrue(ts=="none"):
            print(f"warning chip {item['chip_id']} has no valid moth")
            return item

        # set first month in case it is empty
        if ts[0]=="none":
            idx = np.argwhere(ts!="none")[0][0]
            item['chip'][0] = item['chip'][idx]
            ts[0] = ts[idx]
            print (f"filling timestep at position zero from position {idx} on chip {item['chip_id']}")
           
        # set last month in case it is empty
        if ts[-1]=="none":
            idx = np.argwhere(ts!="none")[-1][0]
            item['chip'][-1] = item['chip'][idx]
            ts[-1] = ts[idx]
            print (f"filling timestep at last position from position {idx} on chip {item['chip_id']}")        
        
        # if any month is missing interpolate prev and next
        for i in range(len(ts)):
            if ts[i]=="none":
                prevt = np.argwhere(ts[:i]!='none')[:,0][-1]
                nextt = np.argwhere(ts[i+1:]!='none')[:,0][0]+i+1
                # iterpolate prev and next
                item['chip'][i] = ((item['chip'][prevt] + item['chip'][nextt])/2).astype(int)        
                ts[i] = ts[prevt]
                
        item['timesteps'] = ts
        return item

class ItemFixTypes:

    def __call__(self, item: dict):
        item['timesteps'] = np.arange(len(item['timesteps'])).astype(np.uint8)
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

    def __init__(self, padding=0, mode='bbox'):
        assert mode in ['bbox', 'list']
        assert padding>=0
        if mode=='list' and padding>0:
            raise ValueError("'list' mode only accepts padding=0")

        self.padding = padding
        self.mode = mode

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

            if self.mode=="bbox":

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
            fm = f[corner1[0]:(corner2[0]+1), corner1[1]:(corner2[1]+1)] 

            if self.mode == "list":
                cf = cf[:,:,fm==fid]


            data = { 
                        'field_id': fid,
                        'chip_id': item['chip_id'],
                        'pixels': cf,
                        'mask': fm,
                        'area': np.sum(fm==fid),
                        'pixel_corners': np.r_[[corner1, corner2]],
                        'shape_ratio': np.max([fm.shape[1]/fm.shape[0], fm.shape[0]/fm.shape[1]]),
                        'shape_oriented_ratio': fm.shape[1]/fm.shape[0],
                        'fill_ratio': (fm == fid).mean()
                    }


            # compute lotlan center for the field
            crnrs = (data['pixel_corners']/255).mean(axis=0)
            crnrs[0] = 1-crnrs[0]
            lonlat1 = np.r_[item['bbox'][:2]]
            lonlat2 = np.r_[item['bbox'][2:]]
            data['lonlat'] = lonlat1 + (lonlat2 - lonlat1)*crnrs[::-1]            

            if 'labels' in item.keys() and item['labels'] is not None:
                l = item['labels']
                lf = l[corner1[0]:(corner2[0]+1), corner1[1]:(corner2[1]+1)] 
                data['label'] = l[f==fid].mean()
                data['label_mask'] = lf

            if 'pixel_embedding' in item.keys() and item['pixel_embedding'] is not None:
                e = item['pixel_embedding']
                ef = flip(flip(e)[corner1[1]:(corner2[1]+1), corner1[0]:(corner2[0]+1)])
                if self.mode == "list":
                    ef = ef[fm==fid]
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


class ItemAddFieldPixelEmbeddings:
    
    def __init__(self, chip_embeddings):
        """
        chip_embeddings: a dictionary with chip_id as key and a numpy array as value [embeddings_size x H x W]
        """
        self.embs = chip_embeddings
    
    def __call__(self, item: dict):
        if item['chip_id'] in self.embs.keys():
            emb = self.embs[item['chip_id']]
            for f in item['fields']:
                fm = f['mask']==f['field_id']
                c = f['pixel_corners']
                f['embedding'] = emb[:,c[0,0]:c[1,0]+1, c[0,1]:c[1,1]+1]
                if len(f['pixels'].shape)==3: # pixels list:
                    f['embedding'] = f['embedding'][:,fm]

        return item


def aggregate_pixels_features(pixels, field_ids=None, fid=None, add_revisits_deltas=True, add_band_deltas=True, agg = [np.mean]):
    
    """
    computes deltas, linearizes pixels, applies mask and aggregates pixel features
    pixels: [revisits x bands x H x W] of pixel values
    fields: [H x W] of field_id values
    
    output: [1xfeatures]
    """
    

    linearize_first_ndims = lambda x, n: x.reshape(-1, *x.shape[n:])
    linearize_to_2d = lambda x,n: x.reshape(-1, np.product(x.shape[n:]))


    fpixels = linearize_first_ndims(pixels, n=2)

    if add_revisits_deltas:
        pixels_tdiffs = pixels[1:] - pixels[:-1]      # diffs between consecutive timesteps
#        pixels_tdiffs2 = pixels_tdiffs[1:] - pixels_tdiffs[:-1]        
#        pixels_tdiffssq = (pixels[1:] - pixels[:-1])**2      # diffs between consecutive timesteps
        fpixels = np.vstack( 
            [
               fpixels,
               linearize_first_ndims(pixels_tdiffs, n=2),
#               linearize_first_ndims(pixels_tdiffs2, n=2),
#               linearize_first_ndims(pixels_tdiffssq, n=2)
            ]
        )        

    if add_band_deltas:
        pixels_bdiffs = pixels[:,1:] - pixels[:,:-1]  # diffs between consecutive bands
        fpixels = np.vstack( 
            [
              fpixels,
              linearize_first_ndims(pixels_bdiffs, n=2),
            ]
        )        

    fpixels = linearize_to_2d(fpixels, n=1).T

    if field_ids is not None and fid is not None:
        fmask = field_ids.copy()
        fmask[fmask!=fid]=0
        fmask[fmask==fid]=1
        fmask = fmask.reshape(-1)

        fpixels = fpixels[fmask==1]
    
    # aggregate all
    fagg = np.hstack([op(fpixels, axis=0) for op in agg])
    
    return fagg 


class ItemAggregatePixelFeaturesPerField:
    
    def __init__(self, pixels_key='chip', add_revisits_deltas=True, add_band_deltas=True, agg = [np.mean]):
        self.add_revisits_deltas = add_revisits_deltas
        self.add_band_deltas = add_band_deltas
        self.agg = agg
        self.pixels_key = pixels_key
        
    def __call__(self, item: dict):
        
        pixels = item[self.pixels_key]
        field_ids = item['field_ids']

        fids = np.unique(field_ids)
        fids = fids[fids!=0]
        
        ffeatures = {}
        for fid in fids:
            feats = aggregate_pixels_features(
                            pixels, 
                            field_ids=field_ids, 
                            fid=fid, 
                            add_revisits_deltas=self.add_revisits_deltas, 
                            add_band_deltas=self.add_band_deltas, 
                            agg=self.agg
                    )        

            ffeatures[fid] = feats

        item[f'fields_{self.pixels_key}_features'] = ffeatures
        return item

class ItemAddFieldInfo:
    
    def __call__(self, item: dict):
        
        field_ids = item['field_ids']
        labels    = item['labels']

        fids = np.unique(field_ids)
        fids = fids[fids!=0]
        
        finfo = {}
        
        for fid in fids:
            finfo[fid] = {
                'pixel_area': np.sum(field_ids==fid),
                'chip_id': item['chip_id'],
                'label': int(np.round(np.mean(labels[field_ids==fid]),0))
            }
            
        item['fields_info'] = finfo
        
        return item