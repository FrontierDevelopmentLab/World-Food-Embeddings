
import torch
import numpy as np
from torch import nn
from wfe.utils import get_bbox_tensor, ElapsedTimes

times = ElapsedTimes()
T = torch.Tensor

def initialize_weights(m):
    if isinstance(m, nn.Conv2d):
        nn.init.xavier_normal_(m.weight.data, gain=nn.init.calculate_gain('relu'))
        if m.bias is not None:
            nn.init.constant_(m.bias.data, 0)
    elif isinstance(m, nn.BatchNorm1d):
        nn.init.constant_(m.weight.data, 1)
        nn.init.constant_(m.bias.data, 0)
    elif isinstance(m, nn.Linear):
        nn.init.xavier_normal_(m.weight.data, gain=nn.init.calculate_gain('relu'))
        nn.init.constant_(m.bias.data, 0)


def zeroone_weights(c):
    params = c.state_dict()
    bias = params['bias']
    weights = params['weight']
    bias[:] = 0
    weights[:] = 1
    c.load_state_dict(params)
    return c

def weights_mean(c):
    params = c.state_dict()
    bias = params['bias']
    weights = params['weight']
    return bias.mean(), weights.mean()

def iterfields_as_chip(batch, include_lonlat=False, 
                              include_field_mask=False,
                              max_fields=np.inf,
                              skip_probability=0):
    """
    iterates accross all fields in a batch
    """
    nfields = 0
    for cid,c,f,l,bb in zip(batch['chip_id'], batch['chip'], batch['field_ids'], batch['labels'], torch.stack(batch['bbox']).T):
        if nfields>max_fields: break
        bb = bb.view(-1,2)
        fids = torch.unique(f)
        fids = fids[torch.randperm(len(fids))]
        for fid in fids:
            if nfields>max_fields: break
            if fid==0: continue
            if np.random.random()<skip_probability: continue


            fidxs = f==fid
            cf = torch.zeros((16,12,256,256),dtype=torch.uint8, device=batch['chip'].device)
            cf[:] = 0
            cf[:,:,fidxs] = c[:,:,fidxs]

            label  = l[fidxs].type(torch.float32).mean().round()
            farea = fidxs.sum()

            r =  {
                   'field_as_chip': cf,  # [revs, bands, H, W] with all pixels outside the field set to zero
                   'chip': c,            # [revs, bands, H, W] the full chip
                   'field_id': fid,      # the field id
                   'label': label,       # the label of the field
                   'field_ids': f,       # [H, W] the field ids in this chip
                   'area': farea ,       # the number of pixels in this chip belonging to this field
                   'chip_id': cid        # the id of the chip
                  }


            # compute lonlat of field within chip
            if include_lonlat:
                where_fidxs = torch.nonzero(fidxs)
                c1 = where_fidxs.min(axis=0).values
                c2 = where_fidxs.max(axis=0).values   

                r['lonlat'] = bb[0] + (bb[1]-bb[0])*(c1+c2)/2/255

            if include_field_mask:
                fm = torch.zeros(f.shape)
                fm[fidxs] = 1                
                r['field_mask'] = fm   # [H,W] of 0s and 1s with the pixels of this field
            nfields += 1
            yield r


def iterfields(batch, padding=0, mode="list", field_min_size=0, field_max_size=256**2, asnumpy=False):
    assert mode in ['list', 'bbox']
    
    if mode=='list' and padding!=0:
        raise ValueError("'list' mode ignores padding, set padding=0")
    
    batch_len = len(batch['chip'])
    batch['fields'] = []
    
    for i in range(batch_len):
        f = batch['field_ids'][i]
        c = batch['chip'][i]
        l = batch['labels'][i]
        fids = torch.unique(f)
        fids = fids[fids!=0]

        bfields = []
        
        for fid in fids:
            
            field_size = (f==fid).sum()
            if field_size<field_min_size or field_size>field_max_size:
                continue
                
            # get the coordinates of the field bounding box
            fidxs = torch.nonzero(f==fid)
            corner1 = fidxs.min(axis=0).values
            corner2 = fidxs.max(axis=0).values                
                
            if mode == "bbox":

                # adjust bbox for padding
                corner1 -= padding
                corner2 += padding

                corner1[corner1<0]=0

                h,w = c.shape[-2:]
                if corner2[0]>h:
                    corner2[0]=h

                if corner2[1]>w:
                    corner2[1]=w

                # get the field bounding box
                cdims = range(len(c.shape))
                fc = c.permute(*cdims[::-1])
                fc = fc[corner1[1]:(corner2[1]+1), corner1[0]:(corner2[0]+1)]
                fc = fc.permute(*cdims[::-1])


            elif mode == "list":
                
                fc = c[:,:,f==fid]
                
            fm = f[corner1[0]:(corner2[0]+1), corner1[1]:(corner2[1]+1)] 
            lf = l[corner1[0]:(corner2[0]+1), corner1[1]:(corner2[1]+1)] 
            flabel  = l[f==fid].type(torch.float32).mean().round()

            if asnumpy:
                fid = int(fid.cpu().detach().numpy())
                flabel = int(flabel.cpu().detach().numpy())
                fc = fc.cpu().detach().numpy().astype(int)
                fm = fm.cpu().detach().numpy().astype(int)
                
            r = { 
                    'pixels': fc,
                    'chip_id': batch['chip_id'][i],
                    'field_id': fid,
                    'label': flabel,
                    'mask': fm,

                }
            
            yield r

def extract_fields(batch, padding=0, field_min_size=0, field_max_size=256**2):
    return [i for i in iterfields(batch, padding, field_min_size, field_max_size)]
