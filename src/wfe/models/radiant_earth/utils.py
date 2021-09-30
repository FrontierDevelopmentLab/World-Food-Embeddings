
import torch
import numpy as np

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
