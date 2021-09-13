
import torch
import numpy as np

def extract_fields(batch, padding=0, field_min_size=0, field_max_size=256**2):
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

            # get the coordinates of the field bounding box
            fidxs = torch.nonzero(f==fid)
            corner1 = fidxs.min(axis=0).values
            corner2 = fidxs.max(axis=0).values

            field_size = (corner2[0]-corner1[0])*(corner2[1]-corner1[1])

            if field_size<field_min_size or field_size>field_max_size:
                continue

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
            fm = f[corner1[0]:(corner2[0]+1), corner1[1]:(corner2[1]+1)] 
            lf = l[corner1[0]:(corner2[0]+1), corner1[1]:(corner2[1]+1)] 
            

            bfields.append( 
                { 
                    'field_content': fc,
                    'field_id': fid,
                    'label': l[f==fid].type(torch.float32).mean(),
                    'field_mask': fm,
                    'label_mask': lf

                }
            )
        batch['fields'].append(bfields)


    return batch