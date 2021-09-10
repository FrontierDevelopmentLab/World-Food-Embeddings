from wfe.models.unet.unet_parts import *
from torch import nn, Tensor
from wfe.models.xblock.xblock import XBlockWFE
from pytorch_lightning import LightningModule
import numpy as np
from argparse import ArgumentParser
import pickle

def load_model(model_args_path, model_path, map_location=None):

    with open(model_args_path, "rb") as f:
        args1, args2 = pickle.load(f)

    classname = args2['remodel_class']
    if classname.startswith("xblockre."):
        classname = classname[9:]

    model = eval(f"{classname}(**args1, **args2)")
    model.load_state_dict(torch.load(model_path, map_location=map_location))
    return model

class RadiantEarth_XBlock_Base(LightningModule):
    def __init__(
            self, n_channels=8*13, chip_size=256, 
            embedding_size = 128, 
            transition_fc_dim = 128,
            xblock_channels = 64,
            xblock_out_channels = 64,
            xblock_nblocks = 5,
            learning_rate = 0.03,
            momentum = 0.9,
            weight_decay = 1e-5,
            weight_pclass = 1,
            weight_losspos = 1,
            weight_lossneg = 1,
            normalize_embedding = False,
            *args,
            **kwargs
        ):
        super().__init__()
        self.save_hyperparameters()

        self.n_channels = n_channels
        self.chip_size = chip_size
        self.embedding_size = embedding_size
        self.transition_fc_dim = transition_fc_dim
        self.weight_pclass = weight_pclass
        self.weight_losspos = weight_losspos
        self.weight_lossneg = weight_lossneg
        self.xblock_channels = xblock_channels
        self.xblock_out_channels = xblock_out_channels
        self.xblock_nblocks = xblock_nblocks
        self.normalize_embedding = normalize_embedding

        self.xblock_config = self.get_xblock_config()
        self.xblock_encoder = XBlockWFE(**self.xblock_config)

        self.activation = nn.ReLU(inplace=True)
        self.embeddings_activation = nn.Sigmoid()

        # run sample data through the encoder to get its output shape
        self.xblock_output_size = self.xblock_encoder(
            torch.Tensor(
                np.random.random(
                    [1,self.n_channels,self.chip_size,self.chip_size]
                )
            )
        )

        self.xblock_output_size = self.xblock_output_size.view(1,-1).shape[1]
        self.fc1  = nn.Linear(self.xblock_output_size, self.transition_fc_dim)
        self.fc2  = nn.Linear(self.transition_fc_dim, self.embedding_size)
        self.nandetected = False

    def get_xblock_config(self):
        raise NotImplementedError

    def params_summary(self):
        xparams = [i.cpu().detach().numpy() for i in self.xblock_encoder.parameters()]
        sxparams   = [np.sum(i) for i in xparams]

        params = {"xparams": sxparams}
        return params

    def forward(self, x):
        # x shape is [batch_size, channels, H, W]
        x = self.xblock_encoder(x)
        x = x.view(len(x),-1) # make sure it is flattened
        x = self.fc1(x)
        x = self.activation(x)
        x = self.fc2(x)
        x = self.embeddings_activation(x)

        # normalize output to len 1
        if self.normalize_embedding:
            x = x/(1e-7+torch.linalg.norm(x, dim=1).reshape(-1,1))        
        return x

    def compute_loss(self, batch, batch_idx):
        raise NonImplementedError()

    def step(self, batch, batch_idx):
        loss_dict = self.compute_loss(batch, batch_idx)
        if torch.isnan(loss_dict['loss']):

            print ("------ detected nan loss saving model and inputs -------------")
            torch.save(self.state_dict(), "/tmp/model.dict")
            torch.save(batch, "/tmp/batch")
            print ("--------------------------------------------------------------")

            # force fail
            raise ValueError("detected null loss")

        return loss_dict

    def training_step(self, batch, batch_idx):

        loss_dict = self.step(batch, batch_idx)
        loss = loss_dict['loss']

        loss_dict = {f'train/{k}':v for k,v in loss_dict.items()}
        self.log_dict(loss_dict, on_step=True, on_epoch=False, prog_bar=True)        

        if self.global_step%100 == 0:
            print ("xsaving to", self.trainer.step_checkpoint_model_path)
            torch.save(self.state_dict(), self.trainer.step_checkpoint_model_path)
                                    
        return loss

    def validation_step(self, batch, batch_idx):

        loss_dict = self.step(batch, batch_idx)
        loss = loss_dict['loss']

        loss_dict = {f'val/{k}':v for k,v in loss_dict.items()}
        self.log_dict(loss_dict, on_step=True, on_epoch=False, prog_bar=True)        
        return loss

    def configure_optimizers(self):

        optimizer = torch.optim.SGD(
            self.parameters(),
            self.hparams.learning_rate,
            momentum=self.hparams.momentum,
            weight_decay=self.hparams.weight_decay,
        )
        return optimizer

    @staticmethod
    def add_model_specific_args(parent_parser):

        # whatever is not on this list can be specified through 'other_args' string json
        parser = ArgumentParser(parents=[parent_parser], add_help=False)
        parser.add_argument('--n_channels', type=int, default=13*8)
        parser.add_argument('--chip_size', type=int, default=256)
        parser.add_argument('--learning_rate', type=float, default=0.03)
        parser.add_argument('--momentum', type=float, default=0.9)
        parser.add_argument('--weight_decay', type=float, default=1e-4)
        parser.add_argument('--embedding_size', type=int, default=256)
        parser.add_argument('--xblock_channels', type=int, default=64)
        parser.add_argument('--xblock_nblocks', type=int, default=5)
        parser.add_argument('--xblock_out_channels', type=int, default=64)
        parser.add_argument('--transition_fc_dim', type=int, default=128)
        parser.add_argument('--normalize_embedding', type=bool, default=False)
        return parser


dotp = lambda x,y: torch.matmul(x,y)
pdistance = lambda x,y: torch.mean(torch.abs(x-y))
psim      = lambda x,y: 1-pdistance(x,y)
psdistance = lambda x,y: torch.mean((x-y)**2)
pssim      = lambda x,y: 1-psdistance(x,y)
#esim = lambda x,y: torch.mean((torch.exp(-torch.abs(x-y))))
#edistance = lambda x,y: 1-esim(x,y)

def pairwise_op(qe0, qe1=None, op=dotp):
    n0 = len(qe0)
    if qe1 is None:
        return torch.stack([op(qe0[i],qe0[j]) for i in range(n0) for j in range(i)])
    n1 = len(qe1)
    return torch.stack([op(qe0[i],qe1[j]) for i in range(n0) for j in range(n1)])


class RadiantEarth_XBlock_Segmenter(RadiantEarth_XBlock_Base):
    
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        
        # for loss, class 0 does not count
        self.w = torch.ones(10)
        self.w[0] = 0

        self.loss_fn = torch.nn.CrossEntropyLoss(weight=self.w)
        assert self.n_channels == 13*8
    
    def get_xblock_config(self):
        return dict(
            in_channels=self.n_channels,
            out_channels=10, # number of classes
            bypass_channels=3*self.xblock_channels//4,
            stem_channels=self.xblock_channels,
            block_channels=[self.xblock_channels]*self.xblock_nblocks,
            block_n_channels=self.xblock_channels//2,
            pool=None,
            flatten=False,
        )    
    
    def compute_loss(self, batch, batch_idx):
        
        # arrange all timesteps and bands as bands
        blen, tlen, clen, ylen, xlen = batch['chip'].shape
        x = batch['chip'].reshape(blen, tlen*clen, ylen, xlen)

        labels = batch['labels'].type(torch.long)

        xout = self.xblock_encoder(x)   
        loss = self.loss_fn(xout, labels)

        return {'loss': loss}


class RadiantEarth_XBlock_FieldTimeseriesClassifier(RadiantEarth_XBlock_Base):
    
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        
        self.loss_fn = torch.nn.CrossEntropyLoss()
        assert self.n_channels == 13*8

        self.fc1  = nn.Linear(self.xblock_out_channels, self.transition_fc_dim)
        self.fc2  = nn.Linear(self.transition_fc_dim, 9)
        self.nandetected = False
        self.activation = nn.ReLU(inplace=True)

    def get_xblock_config(self):
        return dict(
            in_channels=self.n_channels,
            out_channels=self.xblock_out_channels, # number of classes
            bypass_channels=3*self.xblock_channels//4,
            stem_channels=self.xblock_channels,
            block_channels=[self.xblock_channels]*self.xblock_nblocks,
            block_n_channels=self.xblock_channels//2,
            pool=None,
            flatten=False,
        )    
    
    def forward(self, chip, field_ids, labels=None):
        """ args are elements of a batch """

        if len(chip.shape)==5:
            blen, tlen, clen, ylen, xlen = chip.shape
            chip = chip.reshape(blen, tlen*clen, ylen, xlen)

        field_embeddings = []
        field_labels     = []
        
        # pass each field through the xblock encoder and average its pixel 
        # embeddings to obtain a single vector embedding for each field
        for i in range(len(chip)):
            f = field_ids[i]
            c = chip[i]
            l = labels[i]

            fids = torch.unique(f)
            fids = fids[fids!=0]

            for fid in fids:

                # get the coordinates of the field bounding box
                fidxs = torch.nonzero(f==fid)
                corner1 = fidxs.min(axis=0).values
                corner2 = fidxs.max(axis=0).values
                
                # get the field bounding box and pass it through the encoder
                fc = c[None, :, corner1[0]:(corner2[0]+1), corner1[1]:(corner2[1]+1)]

                # skip very small fields
                if fc.shape[2]<4 or fc.shape[3]<4:
                    continue
                fout = self.xblock_encoder(fc)
                
                # TODO: average only pixels from the field (not the entire bounding box)
                fout = fout.mean(axis=(2,3))[0]

                field_embeddings.append(fout)
                if labels is not None:
                    # get the field label (should all be the same, a non int mean would signal inconsistencies)
                    field_labels.append(l[f==fid].type(torch.float32).mean())

        field_embeddings = torch.stack(field_embeddings)
        
        x = self.fc1(field_embeddings)
        x = self.activation(x)
        logits= self.fc2(x)
        
        if labels is not None:
            labels = torch.stack(field_labels).type(torch.long) - 1
            labels[labels<0] = 0
            return logits, labels
        else:
            return logits


    def compute_loss(self, batch, idx):        

        logits, labels = self(batch['chip'], 
                              batch['field_ids'], 
                              batch['labels'])        

        loss = self.loss_fn(logits, labels)
        return {'loss': loss}

class RadiantEarth_XBlock_Segmenter_Revisits(RadiantEarth_XBlock_Base):
    
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        
        # for loss, class 0 does not count
        self.w = torch.ones(10)
        self.w[0] = 0

        self.loss_fn = torch.nn.CrossEntropyLoss(weight=self.w)

        assert self.n_channels == 13, "only 13 channels allowed in a revisit encoding"
    
    def get_xblock_config(self):
        return dict(
            in_channels=self.n_channels,
            out_channels=10, # number of classes
            bypass_channels=3*self.xblock_channels//4,
            stem_channels=self.xblock_channels,
            block_channels=[self.xblock_channels]*self.xblock_nblocks,
            block_n_channels=self.xblock_channels//2,
            pool=None,
            flatten=False,
        )    
    
    def compute_loss(self, batch, batch_idx):
        
        # forward all revisits in the batch
        blen, tlen, clen, ylen, xlen = batch['chip'].shape
        x = batch['chip'].reshape(blen*tlen, clen, ylen, xlen)
        xout = self.xblock_encoder(x)
        xout = xout.reshape(blen, tlen, *xout.shape[1:])

        # all predicted segmentation masks for revisits in the same chip
        # must predict the same labels  
        loss = 0
        for i in range(len(xout)):
            xi = xout[i]
            li = batch['labels'][i].repeat(len(xi),1,1).type(torch.long)
            loss += self.loss_fn(xi, li)
            
        loss /= len(xout)

        return {'loss': loss}


class RadiantEarth_XBlock_Segmenter_FieldAccuracyLoss(RadiantEarth_XBlock_Base):
    def get_xblock_config(self):
        return dict(
            in_channels=self.n_channels,
            out_channels=10, # number of classes
            bypass_channels=3*self.xblock_channels//4,
            stem_channels=self.xblock_channels,
            block_channels=[self.xblock_channels]*self.xblock_nblocks,
            block_n_channels=self.xblock_channels//2,
            pool=None,
            flatten=False,
        )    
    
    def compute_loss(self, batch, batch_idx):
        
        # arrange all timesteps and bands as bands
        blen, tlen, clen, ylen, xlen = batch['chip'].shape
        c = batch['chip'].reshape(blen, tlen*clen, ylen, xlen)
        f = batch['field_ids']
        l = batch['labels']

        c = c.type(torch.float32)
        c = (c - c.min())/(c.max() - c.min())

        x = self.xblock_encoder(c)

        # field accuracy across all batches
        field_preds = []

        for i in range (len(x)):
            xi = x[i].argmax(axis=0)
            fi = f[i]
            li = l[i]
            
            for fid in fi.unique():
                field_preds.append(torch.bincount(xi[fi==fid]).argmax() == li[fi==fid][0])
            
        field_accuracy = torch.mean(torch.stack(field_preds).type(torch.float32))
        loss = 1 - field_accuracy
        loss.requires_grad = True

        return {'loss': loss}


class RadiantEarth_XBlock_IntraTimeStepSimilarity(RadiantEarth_XBlock_Base):
    
    def __init__(self, quantiles_to_separate, *args, **kwargs):
        """
        quantiles_to_separate: list of intervals for quantiles, 
                               for example "0,10::90,100" or "0,10::40,60::90,100"
        """

        super().__init__(*args, **kwargs)

        def parse_quantile_intervals(qs):
            try:
                r = [np.r_[[int(j) for j in i.split(",")]] for i in qs.split("::")]
                assert np.alltrue([len(i)==2 for i in r]), "invalid quantile intervals spec"
                return r
            except:
                raise ValueError("invalid quantile intervals spec")

        self.arg_qntls = parse_quantile_intervals(quantiles_to_separate)   


    def get_xblock_config(self):
        return dict(
            in_channels=self.n_channels,
            out_channels=self.xblock_out_channels, 
            bypass_channels=3*self.xblock_channels//4,
            stem_channels=self.xblock_channels,
            block_channels=[self.xblock_channels]*self.xblock_nblocks,
            block_n_channels=self.xblock_channels//2,
            pool=None,
            flatten=False,
        )    
    
    def compute_loss(self, batch, batch_idx):
        # assumes batch shape: [batch_size, timesteps, bands, H, W]
        qbatch = batch['chip']

        pdiffs = torch.Tensor(np.zeros(len(self.arg_qntls))).to(qbatch.device)
        batch_size = len(qbatch)
        for q in qbatch:        
            q = q.type(torch.float32)

            qmax, qmin = q.max(), q.min()
            if qmax-qmin<1e-5:
                # consider invalid batches when there is no significant values
                batch_size -= 1
                continue

            q = (q - qmin)/(qmax - qmin)            

            # get the embeddings
            qe =  self.forward(q)
            # compute distance among all timesteps
            qqdot = pairwise_op(qe, op=pssim)

            # compute the percentile range in each quantile interval
            batch_pdiffs = []
            for qi in self.arg_qntls:
                batch_pctls = torch.quantile(qqdot, torch.Tensor(qi/100,).to(qqdot.device))
                batch_pdiffs.append(batch_pctls[1]-batch_pctls[0])
            pdiffs += torch.stack(batch_pdiffs)    
        
        if batch_size == 0:
            # in case no chips in this batch are valid
            loss = 0
        else:
            # average the quantile differences in the batch
            pdiffs /= batch_size
            # we want the diff in each quantile interval as large as possible 
            #loss = 1 - torch.prod(pdiffs)
            loss = len(pdiffs) - torch.sum(pdiffs)

        rloss = {f"pdiff_{k}":v for k,v in zip(self.arg_qntls, pdiffs)}
        rloss['loss'] = loss
        return rloss