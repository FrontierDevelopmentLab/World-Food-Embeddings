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
    state_dict = torch.load(model_path, map_location=map_location)
    
    if 'state_dict' in state_dict.keys():
        state_dict = state_dict['state_dict']
        
    missing_keys, unexpected_keys = model.load_state_dict(state_dict, strict=False)

    if len(missing_keys)>0:
        print ("missing keys", missing_keys)
    if len(unexpected_keys)>0:
        print ("unexpected keys", unexpected_keys)
    return model


sim_dotp   = lambda x,y: torch.matmul(x,y)
pdistance  = lambda x,y: torch.mean(torch.abs(x-y))
sim_abs    = lambda x,y: 1-pdistance(x,y)
psdistance = lambda x,y: torch.mean((x-y)**2)
sim_eucl   = lambda x,y: 1-psdistance(x,y)

class RadiantEarth_XBlock_Base(LightningModule):
    def __init__(
            self,
            *args,
            **kwargs
        ):
        super().__init__()
        self.save_hyperparameters()

        self.xblock_config = self.get_xblock_config()
        self.xblock_encoder = XBlockWFE(**self.xblock_config)

        self.activation = nn.ReLU(inplace=True)
        self.embeddings_activation = nn.Sigmoid()

        self.sim_fn = sim_abs
        if self.hparams.similarity_fn == 'eucl':
            self.sim_fn = sim_eucl
        elif self.hparams.similarity_fn == "dotp":
            self.sim_fn = sim_dotp

        # run sample data through the encoder to get its output shape
        self.xblock_output_size = self.xblock_encoder(
            torch.Tensor(
                np.random.random(
                    [1,self.hparams.n_channels,self.hparams.chip_size,self.hparams.chip_size]
                )
            )
        )

        self.xblock_output_size = self.xblock_output_size.view(1,-1).shape[1]
        self.fc1  = nn.Linear(self.xblock_output_size, self.hparams.transition_fc_dim)
        self.fc2  = nn.Linear(self.hparams.transition_fc_dim, self.hparams.embedding_size)
        self.nandetected = False

    def get_xblock_config(self):
        return dict(
            in_channels=self.hparams.n_channels,
            out_channels=self.hparams.xblock_out_channels, # number of classes
            bypass_channels=3*self.hparams.xblock_channels//4,
            stem_channels=self.hparams.xblock_channels,
            block_channels=[self.hparams.xblock_channels]*self.hparams.xblock_nblocks,
            block_n_channels=self.hparams.xblock_channels//2,
            pool=None,
            flatten=False,
        )  

    def params_summary(self):
        xparams = [i.cpu().detach().numpy() for i in self.xblock_encoder.parameters()]
        sxparams   = [np.sum(i) for i in xparams]

        params = {"xparams": sxparams}
        return params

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

        """
        if self.global_step%100 == 0:
            print ("xsaving to", self.trainer.step_checkpoint_model_path)
            torch.save(self.state_dict(), self.trainer.step_checkpoint_model_path)
        """

        return loss

    def validation_step(self, batch, batch_idx):

        loss_dict = self.step(batch, batch_idx)
        loss = loss_dict['loss']

        loss_dict = {f'val/{k}':v for k,v in loss_dict.items()}
        self.log_dict(loss_dict, on_step=True, on_epoch=False, prog_bar=True)        
        return loss

    def configure_optimizers(self):

        if self.hparams.optimizer=="sgd":
            optimizer = torch.optim.SGD(
                self.parameters(),
                self.hparams.learning_rate,
                momentum=self.hparams.momentum,
                weight_decay=self.hparams.weight_decay,
            )
        elif self.hparams.optimizer=="adam":
            optimizer = torch.optim.AdamW(
                self.parameters(),
                self.hparams.learning_rate,
                weight_decay=self.hparams.weight_decay,
            )

        else:
            raise ValueError("unknown optimizer "+self.hparams.optimizer)
        return optimizer

    @staticmethod
    def add_model_specific_args(parent_parser):

        # whatever is not on this list can be specified through 'other_args' string json
        parser = ArgumentParser(parents=[parent_parser], add_help=False)
        parser.add_argument('--learning_rate', type=float, default=0.03)
        parser.add_argument('--momentum', type=float, default=0.9)
        parser.add_argument('--weight_decay', type=float, default=1e-4)
        parser.add_argument('--optimizer', type=str, default="adam")

        parser.add_argument('--n_channels', type=int, default=13*16)
        parser.add_argument('--chip_size', type=int, default=256)
        parser.add_argument('--embedding_size', type=int, default=256)
        parser.add_argument('--xblock_channels', type=int, default=64)
        parser.add_argument('--xblock_nblocks', type=int, default=5)
        parser.add_argument('--xblock_out_channels', type=int, default=64)
        parser.add_argument('--transition_fc_dim', type=int, default=128)
        parser.add_argument('--normalize_embedding', type=bool, default=False)
        parser.add_argument('--similarity_fn', type=str, default="abs", choices=['abs', 'eucl', 'dotp'])
        return parser



def pairwise_op(qe0, qe1=None, op=sim_dotp):
    n0 = len(qe0)
    if qe1 is None:
        return torch.stack([op(qe0[i],qe0[j]) for i in range(n0) for j in range(i)])
    n1 = len(qe1)
    return torch.stack([op(qe0[i],qe1[j]) for i in range(n0) for j in range(n1)])

class RadiantEarth_XBlock_Unsupervised(RadiantEarth_XBlock_Base):

    def forward(self, x):
        # x shape is [batch_size, channels, H, W]
        x = self.xblock_encoder(x)
        x = x.view(len(x),-1) # make sure it is flattened
        x = self.fc1(x)
        x = self.activation(x)
        x = self.fc2(x)
        x = self.embeddings_activation(x)

        # normalize output to len 1
        if self.hparams.normalize_embedding:
            x = x/(1e-7+torch.linalg.norm(x, dim=1).reshape(-1,1))        
        return x

    def compute_loss(self, batch, batch_idx):

        blen, tlen, clen, ylen, xlen = batch['chip'].shape
        x = [self(batch['chip'][i].type(torch.float32)) for i in range(blen)]

        neg = torch.mean(torch.stack([torch.mean(pairwise_op(x[i],x[j], op=self.sim_fn)) \
                                      for i in range(len(x)) for j in range(i) ]))

        pos = torch.mean(torch.stack([torch.mean(pairwise_op(x[i], op=self.sim_fn)) \
                                      for i in range(len(x))]))


        # compute per field variance -----------------
        mean_variance_per_field = []

        blen = len(batch['chip'])

        for j in range(blen):
            f = batch['field_ids'][j]
            x = self.xblock_encoder(batch['chip'][j].type(torch.float32))

            for i in torch.unique(f):
                if i == 0:
                    continue

                v = x.permute(2,3,0,1)[f==i].view(-1, x.shape[0]*x.shape[1]).std(axis=0).mean()   
                if not torch.isnan(v):
                    mean_variance_per_field.append(v)
        fvar_loss = torch.mean(torch.stack(mean_variance_per_field))
        # -----------------------------------------

        loss = 2 + neg - pos + fvar_loss
        
        return {'loss': loss, 'neg': neg, 'pos': pos, 'fvar_loss': fvar_loss}



class RadiantEarth_XBlock_PixelsUnsupervised(RadiantEarth_XBlock_Base):

    def forward(self, x):
        # x shape is [batch_size, channels, H, W]
        x = self.xblock_encoder(x)

        # normalize output to len 1
        if self.hparams.normalize_embedding:
            x = x.permute(2,3,0,1)
            x = x/(torch.sqrt((x**2).sum(axis=-1))[:,:,:,None] + 1e-5)
            x = x.permute(2,3,0,1)

        return x

    def compute_loss(self, batch, batch_idx):

        blen, tlen, clen, ylen, xlen = batch['chip'].shape


        # compute per field variance of the embeddings
        mean_variance_per_field = []

        blen = len(batch['chip'])

        bx = [self(batch['chip'][j].type(torch.float32)) for j in range(blen)]

        for j in range(blen):
            f = batch['field_ids'][j]
            x = bx[j]

            for i in torch.unique(f):
                if i == 0:
                    continue

                v = x.permute(2,3,0,1)[f==i].view(-1, x.shape[0]*x.shape[1]).std(axis=0).mean()   
                if not torch.isnan(v):
                    mean_variance_per_field.append(v)
        fvar = torch.mean(torch.stack(mean_variance_per_field))

        # compute variance of the embeddings accross the whole chip
        cvar = x.permute(2,3,0,1).view(-1, x.shape[0]*x.shape[1]).std(axis=0).mean()   

        # we want intra field variance to be low and global chip variance to be high
        loss = 2 - cvar + fvar
        
        return {'loss': loss, 'fvar': fvar, 'cvar': cvar}


class RadiantEarth_XBlock_FieldEmbeddings(RadiantEarth_XBlock_Base):
           
    def forward_pixels_embeddings_for_fields(self, x, field_ids):
        
        fids = torch.unique(field_ids)
        fids = fids[fids!=0]    
        
        fembs = []
        
        for fid in fids:

            # make the field mask
            fm = field_ids.clone().type(torch.float32)
            fm[fm!=fid] = 0
            fm[fm==fid] = 1

            # propage the masked chip through the fc layers
            fx = x*fm                   # set to zero pixels not in the field
            fx = fx.view(len(fx),-1)    # make sure it is flattened
            fx = self.fc1(fx)/fm.mean() # compensate for zeroed pixels (like dropout)
            fx = self.activation(fx)
            fx = self.fc2(fx)
            fx = self.embeddings_activation(fx)
            fx = fx/torch.sqrt((fx**2).sum(axis=1).view(-1,1)+1e-7) # normalize to magnitude 1
            fembs.append(fx)

        fembs = torch.stack(fembs)
        return fids, fembs

    def neighbours_similarity(self, fx):

        # compute similarity (dotp) among embeddings of all revisits
        fx_dotp = torch.matmul(fx, fx.T)

        # separate between neighbor months and non-neighbor
        neighbours_similarity = []
        distants_similarity = []
        for i in range(len(fx_dotp)):
            for j in range(i):
                if np.abs(i-j)<=self.hparams.neighbour_months:
                    neighbours_similarity.append(fx_dotp[i,j])
                else:
                    distants_similarity.append(fx_dotp[i,j])
                    
        return torch.stack(neighbours_similarity).mean(),\
               torch.stack(distants_similarity).mean()


    def compute_loss(self, batch, batch_idx):
        chip = batch['chip']
        field_ids = batch['field_ids']
        
        nns, dds = [], []

        for i in range(len(chip)):
            # get pixel embeddings
            x = self.xblock_encoder(chip[i].type(torch.float32))
            
            # get the embeddings of all fields in this chip
            _,fembs = self.forward_pixels_embeddings_for_fields(x,  field_ids[i] )

            # compute similarity of neighbour and distant months
            for femb in fembs:
                nn,dd = self.neighbours_similarity(femb)
                nns.append(nn)
                dds.append(dd)
                
        nn_sims = torch.stack(nns).mean()
        dd_sims = torch.stack(dds).mean()
        
        loss = dd_sims - nn_sims
        
        return {'loss': loss, 'nn_sims': nn_sims, 'dd_sims': dd_sims}

    @classmethod
    def add_model_specific_args(cls, parent_parser):

        parent_parser = super().add_model_specific_args(parent_parser)
        parser = ArgumentParser(parents=[parent_parser], add_help=False)
        parser.add_argument('--neighbour_months', type=int, default=2)
        return parser

class RadiantEarth_XBlock_FieldEmbeddings_SupervisedClassifier(RadiantEarth_XBlock_FieldEmbeddings):
    
    def __init__(self, *args, **kwargs):

        super().__init__(*args, **kwargs)
        
        self.cc1 = nn.Conv1d(16, 32, kernel_size=3, padding=1)
        self.cc2 = nn.Conv1d(32, 64, kernel_size=3, padding=1)
        self.cc3 = nn.Conv1d(64, 32, kernel_size=3, padding=1)
        self.cc4 = nn.Conv1d(32, 1, kernel_size=3, padding=1)
        self.fcx1 = nn.Linear(self.hparams.embedding_size, 128)
        self.fcx2 = nn.Linear(128, 128)
        self.fcx3 = nn.Linear(128, 9)

        self.loss_fn = torch.nn.CrossEntropyLoss()

    def get_field_labels(self, field_ids, labels ):

        fids = torch.unique(field_ids)
        fids = fids[fids!=0]    

        tlabels = labels.type(torch.float32)
        
        flabels = []

        for fid in fids:
            flabels.append(torch.mean(tlabels[field_ids==fid]))
        
        return fids, torch.round(torch.stack(flabels)).type(torch.long)

    def forward(self, x, field_ids):

        fids, fembs = self.forward_pixels_embeddings_for_fields(x, field_ids)

        xe = self.cc1(fembs)
        xe = self.activation(xe)
        xe = self.cc2(xe)
        xe = self.activation(xe)
        xe = self.cc3(xe)
        xe = self.activation(xe)
        xe = self.cc4(xe)
        xe = self.activation(xe)
        xe = xe.view(-1, xe.shape[-1])
        xe = self.fcx1(xe)
        xe = self.activation(xe)
        xe = self.fcx2(xe)
        xe = self.activation(xe)
        logits = self.fcx3(xe)
        
        return fids, logits

    def compute_loss(self, batch, batch_idx):
        
        blen = len(batch['chip'])
        c = batch['chip'].type(torch.float32)
        f = batch['field_ids']
        l = batch['labels']    
        
        loss = 0
        
        for idx in range(blen):
            x = [self.xblock_encoder(c[i]) for i in range(blen)]        
            
            lfids, flabels = self.get_field_labels( f[idx], l[idx])
            
            ffids, flogits = self(x[idx], f[idx])
            
            # verify labels and embeddings are lined up
            assert torch.all(ffids==lfids)        
            
            loss += self.loss_fn(flogits, flabels-1)
            
        loss /= blen
        
        return {'loss': loss}


class RadiantEarth_XBlock_Segmenter(RadiantEarth_XBlock_Base):
    
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        
        # for loss, class 0 does not count
        self.w = torch.ones(10)
        self.w[0] = 0

        self.loss_fn = torch.nn.CrossEntropyLoss(weight=self.w)
        assert self.hparams.n_channels == 12*16
    
    def get_xblock_config(self):

        conf = super().get_xblock_config()
        conf['out_channels'] = 10

        return conf

    def compute_loss(self, batch, batch_idx):
        
        # arrange all timesteps and bands as bands
        blen, tlen, clen, ylen, xlen = batch['chip'].shape
        x = batch['chip'].reshape(blen, tlen*clen, ylen, xlen)

        labels = batch['labels'].type(torch.long)

        xout = self.xblock_encoder(x)   
        loss = self.loss_fn(xout, labels)

        return {'loss': loss}


class RadiantEarth_XBlock_Segmenter_Revisits(RadiantEarth_XBlock_Base):
    
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        
        # for loss, class 0 does not count
        self.w = torch.ones(10)
        self.w[0] = 0

        self.loss_fn = torch.nn.CrossEntropyLoss(weight=self.w)

        assert self.hparams.n_channels == 12, "only 13 channels allowed in a revisit encoding"
    
    def get_xblock_config(self):

        conf = super().get_xblock_config()
        conf['out_channels'] = 10

        return conf
 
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

        conf = super().get_xblock_config()
        conf['out_channels'] = 10

        return conf  
    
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
    
    def __init__(self, *args, **kwargs):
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

        self.arg_qntls = parse_quantile_intervals(self.hparams.quantiles_to_separate)   


    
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
            qqdot = pairwise_op(qe, op=self.sim_fn)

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


    @classmethod
    def add_model_specific_args(cls, parent_parser):

        parent_parser = super().add_model_specific_args(parent_parser)

        # whatever is not on this list can be specified through 'other_args' string json
        parser = ArgumentParser(parents=[parent_parser], add_help=False)
        parser.add_argument('--quantiles_to_separate', type=str, default="0,10::90,100")