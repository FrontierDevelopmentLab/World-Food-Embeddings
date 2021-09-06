from wfe.models.unet.unet_parts import *
from torch import nn, Tensor
from wfe.models.xblock.xblock import XBlockWFE
from pytorch_lightning import LightningModule
import numpy as np
from argparse import ArgumentParser
import pickle

def load_model(model_args_path, model_path):

    with open(model_args_path, "rb") as f:
        args1, args2 = pickle.load(f)

    model = eval(f"{args2['remodel_class']}(**args1, **args2)")
    model.load_state_dict(torch.load(model_path))
    return model

class RadiantEarth_XBlock_Base(LightningModule):
    def __init__(
            self, n_channels=8*13, chip_size=256, 
            embedding_size = 128, 
            transition_fc_dim = 128,
            xblock_channels = 64,
            xblock_out_channels = 64,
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
        ).shape[1]
        
        self.fc1  = nn.Linear(self.xblock_output_size, self.transition_fc_dim)
        self.fc2  = nn.Linear(self.transition_fc_dim, self.embedding_size)
        self.nandetected = False

    def get_xblock_config(self):
        raise NotImplementedError

    def params_summary(self):
        xparams = [i.cpu().detach().numpy() for i in self.xblock_encoder.parameters()]
        fc1params = [i.cpu().detach().numpy() for i in self.fc1.parameters()]
        fc2params = [i.cpu().detach().numpy() for i in self.fc2.parameters()]

        sxparams   = [np.sum(i) for i in xparams]
        sfc1params = [np.sum(i) for i in fc1params]
        sfc2params = [np.sum(i) for i in fc2params]


        params = {"xparams": sxparams, "fc1params": sfc1params, "fc2params": sfc2params}
        return params

    def forward(self, x):
        # x shape is [batch_size, channels, H, W]
        x = self.xblock_encoder(x)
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
        #self.w[0] = 0

        self.loss_fn = torch.nn.CrossEntropyLoss(weight=self.w)
    
    def get_xblock_config(self):
        return dict(
            in_channels=self.n_channels,
            out_channels=10, # number of classes
            bypass_channels=3*self.xblock_channels//4,
            stem_channels=self.xblock_channels,
            block_channels=[self.xblock_channels]*5,
            block_n_channels=self.xblock_channels//2,
            pool=None,
            flatten=False,
        )    
    
    def compute_loss(self, batch, batch_idx):
        
        # arrange all timesteps and bands as bands
        blen, tlen, clen, ylen, xlen = batch['chip'].shape
        x = batch['chip'].reshape(blen, tlen*clen, ylen, xlen)

        x = x.type(torch.float32)
        x = (x - x.min())/(x.max() - x.min())

        labels = batch['labels'].type(torch.long)

        xout = self.xblock_encoder(x)   
        loss = self.loss_fn(xout, labels)

        wsums = np.r_[[i.sum().cpu().detach().numpy() for i in self.xblock_encoder.parameters()]]

        return {'loss': loss}