from wfe.models.unet.unet_parts import *
from torch import nn, Tensor
from wfe.models.unet.unet_model import UNet
from pytorch_lightning import LightningModule
import numpy as np
from argparse import ArgumentParser
import pickle

def load_model(model_args_path, model_path, map_location=None):

    with open(model_args_path, "rb") as f:
        args1, args2 = pickle.load(f)

    classname = args2['remodel_class']
    if classname.startswith("unetre."):
        classname = classname[7:]

    model = eval(f"{classname}(**args1, **args2)")
    model.load_state_dict(torch.load(model_path, map_location=map_location))
    return model

class RadiantEarth_Unet_Base(LightningModule):
    def __init__(
            self, n_channels=8*13, chip_size=256, 
            learning_rate = 0.03,
            momentum = 0.9,
            weight_decay = 1e-5,
            *args,
            **kwargs
        ):
        super().__init__()
        self.save_hyperparameters()

        self.n_channels = n_channels
        self.chip_size = chip_size

        self.unet = UNet(n_channels = self.n_channels, n_classes=10)

        self.nandetected = False

    def params_summary(self):
        uparams = [i.cpu().detach().numpy() for i in self.unet.parameters()]
        suparams   = [np.sum(i) for i in xparams]

        params = {"unet_params_sums": suparams}
        return params

    def forward(self, x):
        return self.unet(x)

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


class RadiantEarth_Unet_TimeseriesAsChannels(RadiantEarth_Unet_Base):
    
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # for loss, class 0 does not count
        self.w = torch.ones(10)
        self.w[0] = 0
        self.loss_fn = torch.nn.CrossEntropyLoss(weight=self.w)    
        assert self.n_channels == 104

    def compute_loss(self, batch, batch_idx):
        
        # arrange all timesteps and bands as bands
        blen, tlen, clen, ylen, xlen = batch['chip'].shape
        x = batch['chip'].reshape(blen, tlen*clen, ylen, xlen)

        labels = batch['labels'].type(torch.long)

        xout = self(x)   
        loss = self.loss_fn(xout, labels)

        return {'loss': loss}
