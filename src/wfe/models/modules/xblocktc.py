from wfe.models.unet.unet_parts import *
from torch import nn, Tensor
from wfe.models.xblock.xblock import XBlockWFE
from pytorch_lightning import LightningModule
import numpy as np
from argparse import ArgumentParser

class XBlock_TimestepClassifier(LightningModule):
    def __init__(
            self, n_channels, chip_size, 
            embedding_size = 128, 
            transition_fc_dim = 128,
            tclassifier_numlayers  = 3,
            tclassifier_layersize  = 512,
            tclassifier_numclasses = 10,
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
        self.embedding_size = embedding_size
        self.transition_fc_dim = transition_fc_dim
        self.tclassifier_numlayers = tclassifier_numlayers
        self.tclassifier_layersize = tclassifier_layersize
        self.tclassifier_numclasses = tclassifier_numclasses

        self.xblock_config = dict(
            in_channels=self.n_channels,
            out_channels=64,
            bypass_channels=48,
            stem_channels=64,
            block_channels=[64, 64, 64, 64, 64],
            block_n_channels=32,
            pool=16,
            flatten=True,
        )

        self.xblock_encoder = XBlockWFE(**self.xblock_config)

        self.activation = nn.ReLU(inplace=True)
        
        # asumes config above with 64 output channels
        # according to Wout,Hout in https://pytorch.org/docs/stable/generated/torch.nn.AvgPool2d.html
        self.xblock_output_size = int((self.chip_size - 16) / 16 + 1) ** 2 * 64
        self.fc1  = nn.Linear(self.xblock_output_size, self.transition_fc_dim)
        self.fc2  = nn.Linear(self.transition_fc_dim, self.embedding_size)

        # embedding size + lat + lon 
        self.tlayers = [nn.Linear(self.embedding_size + 2, self.tclassifier_layersize)]
        for _ in range(self.tclassifier_numlayers-1):
            self.tlayers.append(nn.Linear(self.tclassifier_layersize, self.tclassifier_layersize))

        self.tlayers = nn.ModuleList(self.tlayers)



        self.tclassifier_output_layer = nn.Linear(self.tclassifier_layersize, self.tclassifier_numclasses)
        self.tclassifier_output_activation  = nn.Softmax(dim=1)
        self.nandetected = False

    def params_summary(self):
        xparams = [i.cpu().detach().numpy() for i in self.xblock_encoder.parameters()]
        fc1params = [i.cpu().detach().numpy() for i in self.fc1.parameters()]
        fc2params = [i.cpu().detach().numpy() for i in self.fc2.parameters()]
        tlparams = [i.cpu().detach().numpy() for i in self.tlayers.parameters()]

        sxparams   = [np.sum(i) for i in xparams]
        sfc1params = [np.sum(i) for i in fc1params]
        sfc2params = [np.sum(i) for i in fc2params]
        stlparams  = [np.sum(i) for i in tlparams]


        params = {"xparams": sxparams, "fc1params": sfc1params, "fc2params": sfc2params, "tlparams": stlparams}
        return params

    def forward_encoding(self, x):
        # x shape is [batch_size, channels, H, W]
        x = self.xblock_encoder(x)
        x = self.fc1(x)
        x = self.activation(x)
        x = self.fc2(x)
        x = self.activation(x)

        # normalize output to len 1
        x = x/(1e-7+torch.linalg.norm(x, dim=1).reshape(-1,1))        
        return x


    def forward_tclassifier(self, x_embedding, x_latlon):
        # x_embedding shape is [batch_size, embedding_size]
        # x_latlon shape is [batch_size, 2] or [2].
        # if x_latlon shape is [2] assumes the same latlon for the whole batch

        if len(x_latlon.shape)==1:
            x_latlon = x_latlon.repeat([x_embedding.shape[0],1])
            
        # concat embedding and latlon
        xc = torch.cat([x_embedding, x_latlon], dim=1)
        # pass it through the layers
        for tlayer in self.tlayers:
            xc = tlayer(xc)
            xc = self.activation(xc)

        # softmax output
        xc = self.tclassifier_output_layer(xc)
        xc = self.tclassifier_output_activation(xc)
        
        return xc


    def forward(self, q, k, qlatlon):        
        # q, k shapes are [batch_size, timesteps, channels, H, W]
        # qlatlon shape is [batch_size, 2]

        # get encodings
        qe =  torch.stack([self.forward_encoding(x) for x in q]).type(torch.float32)
        ke =  torch.stack([self.forward_encoding(x) for x in k]).type(torch.float32)

        # get softmax output from timestep classifier
        qprobs = torch.stack([self.forward_tclassifier(qe[i], qlatlon[i]/90) for i in range(len(qe))]).type(torch.float32)
        return qe, ke, qprobs


    def step(self, batch, batch_idx):

        qe, ke, qprobs = self.forward(batch['q'], 
                                      batch['k'][0], 
                                      batch['metadata']['center_latlon'])

        batch_len = len(qe)
        loss_pos = loss_neg = loss_pclass = 0

        qqdots, qkdots, pdots = [], [], []
        for i in range(batch_len):

            qqdot = torch.matmul(qe[i], qe[i].T).mean()
            qkdot = torch.matmul(qe[i], ke[i].T).mean()
            loss_pos += (1-qqdot)
            loss_neg += qkdot

            pdot  = torch.matmul(qprobs[i], qprobs[i].T).mean()
            loss_pclass += 1 - (  qqdot     * pdot     ).mean() \
                             - (  (1-qqdot) * (1-pdot) ).mean()

            qqdots.append(qqdot)
            qkdots.append(qkdot)
            pdots.append(pdot)

        # average per number of items in this batch
        if batch_len>0:
            loss_pos /= batch_len
            loss_neg /= batch_len
            loss_pclass /= batch_len

        loss = loss_pos + loss_neg + loss_pclass
        
        if torch.isnan(loss):

            print ("------ detected nan loss saving model and inputs -------------")
            torch.save(self.state_dict(), "/tmp/model.dict")
            torch.save(batch['q'], "/tmp/q")
            torch.save(batch['k'][0], "/tmp/k")
            torch.save(batch['metadata']['center_latlon'], "/tmp/k")
            print ("--------------------------------------------------------------")

            # force fail
            asdasd

        return loss, loss_pos, loss_neg, loss_pclass

    def training_step(self, batch, batch_idx):

        loss, loss_pos, loss_neg, loss_pclass = self.step(batch, batch_idx)
        log_data = {
            "train/loss": loss,
            "train/loss_pos": loss_pos,
            "train/loss_neg": loss_neg,
            "train/loss_pclass": loss_pclass
        }
        self.log_dict(log_data, on_step=True, on_epoch=False, prog_bar=True)        
        return loss

    def validation_step(self, batch, batch_idx):

        loss, loss_pos, loss_neg, loss_pclass = self.step(batch, batch_idx)
        log_data = {
            "val/loss": loss,
            "val/loss_pos": loss_pos,
            "val/loss_neg": loss_neg,
            "val/loss_pclass": loss_pclass
        }
        self.log_dict(log_data)        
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
        parser = ArgumentParser(parents=[parent_parser], add_help=False)
        parser.add_argument('--learning_rate', type=float, default=0.03)
        parser.add_argument('--momentum', type=float, default=0.9)
        parser.add_argument('--weight_decay', type=float, default=1e-4)
        return parser
