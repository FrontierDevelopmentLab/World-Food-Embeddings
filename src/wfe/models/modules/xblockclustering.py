from wfe.models.unet.unet_parts import *
from torch import nn, Tensor
from wfe.models.xblock.xblock import XBlockWFE
from pytorch_lightning import LightningModule
import numpy as np
from argparse import ArgumentParser

class XBlock_Clustering(LightningModule):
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

        self.activation = nn.ReLU()
        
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


    def forward(self, q, qlatlon):        
        # q shape is [batch_size, timesteps, channels, H, W]
        # qlatlon shape is [batch_size, 2]

        # get encodings
        qe =  torch.stack([self.forward_encoding(x) for x in q])

        # get softmax output from timestep classifier
        qprobs = torch.stack([self.forward_tclassifier(qe[i], qlatlon[i]/90) for i in range(len(qe))])
        return qe, qprobs


    def step(self, batch, batch_idx):
        q       = batch['chip']
        qlatlon = batch['metadata']['center_latlon']

        n = len(q) # batch length

        # get encodings and class probabilities
        qe, qprobs = self.forward(q, qlatlon)

        # compute losses
        batch_sim_intraclass = torch.zeros([1], dtype=torch.float32).gpu()
        batch_sim_interclass = torch.zeros([1], dtype=torch.float32).gpu()

        # measure embeddings similarity between each pair of classes
        for item_idx in range(n):

            classpred = qprobs[item_idx].argmax(axis=1)
            sim_intraclass, sim_interclass = 0, 0
            n_interclass, n_intraclass = 0, 0

            for i in range(self.tclassifier_numclasses):
                for j in range(i+1):
                    ci = qe[item_idx][classpred==i]
                    cj = qe[item_idx][classpred==j]

                    if len(ci)>0 and len(cj)>0:
                        simij = torch.matmul(ci, ci.T).mean()

                        if i==j:
                            sim_intraclass += simij
                            n_intraclass += 1
                        else:
                            sim_interclass += simij
                            n_interclass += 1

            batch_sim_intraclass += (sim_intraclass / n_intraclass) if n_intraclass!=0 else 0               
            batch_sim_interclass += (sim_interclass / n_interclass) if n_interclass!=0 else 0

        batch_sim_interclass /= n
        batch_sim_intraclass /= n

        # want interclass similarity to be low and intraclass high
        loss = 1 + (batch_sim_interclass - batch_sim_intraclass)
        loss = 1 + (batch_sim_interclass )
        
        if torch.isnan(loss):

            print ("------ detected nan loss saving model and inputs -------------")
            torch.save(self.state_dict(), "/tmp/model.dict")
            torch.save(batch['chip'], "/tmp/chip")
            torch.save(batch['metadata']['center_latlon'], "/tmp/latlon")
            print ("--------------------------------------------------------------")

            # force fail
            return 1
            raise ValueError("detected null loss")

        return loss, batch_sim_interclass, batch_sim_intraclass

    def training_step(self, batch, batch_idx):

        loss, batch_sim_interclass, batch_sim_intraclass = self.step(batch, batch_idx)
        log_data = {
            "train/loss": loss,
            "train/batch_sim_interclass": batch_sim_interclass,
            "train/batch_sim_intraclass": batch_sim_intraclass,
        }
        self.log_dict(log_data, on_step=True, on_epoch=False, prog_bar=True)        
        return loss

    def validation_step(self, batch, batch_idx):

        loss, batch_sim_interclass, batch_sim_intraclass = self.step(batch, batch_idx)
        log_data = {
            "val/loss": loss,
            "val/batch_sim_interclass": batch_sim_interclass,
            "val/batch_sim_intraclass": batch_sim_intraclass,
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
        parser.add_argument('--embedding_size', type=int, default=256)
        parser.add_argument('--tclassifier_numlayers', type=int, default=3)
        parser.add_argument('--tclassifier_layersize', type=int, default=512)
        parser.add_argument('--tclassifier_numclasses', type=int, default=5)
        return parser
