from wfe.models.unet.unet_parts import *
from torch import nn, Tensor
from wfe.models.xblock.xblock import XBlockWFE
import numpy as np

class XBlock_TimestepClassifier(nn.Module):
    def __init__(
            self, n_channels, chip_size, 
            embedding_size = 128, 
            transition_fc_dim = 128,
            tclassifier_numlayers  = 3,
            tclassifier_layersize  = 512,
            tclassifier_numclasses = 10 

        ):
        super().__init__()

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

        self.tclassifier_output_layer = nn.Linear(self.tclassifier_layersize, self.tclassifier_numclasses)
        self.tclassifier_output_activation  = nn.Softmax(dim=1)


    def forward_encoding(self, x):
        # x shape is [batch_size, channels, H, W]
        x = self.xblock_encoder(x)
        x = self.fc1(x)
        x = self.activation(x)
        x = self.fc2(x)
        x = self.activation(x)

        # normalize output to len 1
        x = x/(torch.linalg.norm(x, dim=1).reshape(-1,1))        
        return x


    def forward_tclassifier(self, x_embedding, x_latlon):
        # x_embedding shape is [batch_size, embedding_size]
        # x_latlon shape is [batch_size, 2] or [2].
        # if x_latlon shape is [2] assumes the same latlon for the whole batch

        if len(x_latlon.shape)==1:
            x_latlon = x_latlon.repeat([x_embedding.shape[0],1])
            
        # concat embedding and latlon
        xc = torch.cat([x_embedding, x_latlon], dim=1)
        xc = xc.type(torch.float32)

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
        qe =  torch.stack([self.forward_encoding(x) for x in q])
        ke =  torch.stack([self.forward_encoding(x) for x in k])

        # get softmax output from timestep classifier
        qprobs = torch.stack([self.forward_tclassifier(qe[i], qlatlon[i]) for i in range(len(qe))])

        return qe, ke, qprobs


    def training_step(self, batch, batch_idx):

        qe, ke, qprobs = self.forward(batch['q'], batch['k'][0], batch['metadata']['center_latlon'])
        batch_len = len(qe)

        loss_pos = loss_neg = loss_pclass = 0
        for i in range(batch_len):

            qqdot = torch.matmul(qe[i], qe[i].T).mean()
            qkdot = torch.matmul(qe[i], qe[i].T).mean()

            pdot  = torch.matmul(qprobs[i], qprobs[i].T).mean()

            loss_pos += (1-qqdot)
            loss_neg += qkdot
            loss_pclass += 1 - (  qqdot     * pdot     ).mean() \
                             - (  (1-qqdot) * (1-pdot) ).mean()

        # average per number of items in this batch
        loss_pos /= batch_len
        loss_neg /= batch_len
        loss_pclass /= batch_len

        loss = loss_pos + loss_neg + loss_pclass

        return loss, loss_pos, loss_neg, loss_pclass