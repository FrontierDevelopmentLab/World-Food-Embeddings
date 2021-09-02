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
            xblock_channels = 64,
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
        self.tclassifier_numlayers = tclassifier_numlayers
        self.tclassifier_layersize = tclassifier_layersize
        self.tclassifier_numclasses = tclassifier_numclasses
        self.weight_pclass = weight_pclass
        self.weight_losspos = weight_losspos
        self.weight_lossneg = weight_lossneg
        self.xblock_channels = xblock_channels
        self.normalize_embedding = normalize_embedding

        self.xblock_config = dict(
            in_channels=self.n_channels,
            out_channels=xblock_channels,
            bypass_channels=3*xblock_channels//4,
            stem_channels=xblock_channels,
            block_channels=[xblock_channels]*5,
            block_n_channels=xblock_channels//2,
            pool=xblock_channels//4,
            flatten=True,
        )

        self.xblock_encoder = XBlockWFE(**self.xblock_config)

        self.activation = nn.ReLU(inplace=True)
        self.embeddings_activation = nn.Sigmoid()
        # asumes config above with 64 output channels
        # according to Wout,Hout in https://pytorch.org/docs/stable/generated/torch.nn.AvgPool2d.html
        # self.xblock_output_size = int((self.chip_size - 16) / 16 + 1) ** 2 * 64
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

    def forward_embedding(self, x):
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

        # get embeddings
        qe =  torch.stack([self.forward_embedding(x) for x in q])

        # get softmax output from timestep classifier
        qprobs = torch.stack([self.forward_tclassifier(qe[i], qlatlon[i]/90) for i in range(len(qe))])
        return qe, qprobs


    def compute_loss(self, batch, batch_idx):
        q       = batch['chip']
        qlatlon = batch['metadata']['center_latlon']

        n = len(q) # batch length

        # get embeddings and class probabilities
        qe, qprobs = self.forward(q, qlatlon)



        # compute losses
        loss_neg, loss_pos, loss_pclass = 0,0,0

        for i in range(n):

            qqdot = torch.matmul(qe[i], qe[i].T)
            
            # the timesteps of this element of the batch should look similar of other time timesteps 
            # of the this same element (dot product --> 1)    
            loss_pos += 1 - qqdot.mean()
            
            # timesteps of different elements of this batch should look different from other 
            # elements' timesteps (dot product --> 0) 
            for j in range(i):
                loss_neg += torch.matmul(qe[i], qe[j].T).mean()
                
            # dot product of class distribution of each time step of this element of the batch
            pdot  = torch.matmul(qprobs[i], qprobs[i].T)
            
            # class distributions of different timesteps in this batch element should be
            # similar if the timesteps are similar, otherwise they should be different
            loss_pclass += 1 - (  qqdot     * pdot     ).mean() \
                             - (  (1-qqdot) * (1-pdot) ).mean()

        # average losses and add up
        loss_pos /= n
        loss_neg /= ((n**2-n) // 2)
        loss_pclass /= n

        loss = self.weight_losspos * loss_pos +\
               self.weight_lossneg * loss_neg

        # only use pclass loss if both loss_pos and loss_neg < 0.3
        if loss_neg<.3 and loss_pos <.3:
               loss += self.weight_pclass  * loss_pclass
        
        return {'loss': loss, 'loss_pos': loss_pos, 'loss_neg': loss_neg, 'loss_pclass': loss_pclass}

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
        parser.add_argument('--learning_rate', type=float, default=0.03)
        parser.add_argument('--momentum', type=float, default=0.9)
        parser.add_argument('--weight_decay', type=float, default=1e-4)
        parser.add_argument('--embedding_size', type=int, default=256)
        parser.add_argument('--xblock_channels', type=int, default=64)
        parser.add_argument('--transition_fc_dim', type=int, default=128)
        parser.add_argument('--tclassifier_numlayers', type=int, default=3)
        parser.add_argument('--tclassifier_layersize', type=int, default=512)
        parser.add_argument('--tclassifier_numclasses', type=int, default=5)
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


class XBlock_InterBatchDistance(XBlock_TimestepClassifier):
    def compute_loss(self, batch, batch_idx):

        qbatch   = batch['chip']
        qe_batch = [self.forward_embedding(q) for q in qbatch]       


        #qe_batch = []
        #for q in qbatch:
        #    qe = self.forward_embedding(q)
        #    qe_batch.append(qe)
        #    # print("XXQQ", q.sum(), qe.sum())

        # similarity of timesteps within each chip in the batch
        intra_sim = torch.mean(
                                torch.stack(
                                    [
                                    torch.mean(pairwise_op(qe, op=psim)) \
                                    for qe in qe_batch
                                    ]
                                )
                            )

        # similarity between timesteps in different chips in the batch
        inter_sim = torch.mean(
                                torch.stack(
                                    [
                                    torch.mean(pairwise_op(qe_batch[i], qe_batch[j], op=psim)) \
                                    for i in range(len(qe_batch)) \
                                    for j in range(i)
                                    ]
                                )
                            )

        # we want timesteps within each chip to be very similar among
        # themselves and very different from other chips in the batch
        loss = (1-intra_sim) + inter_sim

        rloss= {
                'loss': loss,
                'intra_sim': intra_sim,
                'inter_sim': inter_sim
               }


        return rloss

class XBlock_IntraTimestepSimilarity(XBlock_TimestepClassifier):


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

    def compute_loss(self, batch, batch_idx):
        # assumes batch shape: [batch_size, timesteps, bands, H, W]
        qbatch = batch['chip']

        pdiffs = torch.Tensor(np.zeros(len(self.arg_qntls))).to(qbatch.device)
        for q in qbatch:
            # remove timesteps with zero values
            # this leaves a structure [chips_timesteps, bands, H, W]
            q  = q[torch.mean(q,axis=(1,2,3))!=0]

            # if only 0 or 1 timesteps left ignore this chip
            if len(q)<=1:
                continue
                
            # get the embeddings
            qe =  self.forward_embedding(q)
            # compute distance among all timesteps
            qqdot = pairwise_op(qe, op=pssim)

            #print ("maxmin", qqdot.max(), qqdot.min())
            # compute the percentile range in each quantile interval
            batch_pdiffs = []
            for qi in self.arg_qntls:
                batch_pctls = torch.quantile(qqdot, torch.Tensor(qi/100,).to(qqdot.device))
                batch_pdiffs.append(batch_pctls[1]-batch_pctls[0])
            pdiffs += torch.stack(batch_pdiffs)    

        # average the quantile differences in the batch
        pdiffs /= len(qbatch)

        # we want the diff in each quantile interval as large as possible 
        #loss = 1 - torch.prod(pdiffs)
        loss = len(pdiffs) - torch.sum(pdiffs)

        rloss = {f"pdiff_{k}":v for k,v in zip(self.arg_qntls, pdiffs)}
        rloss['loss'] = loss
        return rloss
