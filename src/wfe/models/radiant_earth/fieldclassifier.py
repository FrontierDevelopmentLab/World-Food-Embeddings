from pytorch_lightning import LightningModule
from torch import nn
import torch
from argparse import ArgumentParser
import numpy as np
from wfe.utils import get_bbox_tensor
from .utils import extract_fields

def load_model(model_args_path, model_path, map_location=None):

    with open(model_args_path, "rb") as f:
        args1, args2 = pickle.load(f)

    classname = args2['remodel_class']
    if classname.startswith("field_classifier."):
        classname = classname[17:]

    model = eval(f"{classname}(**args1, **args2)")
    state_dict = torch.load(model_path, map_location=map_location)
    
    if 'state_dict' in state_dict.keys():
        state_dict = state_dict['state_dict']
        
    missing_keys, unexpected_keys = model.load_state_dict(state_dict, strict=False)

    print ("missing keys", missing_keys)
    print ("unexpected keys", unexpected_keys)

    return model

class BaseModule(LightningModule):
    def __init__(self, *args, **kwargs):
        super().__init__()
        self.save_hyperparameters()
        self.automatic_optimization = False

    def forward(self, x):
        raise NotImplementedError()

    def compute_loss(self, batch, batch_idx):
        raise NotImplementedError()

    def step(self, batch, batch_idx):
        loss_dict = self.compute_loss(batch, batch_idx)
        loss = loss_dict['loss']
        if loss!=0 and torch.isnan(loss):

            print ("------ detected nan loss saving model and inputs -------------")
            torch.save(self.state_dict(), "/tmp/model.dict")
            torch.save(batch, "/tmp/batch")
            print ("--------------------------------------------------------------")

            # force fail
            raise ValueError("detected null loss")

        return loss_dict

    def training_step(self, batch, batch_idx):

        opt = self.optimizers()
        opt.zero_grad()

        loss_dict = self.step(batch, batch_idx)
        loss = loss_dict['loss']

        loss_dict = {f'train/{k}':v for k,v in loss_dict.items()}
        self.log_dict(loss_dict, on_step=True, on_epoch=False, prog_bar=True)        

        """
        if self.global_step%100 == 0:
            print ("xsaving to", self.trainer.step_checkpoint_model_path)
            torch.save(self.state_dict(), self.trainer.step_checkpoint_model_path)

        """
        if loss!=0:
            self.manual_backward(loss)
            opt.step()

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
        return parser


class CNNFieldClassifier(BaseModule):

    def __init__(self, *args, **kwargs):

        super().__init__(*args, **kwargs)

        if "selected_bands" in self.hparams:
            n_input_channels = self.hparams.revisits * len(self.hparams.selected_bands.split(","))
        else:
            n_input_channels = self.hparams.revisits * 13

        if self.hparams.target_class is None:
            n_classes = 9
        else:
            n_classes = 2

        assert self.hparams.conv_kernel_size%2==1, "conv_kernel_size must be an odd number"

        self.conv_layers   =  nn.ModuleList(
                                [nn.Conv2d(n_input_channels if i==0 else self.hparams.conv_channels, 
                                        self.hparams.conv_channels, 
                                        kernel_size=self.hparams.conv_kernel_size, 
                                        padding=self.hparams.conv_kernel_size//2, stride=2) \
                                for i in range(self.hparams.conv_nlayers)]
                            )

        self.bnconv_layers = nn.ModuleList(
                                [nn.BatchNorm2d(self.hparams.conv_channels) for _ in range(self.hparams.conv_nlayers)]
                            )
        
        self.activation = nn.ReLU()
        self.flatten = nn.Flatten()
        self.dropout = nn.Dropout(self.hparams.dropout)

        self.fc_layers = nn.ModuleList(
                            [nn.Linear(self.hparams.conv_channels if i==0 else self.hparams.fc_layer_size,
                                       self.hparams.fc_layer_size) \
                             for i in range(self.hparams.fc_nlayers)]   
                        )

    
        self.out_head = nn.Linear(self.hparams.fc_layer_size, n_classes)

        self.loss_fn = torch.nn.CrossEntropyLoss()


    def forward(self, x):
        x = x.type(torch.float32)
        for conv, bn in zip(self.conv_layers, self.bnconv_layers):
            x = conv(x)
            if x.shape[-1]>1 and x.shape[-2]>1:
                x = bn(x)
            x = self.activation(x)
            x = self.dropout(x)
        x = self.flatten(x)


        for fcl  in self.fc_layers:
            x = fcl(x)
            x = self.activation(x)
            x = self.dropout(x)
            
        logits = self.out_head(x)

        return logits

    def compute_loss(self, batch, batch_idx):
        batch = extract_fields(batch, 
                               padding=self.hparams.field_padding,
                               field_min_size = self.hparams.field_min_size,
                               field_max_size = self.hparams.field_max_size)
        losses = []
        
        batch_len = len(batch['chip'])
        for fields in batch['fields']:
            for j in range(len(fields)):
                fc = fields[j]['field_content']
                fc = fc.reshape(1, -1, *fc.shape[2:])        
                logits = self(fc)

                label  = (fields[j]['label'] - 1).type(torch.long).reshape(1)

                if self.hparams.target_class is not None:
                
                    label = (label==self.hparams.target_class - 1).type(torch.long)

                losses.append(self.loss_fn(logits, label))
                
        if len(losses)>0:
            loss = torch.mean(torch.stack(losses))
        else:
            loss = 0
        
        return {'loss': loss}

    @classmethod
    def add_model_specific_args(cls, parent_parser):

        parent_parser = super().add_model_specific_args(parent_parser)

        # whatever is not on this list can be specified through 'other_args' string json
        parser = ArgumentParser(parents=[parent_parser], add_help=False)
        parser.add_argument('--conv_nlayers', type=int, default=8)
        parser.add_argument('--conv_kernel_size', type=int, default=3)
        parser.add_argument('--conv_channels', type=int, default=64)
        parser.add_argument('--fc_layer_size', type=int, default=129)
        parser.add_argument('--fc_nlayers', type=int, default=3)
        parser.add_argument('--field_padding', type=int, default=5)
        parser.add_argument('--field_min_size', type=int, default=0)
        parser.add_argument('--field_max_size', type=int, default=256**2)
        parser.add_argument('--target_class', type=int, default=None)
        parser.add_argument('--revisits', type=int, default=8)
        parser.add_argument('--dropout', type=float, default=0)
        return parser


class BasePixelClassifier(BaseModule):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.softmax = nn.Softmax(dim=1)


    def compute_loss(self, batch, batch_idx):

        floss_logitsmean, floss, ploss, n_fields = 0,0,0,0
        for fid, cid, fpixels, flabel, fmask in iterfields(batch, mode="list"):
            x = fpixels.permute(2,0,1)[:,None,:,:].type(torch.float32)
            
            # forward each pixel through the architecture
            #pixellogits = self.forward(x)
            # average pixel logits for field logits
            #f_logitsmean = pixellogits.mean(axis=0)

            # forward the pixel means through the architecture
            field_logits = self.forward(x.mean(axis=0)[None,:,:,:])
            
            # all pixels in this field have the same label,
            # use minus 1 to make RadiantEarth labels 0..8
            flabel = flabel.type(torch.long)-1

            # cross entropy on the label column
            #ploss  += -torch.log(self.softmax(pixellogits)[:,flabel]+1e-7).mean()
            #floss_logitsmean += -torch.log(self.softmax(f_logitsmean[None,:])[0,flabel]+1e-7)            
            floss += -torch.log(self.softmax(field_logits)[0,flabel]+1e-7)            
                        
            n_fields +=1

        # average for all fields in this batch
        #ploss /= n_fields
        #floss_logitsmean /= n_fields
        floss /= n_fields

        return {'loss': floss} #, "floss_logitsmean": floss_logitsmean, 'ploss': ploss, 'floss': floss}

    @classmethod
    def add_model_specific_args(cls, parent_parser):

        parent_parser = super().add_model_specific_args(parent_parser)

        # whatever is not on this list can be specified through 'other_args' string json
        parser = ArgumentParser(parents=[parent_parser], add_help=False)
        parser.add_argument('--selected_bands', type=str, default='B01,B02,B03,B04,B05,B06,B07,B08,B8A,B09,B11,B12')
        parser.add_argument('--revisits', type=int, default=16)

        return parser

class CNNPixelClassifier(BasePixelClassifier):
    def __init__(self, *args, **kwargs):

        super().__init__(*args, **kwargs)

        self.n_bands = len(self.hparams.selected_bands.split(","))        

        self.cn1 = nn.Conv2d(in_channels=1,  out_channels=17, kernel_size=5, padding=2)
        self.cn2 = nn.Conv2d(in_channels=17, out_channels=34, kernel_size=5, padding=2, stride=2)
        self.cn3 = nn.Conv2d(in_channels=34, out_channels=12, kernel_size=5, padding=2, stride=2)
        self.flat = nn.Flatten()
        self.relu = nn.ReLU()

        x = torch.rand([1,1,self.hparams.revisits, self.n_bands])
        self.cnn_output_size = self.forward_cnn(x).shape[-1]
        self.fc1 = nn.Linear(in_features=self.cnn_output_size, out_features=128)
        self.fc2 = nn.Linear(in_features=128, out_features=128)
        self.fc3 = nn.Linear(in_features=128, out_features=9)   
        
        self.loss_fn = nn.CrossEntropyLoss()
        
    def forward_cnn(self, x):
        x = self.cn1(x)
        x = self.relu(x)
        x = self.cn2(x)
        x = self.relu(x)
        x = self.cn3(x)
        x = self.relu(x)
        x = self.flat(x)
        return x     
    
    def forward(self, x):
        x = self.forward_cnn(x)
        x = self.fc1(x)
        x = self.relu(x)
        x = self.fc2(x)
        x = self.relu(x)
        logits = self.fc3(x)
        return logits
    
    
class NNPixelClassifier(BasePixelClassifier):
    def __init__(self, *args, **kwargs):

        super().__init__(*args, **kwargs)

        self.n_bands = len(self.hparams.selected_bands.split(","))        

        n = 128

        self.fc = [
                nn.Linear(in_features=self.n_bands * self.hparams.revisits, out_features=n)    
        ] \
        + [nn.Linear(in_features=n, out_features=n) for _ in range(10)] \
        + [nn.Linear(in_features=n, out_features=9)]

        self.bn = [nn.BatchNorm1d(num_features=n) for _  in range(len(self.fc)-1)]

        self.fc = nn.ModuleList(self.fc)
        self.bn = nn.ModuleList(self.bn)

        for k in self.fc:
            initialize_weights(k)

        for k in self.bn:
            initialize_weights(k)

        self.flat = nn.Flatten()
        self.activation = nn.LeakyReLU()
        
        self.loss_fn = nn.CrossEntropyLoss()
        
    def forward(self, x):
        x = self.flat(x)

        for l,b in zip(self.fc[:-1], self.bn):
            x = l(x)
            if len(x)>1:
                x = b(x)
            x = self.activation(x)

        logits = self.fc[-1](x)
        return logits

def initialize_weights(m):
    if isinstance(m, nn.Conv2d):
        nn.init.kaiming_uniform_(m.weight.data,nonlinearity='relu')
        if m.bias is not None:
            nn.init.constant_(m.bias.data, 0)
    elif isinstance(m, nn.BatchNorm1d):
        nn.init.constant_(m.weight.data, 1)
        nn.init.constant_(m.bias.data, 0)
    elif isinstance(m, nn.Linear):
        nn.init.kaiming_uniform_(m.weight.data)
        nn.init.constant_(m.bias.data, 0)


def iterfields(batch, mode="list"):
    """
    returns an iterator over the fields of the batch
    mode: if list, returns a list of pixels: [revisits x bands x n_pixels]
          if bbox, returns the bounding box: [revisits x bands x field_H x field_W]
    """
    assert mode in ['bbox', 'list' ]
    
    cid = batch['chip_id']
    c = batch['chip']
    f = batch['field_ids']
    l = batch['labels']

    n_fields = 0
    loss = 0
    for idx in range(len(c)):
        ci = c[idx].clone()
        fi = f[idx]
        li = l[idx]

        fids = torch.unique(fi)
        fids = fids[fids!=0]

        for fid in fids:
            c1,c2 = get_bbox_tensor(fi, fid)
            fmask = fi[c1[0]:c2[0], c1[1]:c2[1]].clone()
            fmask[fmask!=fid] = 0
            fmask[fmask==fid] = 1
            
            # extract pixels and labels for this field
            if mode=="list":
                fpixels = ci[:,:,fi==fid]        
            else:
                fpixels = ci[:,:,c1[0]:c2[0],c1[1]:c2[1]]
                
            flabel  = li[fi==fid].type(torch.float32).mean().round()
            yield fid, cid[idx], fpixels, flabel, fmask