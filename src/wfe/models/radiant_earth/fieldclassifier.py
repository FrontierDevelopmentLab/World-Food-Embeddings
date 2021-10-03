from pytorch_lightning import LightningModule
from torch import nn
import torch
from argparse import ArgumentParser
import numpy as np
from wfe.utils import get_bbox_tensor
from .utils import extract_fields, iterfields, iterfields_as_chip, initialize_weights
import pandas as pd
from datetime import datetime
import gc
from wfe.models.unet.unet_model import UNet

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
        self.mode = "none"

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
        self.mode = "train"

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

        self.mode = "none"
        return loss

    def validation_step(self, batch, batch_idx):
        self.mode = "val"
        loss_dict = self.step(batch, batch_idx)
        loss = loss_dict['loss']

        loss_dict = {f'val/{k}':v for k,v in loss_dict.items()}
        self.log_dict(loss_dict, on_step=True, on_epoch=False, prog_bar=True)       
        self.mode = "none" 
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
    
    
class NNFieldAggClassifier(BasePixelClassifier):
    def __init__(self, *args, **kwargs):

        super().__init__(*args, **kwargs)

        self.hparams.hidden_layer_sizes = [int(i) for i in self.hparams.hidden_layer_sizes.split(",")]

        self.fc = [nn.Linear(self.aggregation_field_size(), self.hparams.hidden_layer_sizes[0])] + \
                  [nn.Linear(self.hparams.hidden_layer_sizes[i], self.hparams.hidden_layer_sizes[i+1]) \
                   for i in range(len(self.hparams.hidden_layer_sizes)-1)] + \
                  [nn.Linear(self.hparams.hidden_layer_sizes[-1], self.hparams.num_classes)]

        self.fc = nn.ModuleList(self.fc)

        self.act = nn.ReLU()
        
        self.loss_fn = nn.CrossEntropyLoss()

        for f in self.fc:
            initialize_weights(f)

    def forward(self, x):
        for f in self.fc[:-1]:
            x = self.act(f(x))        
        logits = self.fc[-1](x)
        return logits

    def aggregation_field_size(self):
        return self.hparams.input_features

    def aggregate_field(self, field):
        fpixels = field['field_as_chip'].type(torch.float32)
        field_mean = (fpixels.sum(axis=(2,3))/field['area']).view(-1)
        field_mean = (field_mean-field_mean.mean()) / (field_mean.std()+1e-5)        
        return field_mean

    def xaggregate_field(self, field):
        fpixels = field['field_as_chip'].type(torch.float32)
        fpixels = fpixels.view(-1,256,256)[:,field['field_ids']==field['field_id']]
        fpixels = torch.cat((fpixels, fpixels[1:]-fpixels[:-1]))
        field_mean = fpixels.mean(axis=1)
        field_mean = (field_mean-field_mean.mean()) / (field_mean.std()+1e-5)        
        return field_mean

    def compute_loss(self, batch, batch_idx):
        
        aggfields, labels = [], []

        for field in iterfields_as_chip(batch):
            aggfields.append(self.aggregate_field(field))
            labels.append(field['label'])

        aggfields = torch.stack(aggfields)
        labels    = torch.stack(labels).long()-1

        logits    = self.forward(aggfields)
        loss      = self.loss_fn(logits, labels)

        """
        if False:

            bsummary = pd.DataFrame(aggfields.detach().cpu().numpy())
            bsummary['chip_id'] = [i[0] for i in field_ids]
            bsummary['field_id'] = [i[1] for i in field_ids]
            bsummary['label'] = labels.cpu().detach().numpy()
            bsummary['timestamp'] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            bsummary.to_hdf(f"/tmp/xx/epoch_{self.current_epoch:03d}_batch_{batch_idx:05d}.hdf", "data")
        """

        return {'loss':loss}

    @classmethod
    def add_model_specific_args(cls, parent_parser):

        parent_parser = super().add_model_specific_args(parent_parser)

        # whatever is not on this list can be specified through 'other_args' string json
        parser = ArgumentParser(parents=[parent_parser], add_help=False)
        parser.add_argument('--input_features', type=int, default=192)
        parser.add_argument('--hidden_layer_sizes', type=str, default="96,96")
        parser.add_argument('--num_classes', type=int, default=9)

        return parser

class NNFieldMLPAggClassifier(NNFieldAggClassifier):
    def __init__(self, *args, **kwargs):

        super().__init__(*args, **kwargs)

        self.cc_fc1 = nn.Linear(self.hparams.input_features, 64)
        self.cc_fc2 = nn.Linear(64, 128)
        self.cc_fc3 = nn.Linear(128, 512)
    
    def aggregation_field_size(self):
        return 512

    def aggregate_field(self, field):
        fpixels = field['field_as_chip'].type(torch.float32)
        fpixels = fpixels[:,:,field['field_ids']==field['field_id']]
        fpixels = fpixels.view(-1,fpixels.shape[-1]).T
        x = fpixels
        x = (x-fpixels.mean()) / (x.std()+1e-5)
        x = self.act(self.cc_fc1(x))
        x = self.act(self.cc_fc2(x))
        x = self.act(self.cc_fc3(x))
        x = x.mean(axis=0)
        x = (x-x.mean())/(x.std()+1e-5)
        return x


class NNFieldMLPConcatRandomPixelsAggClassifier(NNFieldAggClassifier):
    def aggregation_field_size(self):
        return self.hparams.input_features * 10

    def aggregate_field(self, field):

        fpixels = field['field_as_chip'].type(torch.float32)
        fpixels = fpixels[:,:,field['field_ids']==field['field_id']]
        fpixels = fpixels.view(-1,fpixels.shape[-1]).T
        idxs = torch.randint(high=len(fpixels), size=(10,))
        spixels = fpixels[idxs].view(-1)
        spixels = (spixels-spixels.mean()) / (spixels.std()+1e-5)
        return spixels


class NNFieldCNNAggClassifier(NNFieldAggClassifier):
    def __init__(self, *args, **kwargs):

        super().__init__(*args, **kwargs)

        self.cc1 = nn.Conv2d(self.hparams.input_features, 64, kernel_size=3, padding=1, stride=3)
        self.cc2 = nn.Conv2d(64, 32,  kernel_size=10, padding=1, stride=2)
        self.cc3 = nn.Conv2d(32, 16, kernel_size=10, padding=1, stride=2)
        self.cc4 = nn.Conv2d(16, 64, kernel_size=10, padding=1, stride=2)
        self.cc = [self.cc1, self.cc2, self.cc3, self.cc4]
        self.act = nn.LeakyReLU()
        field = {
                 'field_as_chip': torch.rand(1,self.hparams.input_features, 256, 256),
                 'area': 1,
                 'field_id': 10,
                 }
        x = self.forward_field_as_chip_step1(field).view(-1)
        cnn_output_len = x.shape[0]
        print ("CNN output len", cnn_output_len)
        self.cc_fc1 = nn.Linear(cnn_output_len, self.hparams.input_features//2)
        self.cc_fc2 = nn.Linear(self.hparams.input_features//2, self.aggregation_field_size())

        self.flat = nn.Flatten()

        for k in self.cc + [ self.cc_fc1, self.cc_fc2]:
            initialize_weights(k)            

    def aggregation_field_size(self):
        return self.hparams.input_features
        
    def forward_field_as_chip_step1(self, field):
        x = field['field_as_chip'].float()
        x = x.view(1,self.hparams.input_features,256,256)

        xidxs = x!=0
        xmean = x[xidxs].mean()
        xstd  = x[xidxs].std()
        x[xidxs] = (x[xidxs]-xmean)/(xstd+1e-5)

        for cc in self.cc:
            x = self.act(cc(x))

        return x

    def aggregate_field(self, field):
        x = self.forward_field_as_chip_step1(field)
        x = self.flat(x)
        x = self.act(self.cc_fc1(x))
        x = self.act(self.cc_fc2(x))
        return x[0]

    def compute_loss(self, batch, batch_idx):

        aggfields, labels = [], []

        fcount = 0
        for field in iterfields_as_chip(batch):
            if np.random.random()>.5 and self.mode=="train":
                continue
            aggfields.append(self.aggregate_field(field))
            labels.append(field['label'])
            fcount += 1
            if fcount>400:
                print ("breaking")
                break

        aggfields = torch.stack(aggfields)
        labels    = torch.stack(labels).long()-1

        logits    = self.forward(aggfields)
        loss      = self.loss_fn(logits, labels)

        del(labels)
        del(aggfields)
        gc.collect()
        torch.cuda.empty_cache()

        return {'loss':loss}
