from pytorch_lightning import LightningModule
from torch import nn
import torch
from argparse import ArgumentParser
import numpy as np
from wfe.utils import get_bbox_tensor, ElapsedTimes
from .utils import extract_fields, iterfields, iterfields_as_chip, initialize_weights, zeroone_weights, weights_mean
from .utils import times as xtimes
import pandas as pd
from datetime import datetime
import gc
import sys
import pickle
from wfe.models.unet.unet_model import UNet
from datetime import datetime

times = ElapsedTimes()

def load_model(model_args_path, model_path, map_location=None):

    if model_args_path is None:
        epos = model_path.find("__epoch=")
        if epos>0:
            model_args_path = model_path[:epos] + "_args.pkl"
        else:
            raise ValueError("you must specify model_args_path")

    with open(model_args_path, "rb") as f:
        args1, args2 = pickle.load(f)

    classname = args2['remodel_class']
    if classname.startswith("fields."):
        classname = classname[7:]

    model = eval(f"{classname}(**args1, **args2)")
    state_dict = torch.load(model_path, map_location=map_location)
    
    if 'state_dict' in state_dict.keys():
        state_dict = state_dict['state_dict']
        
    missing_keys, unexpected_keys = model.load_state_dict(state_dict, strict=False)

    print ("missing keys", missing_keys)
    print ("unexpected keys", unexpected_keys)

    return model

def transfer_model(source_model, target_class):
    """
    transfers weights with the same name and shape
    """
    params = dict(source_model.hparams)
    params['hidden_layer_sizes'] = ",".join([str(i) for i in params['hidden_layer_sizes']])

    m = target_class(**params)
    
    tparams = m.state_dict()
    for k,v in source_model.state_dict().items():
        if k in tparams.keys():
            if v.shape == tparams[k].shape:
                print ("transferring", k)
                tparams[k][:] = v.detach()
            else:
                print ("skipping",k, "diff shape")
        else:
            print ("skipping", k, "non existing")    
    
    m.load_state_dict(tparams)
    
    return m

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


class BasePixelNN(BaseModule):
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

class CNNPixelClassifier(BasePixelNN):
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
    
    
class NNFieldAgg(BasePixelNN):
    def __init__(self, *args, **kwargs):

        super().__init__(*args, **kwargs)

        self.hparams.hidden_layer_sizes = [int(i) for i in self.hparams.hidden_layer_sizes.split(",")]
        if self.hparams.dropout!=0:
            self.dropout = nn.Dropout(self.hparams.dropout)

    def build_mlp(self):
        self.fc = [nn.Linear(self.get_aggregation_field_size(), self.hparams.hidden_layer_sizes[0])] + \
                  [nn.Linear(self.hparams.hidden_layer_sizes[i], self.hparams.hidden_layer_sizes[i+1]) \
                   for i in range(len(self.hparams.hidden_layer_sizes)-1)] + \
                  [nn.Linear(self.hparams.hidden_layer_sizes[-1], self.get_nb_output_neurons())]

        self.fc = nn.ModuleList(self.fc)

        self.act = nn.ReLU()
        
        self.loss_fn = nn.CrossEntropyLoss()

        for f in self.fc:
            initialize_weights(f)

        if self.hparams.batch_normalization:
            print ("using batch normalization on output head")
            self.bn = [nn.BatchNorm1d(i) for i in self.hparams.hidden_layer_sizes]
            self.bn = nn.ModuleList(self.bn)
            initialize_weights(self.bn)




    def forward(self, x):
        for i,f in enumerate(self.fc[:-1]):
            x = f(x)
            if self.hparams.batch_normalization:
                x = self.bn[i](x)
            x = self.act(x)      

            if self.hparams.dropout!=0:
                x = self.dropout(x)

        logits = self.fc[-1](x)
        return logits

    def get_nb_input_channels(self):
        raise NotImplementedError

    def get_aggregation_field_size(self):
        raise NotImplementedError

    def get_nb_output_neurons(self):
        raise NotImplementedError

    def aggregate_field(self, field):
        raise NotImplementedError

    def compute_loss(self, batch, batch_idx):
        
        aggfields, labels, chip_ids = [], [], []

        for field in iterfields_as_chip(batch, 
                                        max_fields=self.hparams.max_fields_per_batch, 
                                        skip_probability = self.hparams.skip_probability_in_train):
            aggfields.append(self.aggregate_field(field))
            labels.append(field['label'])
            chip_ids.append(field['chip_id'])

        aggfields = torch.stack(aggfields)
        labels    = torch.stack(labels).long()-1

        logits    = self.forward(aggfields)
        loss      = self.loss_fn(logits, labels)

        nbfields = len(aggfields)
        """
        if False:

            bsummary = pd.DataFrame(aggfields.detach().cpu().numpy())
            bsummary['chip_id'] = [i[0] for i in field_ids]
            bsummary['field_id'] = [i[1] for i in field_ids]
            bsummary['label'] = labels.cpu().detach().numpy()
            bsummary['timestamp'] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            bsummary.to_hdf(f"/tmp/xx/epoch_{self.current_epoch:03d}_batch_{batch_idx:05d}.hdf", "data")
        """

        return {'loss':loss, 'fields_per_batch': nbfields, 'chips_per_batch': len(np.unique(chip_ids))}

    @classmethod
    def add_model_specific_args(cls, parent_parser):

        parent_parser = super().add_model_specific_args(parent_parser)

        # whatever is not on this list can be specified through 'other_args' string json
        parser = ArgumentParser(parents=[parent_parser], add_help=False)
        parser.add_argument('--hidden_layer_sizes', type=str, default="96,96")
        parser.add_argument('--max_fields_per_batch', type=int, default=sys.maxsize)
        parser.add_argument('--skip_probability_in_train', type=float, default=0)
        parser.add_argument('--batch_normalization', type=bool, default=False)
        parser.add_argument('--dropout', type=float, default=0.)

        return parser

class NNFieldMeanAggClassifier(NNFieldAgg):

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.build_mlp()

    def get_nb_input_channels(self):
        return None # we don't care as aggregation is done with the mean

    def get_aggregation_field_size(self):
        return 192

    def get_nb_output_neurons(self):
        return 9

    def aggregate_field(self, field):
        fpixels = field['field_as_chip'].type(torch.float32)
        field_mean = (fpixels.sum(axis=(2,3))/field['area']).view(-1)
        field_mean = (field_mean-field_mean.mean()) / (field_mean.std()+1e-5)     
        return field_mean


class NNFieldMLPAggClassifier(NNFieldAgg):
    def __init__(self, *args, **kwargs):

        super().__init__(*args, **kwargs)

        self.cc_fc1 = nn.Linear(self.get_nb_input_channels(), 64)
        self.cc_fc2 = nn.Linear(64, 128)
        self.cc_fc3 = nn.Linear(128, 512)
    
        self.build_mlp()

    def get_nb_input_channels(self):
        return 192

    def get_aggregation_field_size(self):
        return 512

    def get_nb_output_neurons(self):
        return 9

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


class NNFieldMLPConcatRandomPixelsAggClassifier(NNFieldAgg):

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.build_mlp()    

    def get_aggregation_field_size(self):
        return self.get_nb_input_channels() * 10

    def get_nb_input_channels(self):
        return 192

    def get_nb_output_neurons(self):
        return 9

    def aggregate_field(self, field):

        fpixels = field['field_as_chip'].type(torch.float32)
        fpixels = fpixels[:,:,field['field_ids']==field['field_id']]
        fpixels = fpixels.view(-1,fpixels.shape[-1]).T
        idxs = torch.randint(high=len(fpixels), size=(10,))
        spixels = fpixels[idxs].view(-1)
        spixels = (spixels-spixels.mean()) / (spixels.std()+1e-5)
        return spixels


class NNFieldCNNAgg(NNFieldAgg):
    def __init__(self, *args, **kwargs):

        super().__init__(*args, **kwargs)
        assert "input_features" not in dir(self.hparams) or self.hparams.input_features == 192, "do not change input_features, the class will set it"

        print ("GLOBAL AVG POOLING", self.hparams.global_avg_pooling)
        print ("NORM INPUT        ", self.hparams.normalize_input)
        print ("BATCH NORM        ", self.hparams.batch_normalization)

        self.build_convs()

        self.act = nn.LeakyReLU()
        self.act_cnn = nn.LeakyReLU()

        # forward something through the CNN to get its output size
        field = {
                 'field_as_chip': torch.rand(16, 12, 256, 256),
                 'area': 1,
                 'field_id': 10,
                 }
        x = self.forward_field_as_chip(field).view(-1)
        self.cnn_output_len = x.shape[0]
        print ("CNN output len", self.cnn_output_len)

        self.flat = nn.Flatten()

        # build mlp
        self.build_mlp()

        self.initialize_convs()

    def initialize_convs(self):
        for k in self.conv_layers:
            initialize_weights(k)            

    def build_convs(self):
        # parse cnn spec
        self.cnn_spec = []
        for n_channels, kernel, stride in [[int(j) for j in i.split(",")] for i in self.hparams.cnn_spec.split(":") ]:
            self.cnn_spec.append( 
                {
                    "n_channels": n_channels, 
                    "kernel": kernel, 
                    "stride": stride 
                }
            )

        print ("CNN SPEC", self.cnn_spec)

        conv, bn = self.get_conv_layer()

        self.conv_layers = []
        input_channels = self.get_nb_input_channels()
        for s in self.cnn_spec:
            layer = conv (
                        input_channels, 
                        s['n_channels'], 
                        kernel_size = s['kernel'], 
                        padding = s['kernel']//2, 
                        stride = s['stride'] if conv==nn.Conv2d else (1,s['stride'], s['stride'])
                    )

            input_channels = s['n_channels']
            self.conv_layers.append(layer)
        self.conv_layers = nn.ModuleList(self.conv_layers)

        if self.hparams.conv_batch_normalization:
            self.conv_bn = [bn(s['n_channels']) for s in self.cnn_spec]
            self.conv_bn = nn.ModuleList(self.conv_bn)

    def get_nb_input_channels(self):
        return 192

    def get_aggregation_field_size(self):
        return self.cnn_output_len

    def forward_field_as_chip(self, field):
        x = self.get_field_as_chip(field)

        if self.hparams.normalize_input:
            xidxs = x!=0
            xmean = x[xidxs].mean()
            xstd  = x[xidxs].std()
            x[xidxs] = (x[xidxs]-xmean)/(xstd+1e-5)


        for i,cc in enumerate(self.conv_layers):
            x = cc(x)
            if self.hparams.conv_batch_normalization:
                x = self.conv_bn[i](x)
            if self.act_cnn is not None:
                x = self.act_cnn(x)
            if self.hparams.conv_dropout!=0:
                x = self.dropout(x)

        # global average pooling taking into account only non zero values
        if self.hparams.global_avg_pooling:
            x = x.sum(axis=tuple(range(2, len(x.shape)))) / (x.sum(axis=(0,1))!=0).sum() 
        return x

    def aggregate_field(self, field):
        x = self.forward_field_as_chip(field)
        x = self.flat(x)
        return x[0]

    @classmethod
    def add_model_specific_args(cls, parent_parser):

        parent_parser = super().add_model_specific_args(parent_parser)

        # whatever is not on this list can be specified through 'other_args' string json
        parser = ArgumentParser(parents=[parent_parser], add_help=False)
        parser.add_argument('--cnn_spec', type=str, default="64,3,3:64,3,2")
        parser.add_argument('--global_avg_pooling', type=bool, default=False)
        parser.add_argument('--normalize_input', type=bool, default=False)
        parser.add_argument('--conv_dropout', type=float, default=0.)
        parser.add_argument('--conv_batch_normalization', type=bool, default=False)
        return parser
   

class NNFieldCNNAggClassifier(NNFieldCNNAgg):
    def get_nb_output_neurons(self):
        return 9

    def compute_loss(self, batch, batch_idx):

        aggfields, labels, chip_ids = [], [], []


        for field in iterfields_as_chip(batch, 
                                        max_fields=self.hparams.max_fields_per_batch, 
                                        skip_probability = self.hparams.skip_probability_in_train):

            aggfields.append(self.aggregate_field(field))
            labels.append(field['label'])
            chip_ids.append(field['chip_id'])

        aggfields = torch.stack(aggfields)
        labels    = torch.stack(labels).long()-1

        nbfields = len(aggfields)

        if len(aggfields)==0:
            loss = 0
        else:
            logits    = self.forward(aggfields)
            loss      = self.loss_fn(logits, labels)

        del(labels)
        del(aggfields)
        gc.collect()
        torch.cuda.empty_cache()

        r = {
                'loss':loss, 
                'fields_per_batch': nbfields, 
                'chips_per_batch': len(np.unique(chip_ids))
               }

        # get means and stds for layer kernel weights
        lmeans = {f"layer_{i}_mean": float(next(iter(c.parameters())).mean().cpu().detach().numpy()) for i,c in enumerate(self.conv_layers)}
        lstds = {f"layer_{i}_std": float(next(iter(c.parameters())).std().cpu().detach().numpy()) for i,c in enumerate(self.conv_layers)}

        r.update(lmeans)
        r.update(lstds)
        return r


class NNFieldCNN2dAsWeightedMeanAggClassifier(NNFieldCNNAggClassifier):

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

        if self.hparams.cnn_activation=="none":
            self.act_cnn = None
        elif self.hparams.cnn_activation=="relu":
            self.act_cnn = nn.ReLU()
        elif self.hparams.cnn_activation=="lrelu":
            self.act_cnn = nn.LeakyReLU()
        elif self.hparams.cnn_activation=="tanh":
            self.act_cnn = nn.Tanh()
        else:
            raise ValueError(f"invalid activation {self.hparams.cnn_activation}")

        print ("XX cnn_freeze       ", self.hparams.cnn_freeze)
        print ("XX cnn_activation   ", self.hparams.cnn_activation)
        print ("XX cnn_zeroone_init ", self.hparams.cnn_zeroone_init)
        print ("XX cnn_csizes       ", self.hparams.cnn_csizes)
        print ("XX cnn_batchnorm    ", self.hparams.cnn_batchnorm)
        print ("XX normalize_input  ", self.hparams.normalize_input)


    def get_field_as_chip(self, field):
        x = field['field_as_chip'].float()
        x = x.view(1,192,256,256)
        x = x.transpose(2,1)
        return x

    def build_convs(self):

        self.csizes = [int(i) for i in self.hparams.cnn_csizes.split(",")]
        assert np.product(self.csizes)==256, "csizes product must be 256"

        cc = nn.ModuleList([nn.Conv2d(in_channels=256 if i==0 else 1,
                                      out_channels=1,
                                      kernel_size=(1,s),
                                      stride=(1,s)) for i,s in enumerate(self.csizes)])

        #ccc = nn.Conv2d(256,1,(1,256),1).float()
        self.conv_layers = nn.ModuleList(cc)

        if self.hparams.cnn_freeze:
            for c in self.conv_layers:
                for param in c.parameters():
                    param.requires_grad = False

        if self.hparams.cnn_batchnorm:
            self.conv_bn = nn.ModuleList([nn.BatchNorm2d(c.out_channels) \
                                          for c in self.conv_layers])

    def initialize_convs(self): 
        if self.hparams.cnn_zeroone_init:
            for c in self.conv_layers:
                zeroone_weights(c)
        else:
            for c in self.conv_layers:
                initialize_weights(c)

    def aggregate_field(self, field):

        # ----- compute the mean manually to compare with convs
        # fpixels = field['field_as_chip'].type(torch.float32)
        # field_mean = (fpixels.sum(axis=(2,3))/field['area']).view(-1)
        # field_mean = (field_mean-field_mean.mean()) / (field_mean.std()+1e-5)     
        # ------

        fsum = field['field_as_chip'].sum()
        x = self.forward_field_as_chip(field).type(torch.float32)

        x = self.flat(x)
        x = x[0] / field['area']
        x = (x-x.mean()) / (x.std()+1e-5)     
        
        #print ("XX MEAN DIFF", (x-field_mean).mean())

        return x

    @classmethod
    def add_model_specific_args(cls, parent_parser):

        parent_parser = super().add_model_specific_args(parent_parser)

        # for the moment we are building the convnet by hand so no need for a spec
        parser = ArgumentParser(parents=[parent_parser], add_help=False)
        parser.add_argument('--cnn_freeze', type=bool, default=False)
        parser.add_argument('--cnn_activation', type=str, default="none")
        parser.add_argument('--cnn_zeroone_init', type=bool, default=False)
        parser.add_argument('--cnn_csizes', type=str, default="256")
        parser.add_argument('--cnn_batchnorm', type=bool, default=False)

        parser._actions = [i for i in parser._actions if not i.dest in ["cnn_spec"]]

        return parser   


class NNFieldCNN2dAsWeightedMeanAggLatlonPredict(NNFieldCNN2dAsWeightedMeanAggClassifier):
    def get_nb_output_neurons(self):
        return 2

    def compute_loss(self, batch, batch_idx):

        aggfields, lonlats = [], []
 
        fcount = 0
        for field in iterfields_as_chip(batch, 
                                        include_lonlat = True,
                                        max_fields = self.hparams.max_fields_per_batch, 
                                        skip_probability = self.hparams.skip_probability_in_train if self.mode=="train" else 0):
            aggfields.append(self.aggregate_field(field))
            lonlats.append(field['lonlat'])

        if len(aggfields)==0:
            return {'loss': 0}

        aggfields = torch.stack(aggfields)
        lonlats    = torch.stack(lonlats)

        logits = self.forward(aggfields)
        loss   = torch.sqrt(((lonlats - logits)**2).mean())
        
        del(lonlats)
        del(aggfields)
        gc.collect()
        torch.cuda.empty_cache()

        r = {'loss':loss}

        # get means and stds for layer kernel weights
        #lmeans = {f"layer_{i}_mean": float(next(iter(c.parameters())).mean().cpu().numpy()) for i,c in enumerate(self.conv_layers)}
        #lstds = {f"layer_{i}_std": float(next(iter(c.parameters())).mean().cpu().numpy()) for i,c in enumerate(self.conv_layers)}
        #r.update(lmeans)
        #r.update(lstds)
        return r

class NNFieldCNN2dFlatAggClassifier(NNFieldCNNAggClassifier):

    def get_conv_layer(self):
        return nn.Conv2d, nn.BatchNorm2d

    def get_field_as_chip(self, field):
        x = field['field_as_chip'].float()
        x = x.view(1,192,256,256)
        return x

    def get_nb_input_channels(self):
        return 192  


class NNFieldCNN2dPerRevisitAggClassifier(NNFieldCNNAggClassifier):

    def aggregate_field(self, field):
        x = self.forward_field_as_chip(field)
        x = x.view(-1)
        return x

    def get_conv_layer(self):
        return nn.Conv2d, nn.BatchNorm2d

    def get_field_as_chip(self, field):
        x = field['field_as_chip'].float()
        return x

    def get_nb_input_channels(self):
        return 12

class NNFieldCNN3dAggClassifier(NNFieldCNNAggClassifier):

    def get_conv_layer(self):
        return nn.Conv3d, nn.BatchNorm3d

    def get_nb_input_channels(self):
        return 12

    def get_field_as_chip(self, field):
        x = field['field_as_chip'].float().transpose(0,1)
        x = x.view(1,*x.shape)
        return x

class NNFieldCNN3dAggLatlonPredict(NNFieldCNNAgg):

    def get_conv_layer(self):
        return nn.Conv3d, nn.BatchNorm3d
    
    def get_nb_input_channels(self):
        return 12

    def get_field_as_chip(self, field):
        x = field['field_as_chip'].float().transpose(0,1)
        x = x.view(1,*x.shape)
        return x

    def build_convs(self):
        super().build_convs()
        self.sigm = nn.Sigmoid()

    def get_field_as_chip(self, field):
        x = field['field_as_chip'].float().transpose(0,1)
        x = x.view(1,*x.shape)
        return x

    def get_nb_output_neurons(self):
        return 2

    def compute_loss(self, batch, batch_idx):

        aggfields, lonlats, chip_ids = [], [], []
 
        fcount = 0
        for field in iterfields_as_chip(batch, 
                                        include_lonlat = True,
                                        max_fields = self.hparams.max_fields_per_batch, 
                                        skip_probability = self.hparams.skip_probability_in_train):
            aggfields.append(self.aggregate_field(field))
            lonlats.append(field['lonlat'])
            chip_ids.append(field['chip_id'])

        if len(aggfields)==0:
            return {'loss': 0}

        nbfields = len(aggfields)

        aggfields = torch.stack(aggfields)
        lonlats    = torch.stack(lonlats)
        logits = self.forward(aggfields)

        loss   = torch.sqrt(((lonlats - logits)**2).mean(axis=1)).mean() 
        
        del(lonlats)
        del(aggfields)
        gc.collect()
        torch.cuda.empty_cache()

        return {
                'loss':loss, 
                'nbfields': nbfields,
                'nbchips': len(np.unique(chip_ids))
                }



class NNFieldCNN2dPerRevisitUnsupervisedNeighbourMonths(NNFieldCNNAggClassifier):

    def aggregate_field(self, field):
        x = self.forward_field_as_chip(field)
        x = x.view(x.shape[0],-1)
        return x

    def get_conv_layer(self):
        return nn.Conv2d, nn.BatchNorm2d

    def get_field_as_chip(self, field):
        x = field['field_as_chip'].float()
        return x

    def get_nb_input_channels(self):
        return 12
    
    def compute_loss(self, batch, batch_idx):

        dist = lambda x,y: torch.abs(x-y).mean()
        
        floss = []
        for field in iterfields_as_chip(batch, 
                                        include_lonlat = True,
                                        max_fields = self.hparams.max_fields_per_batch, 
                                        skip_probability = self.hparams.skip_probability_in_train if self.mode=="train" else 0):
            
            femb = self.aggregate_field(field)
            pos, neg = [], []
            for i in range(femb.shape[0]):
                for j in range(i):
                    d = dist(femb[i], femb[j])
                    if i-j>1: 
                        neg.append(d)
                    else:
                        pos.append(d)
            floss.append(- torch.stack(neg).mean() + torch.stack(pos).mean())

        loss = torch.stack(floss).mean()

        gc.collect()
        torch.cuda.empty_cache()

        return {'loss':loss}