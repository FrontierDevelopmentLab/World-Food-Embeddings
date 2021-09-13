from pytorch_lightning import LightningModule
from torch import nn
import torch
from argparse import ArgumentParser
import numpy as np
from .utils import extract_fields

def load_model(model_args_path, model_path, map_location=None):

    with open(model_args_path, "rb") as f:
        args1, args2 = pickle.load(f)

    classname = args2['remodel_class']
    if classname.startswith("field_classifier."):
        classname = classname[17:]

    model = eval(f"{classname}(**args1, **args2)")
    model.load_state_dict(torch.load(model_path, map_location=map_location))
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

        if self.global_step%100 == 0:
            print ("xsaving to", self.trainer.step_checkpoint_model_path)
            torch.save(self.state_dict(), self.trainer.step_checkpoint_model_path)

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
        parser.add_argument('--optimizer', type=str, default="sgd")
        return parser


class CNNFieldClassifier(BaseModule):

    def __init__(self, *args, **kwargs):

        super().__init__(*args, **kwargs)

        timesteps = 8

        if "selected_bands" in self.hparams:
            n_input_channels = timesteps * len(self.hparams.selected_bands.split(","))
        else:
            n_input_channels = timesteps * 13

        print (f"input channels {n_input_channels}")

        if self.hparams.target_class is None:
            n_classes = 9
        else:
            n_classes = 2

        self.conv_layers   =  nn.ModuleList(
                                [nn.Conv2d(n_input_channels if i==0 else self.hparams.conv_channels, 
                                        self.hparams.conv_channels, 
                                        kernel_size=self.hparams.conv_kernel_size, 
                                        padding=self.hparams.conv_kernel_size//2, stride=2) \
                                for i in range(8)]
                            )

        self.bnconv_layers = nn.ModuleList(
                                [nn.BatchNorm2d(self.hparams.conv_channels) for _ in range(8)]
                            )
        
        self.activation = nn.ReLU()
        self.flatten = nn.Flatten()

        self.fc_layers = nn.ModuleList(
                            [nn.Linear(self.hparams.conv_channels if i==0 else self.hparams.fc_layer_size,
                                       self.hparams.fc_layer_size) \
                             for i in range(self.hparams.fc_nlayers)]   
                        )

    
        self.out_head = nn.Linear(self.hparams.fc_layer_size, n_classes)

        self.loss_fn = torch.nn.CrossEntropyLoss()


    def forward(self, x):
        for conv, bn in zip(self.conv_layers, self.bnconv_layers):
            x = conv(x)
            if x.shape[-1]>1 and x.shape[-2]>1:
                x = bn(x)
            x = self.activation(x)
            
        x = self.flatten(x)

        for fcl  in self.fc_layers:
            x = fcl(x)
            x = self.activation(x)
            
        logits = self.out_head(x)

        return logits

    def compute_loss(self, batch, batch_idx):
        batch = extract_fields(batch, 
                               padding=self.hparams.padding,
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
        parser.add_argument('--conv_kernel_size', type=int, default=3)
        parser.add_argument('--conv_channels', type=int, default=64)
        parser.add_argument('--fc_layer_size', type=int, default=129)
        parser.add_argument('--fc_nlayers', type=int, default=3)
        parser.add_argument('--padding', type=int, default=5)
        parser.add_argument('--field_min_size', type=int, default=0)
        parser.add_argument('--field_max_size', type=int, default=256**2)
        parser.add_argument('--target_class', type=int, default=None)
        return parser
