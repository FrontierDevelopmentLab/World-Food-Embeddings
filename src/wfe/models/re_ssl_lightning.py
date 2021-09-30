import itertools
from typing import Dict

import matplotlib.pyplot as plt
import numpy as np
import torch
from pytorch_lightning import LightningModule
from sklearn.metrics import confusion_matrix
from torch import nn
from torch import optim
from torch import Tensor
import torch.nn.functional as F
from scipy.stats import mode
from wfe.models.radiant_earth.conv_px_lstm import ConvPxLSTM
from wfe.models.radiant_earth.conv_lstm import REConvLSTM

def np_softmax(x):
    """Compute softmax values for each sets of scores in x."""
    e_x = np.exp(x - np.max(x))
    return e_x / e_x.sum()

def np_sigmoid(x):
    return 1/(1 + np.exp(-x))

def accuracy(b,a):
    return (np.round(b) == a).sum() / np.prod([dim for dim in a.shape])

class RESSLLightning(LightningModule):

    def __init__(
        self,
        params: Dict,
        **kws,
    ) -> None:
        super().__init__()
        # self.save_hyperparameters()  # in self.hparams
        self.params=params
        self.vis_params = params['vis_params']

        self.loss_fn = torch.nn.BCELoss()
        
        # build model
        if params['model_choice']=='conv_px_lstm':
            self.model = ConvPxLSTM(params['model'][params['model_choice']])
        elif params['model_choice']=='conv_lstm':
            self.model = REConvLSTM(**params['model'][params['model_choice']])
            
        # maybe load weights
        self.val_losses = []
        self.accuracies = []
        
        
        self.image_key = 'chip'
        self.target_key = 'pretrain_label'

    def forward(self, x: Tensor) -> Tensor:
        ''' Inference/predictions. '''
        return self.model(x)

    def configure_optimizers(self) -> dict:
        # self.hparams available because we called self.save_hyperparameters()

        optimizer = optim.Adam(self.parameters(), lr=self.params['lr'])

        return {'optimizer': optimizer}  # , "lr_scheduler": scheduler, "monitor": "val/loss"}

    def training_step(self, batch: dict, batch_idx: int) -> Tensor:
        
        # do training_step_end: https://pytorch-lightning.readthedocs.io/en/stable/advanced/multi_gpu.html

        imgs = batch[self.image_key]/255.
        targets = batch[self.target_key]

        Y_hat = self(imgs)
        
        
        loss = self.loss_fn(Y_hat, targets)

        self.logger.experiment.add_scalar(
            'ssl/trn_loss', loss.to('cpu').detach().numpy(), self.global_step,
        )

        return {'loss': loss}

    def validation_step(self, batch: dict, batch_idx: int) -> Tensor:

        imgs = batch[self.image_key]/255.
        targets = batch[self.target_key]
        
        Y_hat = self(imgs)
        loss = self.loss_fn(Y_hat, targets)

        self.val_losses.append(loss.detach().to('cpu').numpy())
        self.accuracies.append(accuracy(Y_hat.to('cpu').numpy(), targets.to('cpu').numpy()))
        

        return {'val/loss': loss.to('cpu').numpy()/batch[self.image_key].shape[0]}

    def validation_epoch_end(self, validation_step_output: dict) -> None:
        """ Runs at the end of a validation epoch. """

        # validation loss
        self.logger.experiment.add_scalar('ssl/val_loss', np.mean(self.val_losses), self.global_step)
        self.logger.experiment.add_scalar('ssl/val_accuracy', np.mean(self.accuracies), self.global_step)
        
        self.val_losses = []
        self.accuracies = []

    def test_step(self, batch: dict, batch_idx: int) -> Tensor:
        return self.training_step(batch, batch_idx)