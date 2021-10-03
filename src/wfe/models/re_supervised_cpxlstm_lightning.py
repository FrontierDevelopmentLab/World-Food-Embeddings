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


class RESupLightning(LightningModule):

    def __init__(
        self,
        params: Dict,
        **kws,
    ) -> None:
        super().__init__()
        # self.save_hyperparameters()  # in self.hparams
        self.params=params
        self.vis_params = params['vis_params']
        
        weights = np.ones(params['N_classes']).astype(np.float32)
        weights[0]=0.
        weights = weights/weights.sum()

        self.loss_fn = torch.nn.CrossEntropyLoss(weight=torch.from_numpy(weights))
        self.cms: list = []
        self.val_losses: list = []
        self.val_fieldwise: list = []
        
        # build model
        if params['model_choice']=='conv_px_lstm':
            self.model = ConvPxLSTM(params['model'][params['model_choice']])
        elif params['model_choice']=='conv_lstm':
            self.model = REConvLSTM(**params['model'][params['model_choice']])
            
        # maybe load weights
        
        
        self.image_key = 'chip'
        self.target_key = 'labels'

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
        targets = batch[self.target_key].long()

        Y_hat = self(imgs)
        
        loss = self.loss_fn(Y_hat, targets)

        self.logger.experiment.add_scalar(
            'trn/loss', loss.to('cpu').detach().numpy(), self.global_step,
        )

        if (self.global_step % 40 == 0) and (str(self.device) == 'cuda:0'):

            # log the input grid
            self.logger.experiment.add_images(
                'input_rgb',
                make_input_grid(
                    imgs.to('cpu').numpy(),
                    self.vis_params['N_SAMPLES'],
                    self.vis_params['VIS_BANDS'],
                ),
                self.global_step,
            )

            # log the output target grid
            self.logger.experiment.add_images(
                'output_targets',
                make_output_grid(
                    targets.to('cpu').numpy(),
                    self.vis_params['CMAP'],
                    self.vis_params['N_SAMPLES'],
                ),
                self.global_step,
            )

            # log the output predictions grid
            self.logger.experiment.add_images(
                'output_prediction',
                make_output_grid(
                    torch.argmax(Y_hat, axis=1).to('cpu').numpy(),
                    self.vis_params['CMAP'],
                    self.vis_params['N_SAMPLES'],
                ),
                self.global_step,
            )

        return {'loss': loss}

    def validation_step(self, batch: dict, batch_idx: int) -> Tensor:

        imgs = batch[self.image_key]/255.
        targets = batch[self.target_key].long()

        Y_hat = self(imgs)
        loss = self.loss_fn(Y_hat, targets)
        Y_pred = Y_hat.detach().to('cpu').numpy()
        
        #print ('Y_red shape',Y_pred.shape)

        cm = confusion_matrix(
            targets.view(-1, 1).to('cpu').numpy(),
            torch.argmax(Y_hat, axis=1).view(-1, 1).to('cpu').numpy(),
            labels=list(self.vis_params['NAMES'].keys()),
        )

        self.cms.append(cm[1:,1:])
        self.val_losses.append(loss.detach().to('cpu').numpy())
        
        for ii in range(imgs.shape[0]):
            
            sample_fields = batch['field_ids'][ii,...].to('cpu').numpy()
            batch_targets = batch[self.target_key][ii,...].to('cpu').numpy()
            #print ('sample_fields shape',sample_fields.shape)
            
            for _id in np.unique(sample_fields):
                if _id>0:
                    
                    field_targets = batch_targets[sample_fields==_id]
                    #print('field targets shape',field_targets.shape)
                    
                    self.val_fieldwise.append({
                        'target':mode(field_targets)[0][0]-1,
                        'prediction':Y_pred[ii,1:,sample_fields==_id].mean(axis=0),
                    })

        return {'val/loss': loss.to('cpu').numpy()/batch[self.image_key].shape[0]}

    def validation_epoch_end(self, validation_step_output: dict) -> None:
        """ Runs at the end of a validation epoch. """

        # log validation loss, accuracy, and confusion matrix

        # validation loss
        self.logger.experiment.add_scalar('val/loss', np.mean(self.val_losses), self.global_step)

        # confusion matrix
        cm = np.stack(self.cms).sum(axis=0)
        cm_fig = plot_confusion_matrix(cm/cm.sum(axis=1), list(self.vis_params['NAMES'].values()))
        self.logger.experiment.add_figure('val/confusion_matrix', cm_fig, self.global_step)
        plt.close('all')

        # accuracies
        acc_dict = dict(zip(list(self.vis_params['NAMES'].values()), np.diag(cm)/cm.sum(axis=1)))
        self.logger.experiment.add_scalars('val/acc', acc_dict, self.global_step)
        
        # fieldwise cross-entropy
        fields_targets = np.stack([vv['target'] for vv in self.val_fieldwise])
        fields_logits = np.stack([vv['prediction'] for vv in self.val_fieldwise])
        
        fieldwise_crossentropy = F.cross_entropy(torch.from_numpy(fields_logits),torch.from_numpy(fields_targets).long())
        self.logger.experiment.add_scalar('val/fieldwise_crossentropy', fieldwise_crossentropy.numpy(), self.global_step)
        
        self.cms = []
        self.val_losses = []

    def test_step(self, batch: dict, batch_idx: int) -> Tensor:
        return self.training_step(batch, batch_idx)




def plot_confusion_matrix(cm, target_names):
    fig, ax = plt.subplots(1, 1, figsize=(12, 12))

    cmap = plt.get_cmap('Blues')

    im_ = ax.imshow(cm, interpolation='nearest', cmap=cmap)

    fig.colorbar(im_, ax=ax)

    if target_names is not None:
        tick_marks = np.arange(len(target_names))
        plt.xticks(tick_marks, target_names, rotation=45)
        plt.yticks(tick_marks, target_names)

    thresh = cm.max() / 2
    for i, j in itertools.product(range(cm.shape[0]), range(cm.shape[1])):

        plt.text(
            j, i, f'{cm[i, j]:0.2f}',
            horizontalalignment='center',
            color='white' if cm[i, j] > thresh else 'black',
        )

    plt.tight_layout()
    plt.ylabel('True label')
    plt.xlabel('Predicted label')

    return fig


def make_input_grid(imgs, N_samples, vis_bands):

    # de-normalize
    im_data = imgs[:, -1, vis_bands, :, :] #, [0, 2, 3, 1])
    #im_data = np.transpose(im_data, [0, 3, 1, 2])

    return torch.from_numpy((im_data[:N_samples, ...]*255*1.3).clip(0, 255).astype(np.uint8))


def make_output_grid(Y, cmap, N_samples):
    im = np.zeros((Y.shape[0], Y.shape[1], Y.shape[2], 3), dtype=np.uint8)

    for kk, vv in cmap.items():
        im[Y == kk, :] = np.array(vv)

    return torch.from_numpy(np.transpose(im[:N_samples, ...], [0, 3, 1, 2]))


