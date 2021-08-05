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
from wfe.datamodules.datasets.sentinel_datasets import S2_MEAN
from wfe.datamodules.datasets.sentinel_datasets import S2_STD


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


def make_input_grid(imgs, N_samples, idx):

    # de-normalize
    im_data = np.transpose(imgs[:, idx, :, :], [0, 2, 3, 1])*S2_STD[idx] + S2_MEAN[idx]
    im_data = np.transpose(im_data, [0, 3, 1, 2])

    return torch.from_numpy((im_data[:N_samples, ...]/3500*255).clip(0, 255).astype(np.uint8))


def make_output_grid(Y, cmap, N_samples):
    im = np.zeros((Y.shape[0], Y.shape[1], Y.shape[2], 3), dtype=np.uint8)

    for kk, vv in cmap.items():
        im[Y == kk, :] = np.array(vv)

    return torch.from_numpy(np.transpose(im[:N_samples, ...], [0, 3, 1, 2]))


class SupervisedSegLightning(LightningModule):

    def __init__(
        self,
        backbone: nn.Module,
        vis_params: Dict,
        image_key: str,
        target_key: str,
        **kws,
    ) -> None:
        super().__init__()
        # self.save_hyperparameters()  # in self.hparams
        self.backbone = backbone
        self.image_key = image_key
        self.target_key = target_key
        self.vis_params = vis_params

        self.loss = torch.nn.CrossEntropyLoss()
        self.cms: list = []
        self.val_losses: list = []

    def forward(self, x: Tensor) -> Tensor:
        ''' Inference/predictions. '''
        return self.backbone(x)

    def configure_optimizers(self) -> dict:
        # self.hparams available because we called self.save_hyperparameters()

        optimizer = optim.RMSprop(self.parameters(), lr=self.backbone.hparams['lr'], weight_decay=1e-8, momentum=0.9)

        return {'optimizer': optimizer}  # , "lr_scheduler": scheduler, "monitor": "val/loss"}

    def training_step(self, batch: dict, batch_idx: int) -> Tensor:

        imgs = batch[self.image_key]
        targets = batch[self.target_key]

        Y_hat = self(imgs)
        loss = self.loss(Y_hat, targets)

        self.logger.experiment.add_scalar(
            'trn/loss', loss.to('cpu').detach().numpy() /
            batch[self.image_key].shape[0], self.global_step,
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

        imgs = batch[self.image_key]
        targets = batch[self.target_key]

        Y_hat = self(imgs)
        loss = self.loss(Y_hat, targets)

        cm = confusion_matrix(
            targets.view(-1, 1).to('cpu').numpy(),
            torch.argmax(Y_hat, axis=1).view(-1, 1).to('cpu').numpy(),
            labels=list(self.vis_params['NAMES'].keys()),
        )

        self.cms.append(cm)
        self.val_losses.append(loss.detach().to('cpu').numpy()/batch[self.image_key].shape[0])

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

        # accuracies
        acc_dict = dict(zip(list(self.vis_params['NAMES'].values()), np.diag(cm)/cm.sum(axis=1)))
        self.logger.experiment.add_scalars('val/acc', acc_dict, self.global_step)

    def test_step(self, batch: dict, batch_idx: int) -> Tensor:
        return self.training_step(batch, batch_idx)
