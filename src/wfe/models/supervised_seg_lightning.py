import torch
#import wandb

from argparse import ArgumentParser
from pytorch_lightning import LightningModule, Callback
from torch import nn, Tensor
from torch.nn import functional as F
from torch.utils.data import DataLoader
from torch.optim.lr_scheduler import ReduceLROnPlateau
from typing import Optional, Tuple, Dict
from pytorch_lightning.trainer import Trainer
from torch import optim
from torchmetrics import MetricCollection, Accuracy

def plot_confusion_matrix(cm):
    return 0

def make_input_grid(imgs, N_samples, S2_MEAN, S2_STD, idx):
    
    # de-normalize
    im_data = np.transpose(imgs[:,idx,:,:],[0,2,3,1])*S2_STD[idx] + S2_MEAN[idx]
    
    return torch.from_numpy((im_data[:N_samples,...]/3500*255).clip(0,255), dtype=np.uint8)

def make_output_grid(Y, cmap):
    im = np.zeros((N_samples,Y.shape[1],Y.shape[2],3), dtype=np.uint8)

    for kk,vv in cmap.items():
        im[Y==k,:] = np.array(vv)

    return torch.from_numpy(im)


class SupervisedSegLightning(LightningModule):

    def __init__(self, backbone: nn.Module, vis_params: Dict, **kws) -> None:
        super().__init__()
        #self.save_hyperparameters()  # in self.hparams
        self.backbone = backbone
        self.cms = []
        self.val_losses = []
        
    def forward(self, x: Tensor) -> Tensor:
        ''' Inference/predictions. '''
        return self.backbone(x)

    def configure_optimizers(self) -> dict:
        # self.hparams available because we called self.save_hyperparameters()

        optimizer = optim.RMSprop(self.parameters(), lr=self.backbone.hparams['lr'], weight_decay=1e-8, momentum=0.9)
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, 'min', patience=2)

        return {"optimizer": optimizer}#, "lr_scheduler": scheduler, "monitor": "val/loss"}


    def training_step(self, batch: tuple, batch_idx: int) -> Tensor:

        imgs = batch[self.backbone.image_key]
        true_masks = batch[self.backbone.mask_key]
        imgs       = imgs.type(torch.float32)
        true_masks = true_masks.type(torch.long)

        if len(true_masks.shape)==4:
            assert true_masks.shape[1] == 1, "4D masks must have only one channel"
            true_masks = true_masks[:,0,:,:]

        masks_pred = self(imgs)
        loss = self.backbone.loss(masks_pred, true_masks)

        self.logger.expeirment.add_scalar('trn/loss', loss.to('cpu').numpy()/batch.shape[0], self.global_step)

        if (self.global_step % 40==0) and (str(self.device)=='cuda:0'):

            # log the input grid
            self.logger.exeriment.add_images('input_rgb',make_input_grid(imgs.to('cpu').numpy(), self.N_samples), self.global_step)

            # log the output target grid
            self.logger.experiment.add_images('output_targets', make_output_grid(true_masks.to('cpu').numpy(), cmap), self.global_step)

            # log the output predictions grid
            self.logger.experiment.add_images('output_prediction',make_output_grid(torch.argmax(masks_pred, axis=1).to('cpu').numpy(),cmap), self.global_step)


        return {'loss': loss}

    def validation_step(self, batch: tuple, batch_idx: int) -> Tensor:
        k = self.training_step(batch, batch_idx)

        imgs = batch[self.backbone.image_key]
        true_masks = batch[self.backbone.mask_key]
        imgs       = imgs.type(torch.float32)
        true_masks = true_masks.type(torch.long)

        if len(true_masks.shape)==4:
            assert true_masks.shape[1] == 1, "4D masks must have only one channel"
            true_masks = true_masks[:,0,:,:]

        masks_pred = self(imgs)
        loss = self.backbone.loss(masks_pred, true_masks)

        cm = confusion_matrix(
            true_masks.view(-1,1).to('cpu').numpy(), 
            torch.argmax(masks_pred,axis=1).view(-1,1).to('cpu').numpy()
        )

        self.cms.append(cm)
        self.val_losses.append(loss)

        return {'val/loss': loss.to('cpu').numpy()/batch.shape[0]}


    def validation_epoch_end(self, validation_step_output: dict) -> None:
        """ Runs at the end of a validation epoch. """
        
        ### log validation loss, accuracy, and confusion matrix

        # validation loss
        self.logger.experiment.add_scalar('trn/loss', np.mean(self.val_losses), self.global_step)

        # confusion matrix
        cm = np.stack(self.cms).sum(axis=0)
        cm_fig = plot_confusion_matrix(cm/cm.sum(axis=1), self.backbone.groups.keys())
        self.logger.experiment.add_figure('val/confusion_matrix', cm_fig, self.global_step)

        # accuracies
        acc_dict = dict(zip(self.backbone.groups.keys(),np.diag(cm)/cm.sum(axis=1)))
        self.logger.experiment.add_scalars('val/acc',acc_dict, self.global_step)


    def test_step(self, batch: tuple, batch_idx: int) -> Tensor:
        return self.training_step(batch, batch_idx)

    @staticmethod
    def add_model_specific_args(parent_parser: ArgumentParser) -> ArgumentParser:
        parser = ArgumentParser(parents=[parent_parser], add_help=False)
        parser.add_argument('--model', type=str, default='CNN')
        parser.add_argument('--learning_rate', type=float, default=1e-4)
        parser.add_argument('--learning_rate_decay', type=float, default=0.5)
        parser.add_argument('--learning_rate_patience', type=int, default=10)
        parser.add_argument('--hidden_channels', default=16, type=int)
        parser.add_argument('--residual_layers', default=3, type=int)
        parser.add_argument('--input_size', default=(32, 32), type=Tuple[int, int])
        parser.add_argument('--kernel_size', default=3, type=int)
        return parser



class ImagePredictionLogger(Callback):

    def __init__(self, val_dataloader: DataLoader, test_dataloader: DataLoader) -> None:
        super().__init__()
        self.val_dataloader = val_dataloader
        self.test_dataloader = test_dataloader


    def to(self, batch: tuple, device: torch.device) -> dict:
        """ Move all batch tensors to device. """
        return tuple([t.to(device) for t in batch])


    def _on_epoch_end(
        self,
        prefix: str,
        batch: dict,
        trainer: Trainer,
        pl_module: LightningModule,
    ) -> None:
        x, y = batch
        batch = self.to(batch, pl_module.device)

        if prefix == 'val':
            metrics = pl_module.val_metrics
        elif prefix == 'test':
            metrics = pl_module.test_metrics

        loss_output = pl_module.loss(batch, metrics, prefix=prefix)
        instance_acc = loss_output['metrics'][f'{prefix}/Accuracy']
        instance_loss = loss_output['loss']
        y_prob_hat = loss_output['y_prob_hat']

        log = trainer.logger.experiment.log
#         if trainer.global_step < 1:
#             log({f"{prefix}/image": [wandb.Image(_x, caption=f"image") for _x in x],
#                  #"global_step": trainer.global_step,
#                 }, commit=False)

        if trainer.global_step % 1 == 0:
            log({f"{prefix}/image": [wandb.Image(_x, caption=f"pred:{str(l)}") for _x, l in zip(x, y_prob_hat.to("cpu"))],
                 #"global_step": trainer.global_step,
                }, commit=False)


    def on_validation_epoch_end(self, trainer: Trainer, pl_module: LightningModule) -> None:
        for batch in self.val_dataloader:
            self._on_epoch_end(prefix='val', batch=batch, trainer=trainer, pl_module=pl_module)


    def on_test_epoch_end(self, trainer: Trainer, pl_module: LightningModule) -> None:
        for batch in self.test_dataloader:
            self._on_epoch_end(prefix='test', batch=batch, trainer=trainer, pl_module=pl_module)
