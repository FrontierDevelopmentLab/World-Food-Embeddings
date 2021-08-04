import torch
#import wandb

from argparse import ArgumentParser
from pytorch_lightning import LightningModule, Callback
from torch import nn, Tensor
from torch.nn import functional as F
from torch.utils.data import DataLoader
from torch.optim.lr_scheduler import ReduceLROnPlateau
from typing import Optional, Tuple
from pytorch_lightning.trainer import Trainer
from torch import optim
from torchmetrics import MetricCollection, Accuracy


class UNetLightning(LightningModule):

    def __init__(self, backbone: nn.Module,  **kws) -> None:
        super().__init__()
        #self.save_hyperparameters()  # in self.hparams
        self.backbone = backbone
        
    def forward(self, x: Tensor) -> Tensor:
        ''' Inference/predictions. '''
        return self.backbone(x)

    def configure_optimizers(self) -> dict:
        # self.hparams available because we called self.save_hyperparameters()

        optimizer = optim.RMSprop(self.parameters(), lr=self.backbone.hparams['lr'], weight_decay=1e-8, momentum=0.9)
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, 'min', patience=2)

        return {"optimizer": optimizer}#, "lr_scheduler": scheduler, "monitor": "val/loss"}


    def step(self, batch: tuple, batch_idx: int) -> Tensor:

        imgs = batch[self.backbone.image_key]
        true_masks = batch[self.backbone.mask_key]
        imgs       = imgs.type(torch.float32)
        true_masks = true_masks.type(torch.long)

        if len(true_masks.shape)==4:
            assert true_masks.shape[1] == 1, "4D masks must have only one channel"
            true_masks = true_masks[:,0,:,:]

        masks_pred = self(imgs)
        loss = self.backbone.loss(masks_pred, true_masks)
        
        masks_pred_as_label = masks_pred.argmax(axis=1)
        #print (masks_pred.shape, masks_pred_as_label.shape, true_masks.shape)

        iou = torch.sum(masks_pred_as_label*true_masks)/torch.sum(((masks_pred_as_label+true_masks)>0))
        pixel_acc = torch.mean ((masks_pred_as_label==true_masks).type(torch.float32))
        return {'loss': loss, 'iou': iou}

    def training_step(self, batch: tuple, batch_idx: int) -> Tensor:
        r = self.step(batch, batch_idx)
        self.log_dict({f'train/{k}':v for k,v in r.items()}, on_step=True, on_epoch=True, prog_bar=True)
        return r

    def validation_step(self, batch: tuple, batch_idx: int) -> Tensor:
        r = self.step(batch, batch_idx)
        self.log_dict({f'val/{k}':v for k,v in r.items()}, on_step=False, on_epoch=True, prog_bar=True)
        return r


#    def validation_epoch_end(self, validation_step_output: dict) -> None:
#        """ Runs at the end of a validation epoch. """
#        instance_loss = [i['val/loss'].to("cpu") for i in validation_step_output]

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
