import torch
import wandb

from argparse import ArgumentParser
from pytorch_lightning import LightningModule, Callback
from pytorch_lightning.trainer import Trainer
from pytorch_lightning.loggers import LoggerCollection
from pytorch_lightning.loggers import WandbLogger

from torch import nn, Tensor
from torch.nn import functional as F
from torch.utils.data import DataLoader
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch import optim
from torchmetrics import MetricCollection, Accuracy

from typing import Optional, Tuple
import numpy as np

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


    def step(self, batch: tuple, batch_idx: int, log_prefix: str) -> Tensor:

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

        iou = torch.sum(masks_pred_as_label*true_masks)/torch.sum(((masks_pred_as_label+true_masks)>0))
        pixel_acc = torch.mean ((masks_pred_as_label==true_masks).type(torch.float32))

        log_metrics = {f'{log_prefix}_loss': loss, 
                       f'{log_prefix}_iou': iou, 
                       f'{log_prefix}_pixel_acc': pixel_acc}

        if log_prefix == 'train':
            self.log_dict(log_metrics, on_step=True, on_epoch=True, prog_bar=False)
        else:
            self.log_dict(log_metrics, on_step=False, on_epoch=True, prog_bar=False)

        return loss

    def training_step(self, batch, batch_idx):
        """
        for pid,cid in zip (batch['patch_id'], batch['chip_start']):
            fname = f"{pid}__{cid}"
            with open(f"/tmp/aa/{fname}", "w") as f:
                f.write("ok")
        """
        return self.step(batch, batch_idx, log_prefix="train")

    def validation_step(self, batch, batch_idx):
        return self.step(batch, batch_idx, log_prefix="val")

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


def get_wandb_logger(trainer: Trainer) -> WandbLogger:
    """Safely get Weights&Biases logger from Trainer."""
    if isinstance(trainer.logger, WandbLogger):
        return trainer.logger
    if isinstance(trainer.logger, LoggerCollection):
        for logger in trainer.logger:
            if isinstance(logger, WandbLogger):
                return logger
    raise Exception(
        'You are using wandb related callback, but WandbLogger was not found for some reason...',
    )

class LogImagePredictions(Callback):
    """Logs a validation batch and their predictions to wandb.
    Example adapted from:
        https://wandb.ai/wandb/wandb-lightning/reports/Image-Classification-using-PyTorch-Lightning--VmlldzoyODk1NzY
    """
    def __init__(self, num_samples: int = 8,
                 image_key: str = 'image', 
                 mask_key: str = 'mask'):
        super().__init__()
        self.num_samples = num_samples
        self.ready = True
        self.image_key = image_key
        self.mask_key  = mask_key

    def on_sanity_check_start(self, trainer, pl_module):
        self.ready = False

    def on_sanity_check_end(self, trainer, pl_module):
        """Start executing this callback only after all validation sanity checks end."""
        self.ready = True

    def on_validation_epoch_end(self, trainer, pl_module):
        if self.ready:
            logger = get_wandb_logger(trainer=trainer)
            experiment = logger.experiment

            # get a validation batch from the validation dat loader
            # val_samples = next(iter(trainer.datamodule.val_dataloader()))
            for val_samples in trainer.datamodule.val_dataloader():
                if np.random.random()>0.8:
                    break

            val_imgs, val_labels = val_samples[self.image_key], val_samples[self.mask_key]

            # run the batch through the network
            val_imgs = val_imgs.to(device=pl_module.device)
            preds = pl_module(val_imgs).argmax(axis=1)
            # log the images as wandb Image
            experiment.log(
                {
                    'inputs': [
                        wandb.Image(x, caption='input')
                        for x in val_imgs[: self.num_samples, [0,1,2], :, :]
                    ],
                    'y_preds': [
                        wandb.Image(x.float(), caption='y_pred')
                        for x in preds[: self.num_samples]
                    ],
                    'y_true': [
                        wandb.Image(x.float(), caption='y_true')
                        for x in val_labels[: self.num_samples]
                    ],
                },
            )
