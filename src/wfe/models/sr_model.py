from argparse import ArgumentParser

import torch
import torch.nn as nn
from kornia.losses.psnr import PSNRLoss
from pytorch_lightning import LightningModule


class SRModel(LightningModule):
    def __init__(
        self,
        model: nn.Module = None,
        lr: float = 0.0001,
        **kwargs,
    ):
        """
        Basic model for SR. Uses a backone and calculates a L1 loss
        Args:
            model: model to use for SR (default None)
            lr: learning (default 0.01)
        """
        super().__init__()

        self.model = model
        self.lr = lr

        self.criterion = PSNRLoss(10000)

    def forward(self, x):
        return self.model(x)

    def training_step(self, batch, batch_nb):
        lr = batch['lr']
        hr = batch['hr']  # (B, 1, H, W)

        sr = self(lr)
        loss = self.criterion(sr, hr)
        self.log('train/loss', loss, prog_bar=True)

        return loss

    def validation_step(self, batch, batch_idx):
        lr = batch['lr']
        hr = batch['hr']  # (B, 1, H, W)

        sr = self(lr)
        loss = self.criterion(sr, hr)
        self.log('val/loss', loss, prog_bar=True)

        return loss

    def configure_optimizers(self):
        opt = torch.optim.Adam(self.model.parameters(), lr=self.lr)
        # sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=10)
        return opt

    @staticmethod
    def add_model_specific_args(parent_parser):
        parser = ArgumentParser(parents=[parent_parser], add_help=False)
        parser.add_argument(
            '--lr',
            type=float,
            default=0.001,
            help='adam: learning rate',
        )

        return parser
