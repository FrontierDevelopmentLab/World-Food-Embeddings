from argparse import ArgumentParser

import torch

from pytorch_lightning import LightningModule
from torch.nn import MSELoss
import torch

from wfe.models.wdsrnet3D_model import WDSRnet3D


class RadiantEarthFillHoles(LightningModule):
    def __init__(
        self,
        lr: float = 0.01,
        input_channels: int = 3,
        num_layers: int = 5,
        features_start: int = 256,
        bilinear: bool = False,
        **kwargs,
    ):
        """
        Basic model for semantic segmentation. Uses UNet architecture by default.
        The default parameters in this model are for the KITTI dataset. Note, if you'd like to use this model as is,
        you will first need to download the KITTI dataset yourself. You can download the dataset `here.
        <http://www.cvlibs.net/datasets/kitti/eval_semseg.php?benchmark=semantics2015>`_
        Implemented by:
            - `Annika Brundyn <https://github.com/annikabrundyn>`_
        Args:
            num_layers: number of layers in each side of U-net (default 5)
            features_start: number of features in first layer (default 64)
            bilinear: whether to use bilinear interpolation (True) or transposed convolutions (default) for upsampling.
            lr: learning (default 0.01)
        """
        super().__init__()
        self.input_channels = input_channels
        self.num_layers = int(num_layers)
        self.features_start = int(features_start)
        self.bilinear = bilinear
        self.lr = lr
        self.model = WDSRnet3D(
            input_channels,
            self.features_start,
            12,
            6,
            1,
            out_classes=None,
            **kwargs,
        )

        self.criterion = MSELoss()  # DiceLoss(normalization="softmax")

    def forward(self, x):
        # x = x.unsqueeze(1)
        return self.model(x)

    def calculate_loss(self, batch):
        chip = batch["chip"]  # (B, C, H, W)
        labels = batch["labels"]  # (B, H, W)

        preds = self(chip)  # B, T, C, H, W

        loss = self.criterion(preds, labels)
        return loss

    def training_step(self, batch, batch_nb):
        loss = self.calculate_loss(batch)
        self.log("train/loss", loss, prog_bar=True)
        return loss

    def validation_step(self, batch, batch_idx):
        loss = self.calculate_loss(batch)
        self.log("val/loss", loss, prog_bar=True)
        return loss

    def configure_optimizers(self):
        opt = torch.optim.Adam(self.parameters(), lr=self.lr)
        # sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=10)
        # sch = torch.optim.lr_scheduler.ExponentialLR(opt, gamma=0.99)
        return opt  # [sch]

    @staticmethod
    def add_model_specific_args(parent_parser):
        parser = ArgumentParser(parents=[parent_parser], add_help=False)
        parser.add_argument(
            "--lr", type=float, default=0.01, help="adam: learning rate",
        )
        parser.add_argument(
            "--num_layers", type=int, default=5, help="number of layers on u-net",
        )
        parser.add_argument(
            "--features_start",
            type=float,
            default=64,
            help="number of features in first layer",
        )
        parser.add_argument(
            "--bilinear",
            action="store_true",
            default=False,
            help="whether to use bilinear interpolation or transposed",
        )

        return parser

