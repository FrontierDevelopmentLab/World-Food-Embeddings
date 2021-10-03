from argparse import ArgumentParser

import torch

from pytorch_lightning import LightningModule
from kornia.losses.dice import dice_loss
import torch.nn.functional as F
import os

import torch
import torch.nn as nn
from tensorboardX import SummaryWriter
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.nn import CrossEntropyLoss
from pytorch3dunet.datasets.utils import get_train_loaders
from pytorch3dunet.unet3d.losses import (
    DiceLoss,
    GeneralizedDiceLoss,
    PixelWiseCrossEntropyLoss,
)
from pytorch3dunet.unet3d.metrics import get_evaluation_metric
from pytorch3dunet.unet3d.model import ResidualUNet3D
from pytorch3dunet.unet3d.utils import (
    get_logger,
    get_tensorboard_formatter,
    create_sample_plotter,
    create_optimizer,
    create_lr_scheduler,
    get_number_of_learnable_parameters,
)
from . import utils

from wfe.models.wdsrnet3D_model import WDSRnet3D


def fields_dice(masked_preds, masked_labels, masked_field_ids, reduce=torch.median):
    # chip -> (C, N)
    # labels -> (N)
    # field_ids -> (N)
    fields = []
    field_labels = []

    for fid in torch.unique(masked_field_ids):
        f_mask = masked_field_ids == fid
        field = masked_preds.transpose(1, 0)[:, f_mask]
        field = field.transpose(1, 0)
        label = masked_labels[f_mask][0]
        # field = field.reshape(10, -1)
        # field = torch.softmax(field, 1)

        field_preds = torch.mean(field, axis=0)  # reduce(field, axis=0)[0]
        # print(f"Field_preds {fid}", torch.softmax(field_preds,-1))
        fields.append(field_preds)
        field_labels.append(label)
    fields = torch.stack(fields)
    field_labels = torch.stack(field_labels)
    return dice_loss(
        fields.unsqueeze(-1).unsqueeze(-1),
        field_labels.long().unsqueeze(-1).unsqueeze(-1),
    )


class RadiantEarthSegment(LightningModule):
    def __init__(
        self,
        model: str = "ResidualUNet3D",
        lr: float = 0.01,
        num_classes: int = 19,
        input_channels: int = 3,
        num_layers: int = 5,
        features_start: int = 256,
        bilinear: bool = False,
        criterion: str = "field_cross_entropy",
        field_reducer=torch.mean,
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
        self.num_classes = num_classes
        self.input_channels = input_channels
        self.num_layers = int(num_layers)
        self.features_start = int(features_start)
        self.bilinear = bilinear
        self.lr = lr
        self.CE = CrossEntropyLoss()
        self.model = WDSRnet3D(
            input_channels,
            self.features_start,
            12,
            6,
            1,
            out_classes=num_classes,
            **kwargs,
        )

        self.criterion = CrossEntropyLoss()  # DiceLoss(normalization="softmax")
        self.field_reducer = field_reducer

    def fields_cross_entropy(
        self, masked_preds, masked_labels, masked_field_ids, reduce=torch.median
    ):

        # chip -> (C, N)
        # labels -> (N)
        # field_ids -> (N)
        fields = []
        field_labels = []

        for fid in torch.unique(masked_field_ids):
            f_mask = masked_field_ids == fid
            field = masked_preds.transpose(1, 0)[:, f_mask]
            field = field.transpose(1, 0)
            field_label = masked_labels[f_mask & (masked_labels > 0)]
            label = field_label[0] - 1
            # field = field.reshape(10, -1)
            # field = torch.softmax(field, 1)

            field_preds = torch.median(field, axis=0)[0]  # reduce(field, axis=0)[0]
            # print(f"Field_preds {fid}", torch.softmax(field_preds,-1))
            fields.append(field_preds)
            field_labels.append(label)
        fields = torch.stack(fields)
        field_labels = torch.stack(field_labels)
        f_loss = torch.nn.functional.cross_entropy(fields, field_labels.long())
        return f_loss

    def forward(self, x):
        # x = x.unsqueeze(1)
        return self.model(x)

    def calculate_loss(self, batch):
        chip = batch["chip"]  # (B, C, H, W)
        labels = batch["labels"]  # (B, H, W)
        field_ids = batch["field_ids"]  # (B, H, W)

        # set to 0 where there are no field data
        mask = field_ids != 0
        preds = self(chip)  # B, T, C, H, W

        # Get fields for field_cross_entropy
        # as labels[mask] has no 0 the classes range from 1 to 9
        # so we can rest one to put it on range 0 to 8
        masked_labels = labels[mask]

        masked_preds = preds.transpose(1, 0)[:, mask]  # C, B, H, W
        masked_preds = masked_preds.transpose(1, 0)[:, 1:]  # B*H*W, C

        masked_field_ids = field_ids[mask]
        # preds = torch.median(preds, 1)[0]
        # labels = labels - 1
        # labels = F.one_hot(labels.long(), num_classes=10)
        # labels = labels.permute((0, 3, 1, 2))
        # print(preds.shape, labels.shape)
        loss = self.criterion(preds, labels.long())
        f_loss = self.fields_cross_entropy(
            masked_preds, masked_labels.long(), masked_field_ids,
        )
        return loss, f_loss

    def training_step(self, batch, batch_nb):
        loss, f_loss = self.calculate_loss(batch)
        self.log("train/loss", loss, prog_bar=True)
        self.log("train/f_loss", f_loss, prog_bar=True)
        return loss

    def validation_step(self, batch, batch_idx):
        loss, f_loss = self.calculate_loss(batch)
        self.log("val/loss", loss, prog_bar=True)
        self.log("val/f_loss", f_loss, prog_bar=True)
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

