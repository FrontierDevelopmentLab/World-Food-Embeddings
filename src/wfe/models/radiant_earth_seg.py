from argparse import ArgumentParser

import torch
import torch.nn as nn
import torchmetrics
from kornia.losses import focal_loss
from pl_bolts.models.vision.unet import UNet
from pytorch_lightning import LightningModule
from torch.nn import BCEWithLogitsLoss
from torch.nn import CrossEntropyLoss
from torch.nn.functional import cross_entropy


def fields_cross_entropy(chip, labels, field_ids):
    # chip -> (B, C, H, W) donde C es 10 (los labels) (1,9, Mask)
    # labels -> (B, H, W) (1, Mask)
    # field_ids -> (B, H, W) (1, Mask)
    # primero tengo que extraer los campos
    fields, f_labels = extract_fields(
        chip.squeeze(),
        labels.squeeze(),
        field_ids.squeeze(),
    )
    # fields -> List[(mC, fH, fW)] donde mC es el avg de los labels para ese field.
    # f_label -> List[L] scalar repreenting the label for that field
    return cross_entropy(fields, f_labels.long())


def extract_fields(chips, labels, field_ids):
    fields = []
    field_labels = []

    for fid in torch.unique(field_ids):
        if fid != 0:
            mask = field_ids == fid
            field = chips[:, mask]  # torch.masked_select(chip, mask)
            label = labels[mask].max()
            # field = field.reshape(10, -1)
            field_preds = field.mean(axis=1)
            fields.append(field_preds)
            field_labels.append(label)
    return torch.stack(fields), torch.stack(field_labels)


class RadiantEarthSegment(LightningModule):
    def __init__(
        self,
        lr: float = 0.01,
        num_classes: int = 19,
        input_channels: int = 3,
        num_layers: int = 5,
        features_start: int = 64,
        bilinear: bool = False,
        pre_model: nn.Module = None,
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
        self.num_layers = num_layers
        self.features_start = features_start
        self.bilinear = bilinear
        self.lr = lr
        self.pre_model = pre_model

        # CrossEntropyLoss(weight=torch.Tensor([1.16099583, 0.69559628, 1.22305057, 0.39957159, 1.18967825,
        self.criterion = focal_loss
        #    1.17309686, 0.90341817, 6.47006833, 2.34590941]))  # fields_cross_entropy
        self.net = UNet(
            num_classes=num_classes,
            input_channels=input_channels,
            num_layers=self.num_layers,
            features_start=self.features_start,
            bilinear=self.bilinear,
        )

    def forward(self, x):
        return self.net(x)

    def training_step(self, batch, batch_nb):
        chip = batch["chip"]
        labels = batch["labels"]  # (B, 1, H, W)
        field_ids = batch["field_ids"]

        pred = self(chip)

        mask = labels != 0
        labels = (labels[mask] - 1).unsqueeze(0)
        field_ids = field_ids[mask].unsqueeze(0)
        pred = pred.transpose(0, 1)[:, mask].unsqueeze(0)

        loss = self.criterion(
            torch.softmax(pred, -1),
            labels.long(),
        )  # fields_cross_entropy(pred, labels, field_ids)  #

        self.log("train/loss", loss, prog_bar=True)

        return loss

    def validation_step(self, batch, batch_idx):
        chip = batch["chip"]
        labels = batch["labels"].long()  # (B, 1, H, W)
        field_ids = batch["field_ids"]

        pred = self(chip)

        mask = labels != 0
        labels = (labels[mask]).unsqueeze(0)
        field_ids = field_ids[mask].unsqueeze(0)
        pred = pred.transpose(0, 1)[:, mask].unsqueeze(0)
        loss = self.criterion(
            torch.softmax(pred, -1),
            labels.long(),
        )  # fields_cross_entropy(pred, labels, field_ids)  #

        f_loss = fields_cross_entropy(pred, labels, field_ids)
        self.log("val/loss", loss, prog_bar=True)
        self.log("val/f_loss", f_loss, prog_bar=True)
        return loss

    def configure_optimizers(self):
        opt = torch.optim.AdamW(self.parameters(), lr=self.lr)
        # sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=10)
        return opt  # [opt],[sch]

    @staticmethod
    def add_model_specific_args(parent_parser):
        parser = ArgumentParser(parents=[parent_parser], add_help=False)
        parser.add_argument(
            "--lr",
            type=float,
            default=0.01,
            help="adam: learning rate",
        )
        parser.add_argument(
            "--num_layers",
            type=int,
            default=5,
            help="number of layers on u-net",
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
