from argparse import ArgumentParser

import torch
from pl_bolts.models.vision.unet import UNet
from pytorch_lightning import LightningModule
from torch.nn.functional import cross_entropy
from torch.nn.modules.loss import CrossEntropyLoss
from sklearn.metrics import log_loss


def fields_cross_entropy(
    masked_preds, masked_labels, masked_field_ids, reduce=torch.median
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
        label = masked_labels[f_mask][0]
        # field = field.reshape(10, -1)
        # field = torch.softmax(field, 1)

        field_preds = torch.mean(field,axis=0)#reduce(field, axis=0)[0]
        # print(f"Field_preds {fid}", torch.softmax(field_preds,-1))
        fields.append(field_preds)
        field_labels.append(label)
    fields = torch.stack(fields)
    field_labels = torch.stack(field_labels)
    return cross_entropy(fields, field_labels.long())


class RadiantEarthSegment(LightningModule):
    def __init__(
        self,
        lr: float = 0.01,
        num_classes: int = 19,
        input_channels: int = 3,
        num_layers: int = 5,
        features_start: int = 64,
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
        self.num_layers = num_layers
        self.features_start = features_start
        self.bilinear = bilinear
        self.lr = lr
        self.CE = CrossEntropyLoss()

        self.criterion = criterion
        self.field_reducer = field_reducer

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
        chip = batch["chip"]  # (B, C, H, W)
        labels = batch["labels"]  # (B, H, W)
        field_ids = batch["field_ids"]  # (B, H, W)

        # set to 0 where there are no field data
        mask = (field_ids != 0) & (labels != 0)

        B, _, H, W = chip.shape

        preds = self(chip)  # B, C, H, W

        # Get fields for field_cross_entropy
        # as labels[mask] has no 0 the classes range from 1 to 9
        # so we can rest one to put it on range 0 to 8
        masked_labels = labels[mask] - 1
        masked_preds = preds.transpose(1, 0)[:, mask]
        masked_preds = masked_preds.transpose(1, 0)  # B*H*W, num_classes
        masked_field_ids = field_ids[mask]
        if self.criterion == "field_cross_entropy":
            f_loss = torch.nn.functional.cross_entropy(
                masked_preds[:, 1:], masked_labels.long()
            )
            loss = fields_cross_entropy(
                masked_preds[:, 1:], masked_labels.long(), masked_field_ids
            )
        else:
            # # remove the 0 of masked preds
            # f_loss = fields_cross_entropy(
            #     masked_preds,
            #     masked_labels,
            #     masked_field_ids,
            #     reduce=self.field_reducer,
            # )
            f_loss = torch.nn.functional.cross_entropy(
                masked_preds[:, 1:], masked_labels.long()
            )
            loss = self.CE(preds, labels.long())

        self.log("train/loss", loss, prog_bar=True)
        self.log("train/f_loss", f_loss, prog_bar=True)

        return loss

    def validation_step(self, batch, batch_idx):
        chip = batch["chip"]  # (B, C, H, W)
        labels = batch["labels"]  # (B, H, W)
        field_ids = batch["field_ids"]  # (B, H, W)

        # set to 0 where there are no field data
        mask = (field_ids != 0) & (labels != 0)

        B, _, H, W = chip.shape

        preds = self(chip)  # B, C, H, W

        # Get fields for field_cross_entropy
        # as labels[mask] has no 0 the classes range from 1 to 9
        # so we can rest one to put it on range 0 to 8
        masked_labels = labels[mask] - 1
        masked_preds = preds.transpose(1, 0)[:, mask]
        masked_preds = masked_preds.transpose(1, 0)  # B*H*W, num_classes
        masked_field_ids = field_ids[mask]
        if self.criterion == "field_cross_entropy":
            f_loss = torch.nn.functional.cross_entropy(
                masked_preds[:, 1:], masked_labels.long()
            )
            loss = fields_cross_entropy(
                masked_preds[:, 1:], masked_labels.long(), masked_field_ids
            )
        else:
            # # remove the 0 of masked preds
            # f_loss = fields_cross_entropy(
            #     masked_preds,
            #     masked_labels,
            #     masked_field_ids,
            #     reduce=self.field_reducer,
            # )
            f_loss = torch.nn.functional.cross_entropy(
                masked_preds[:, 1:], masked_labels.long()
            )
            loss = self.CE(preds, labels.long())

        self.log("val/loss", loss, prog_bar=True)
        self.log("val/f_loss", f_loss, prog_bar=True)

        return loss

    def configure_optimizers(self):
        opt = torch.optim.AdamW(self.parameters(), lr=self.lr)
        # sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=10)
        sch = torch.optim.lr_scheduler.ExponentialLR(opt, gamma=0.99)
        return [opt], [sch]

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
