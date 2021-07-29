import torch
import torchmetrics
from pytorch_lightning import LightningModule
from torch.nn import BCEWithLogitsLoss
from wfe.models.modules.simple_cnn import CNN3D
from wfe.models.modules.unet3d import UNet3D
from wfe.models.modules.unet3d_encoder import UNet3DEncoder


class SegmentationModel(LightningModule):
    def __init__(self, in_channels):
        super().__init__()
        self.criterion = BCEWithLogitsLoss()
        self.model = get_model(in_channels)

    def forward(self, x):
        res = self.model(x)
        return res

    def training_step(self, batch, batch_idx):
        img_stack = batch[0]
        label = batch[1]
        pred = self(img_stack)
        loss = self.criterion(pred, label)

        sig_pred = torch.sigmoid(pred)

        acc = torchmetrics.functional.accuracy(sig_pred, label.int())
        iou = torchmetrics.functional.iou(sig_pred, label.int())

        self.log('train/loss', loss, prog_bar=True)
        self.log('train/acc', acc, prog_bar=True)
        self.log('train/iou', iou, prog_bar=True)
        return loss

    def validation_step(self, batch, batch_idx):
        img_stack = batch[0]
        label = batch[1]
        pred = self(img_stack)
        loss = self.criterion(pred, label)

        sig_pred = torch.sigmoid(pred)

        acc = torchmetrics.functional.accuracy(sig_pred, label.int())
        iou = torchmetrics.functional.iou(sig_pred, label.int())

        self.log('val/loss', loss, prog_bar=True)
        self.log('val/acc', acc, prog_bar=True)
        self.log('val/iou', iou, prog_bar=True)
        return loss

    def configure_optimizers(self):
        params = set(self.model.parameters())
        optimizer = torch.optim.Adam(params, lr=1e-3, weight_decay=1e-4)
        return optimizer


def get_model(in_channels, model_choice='UNet3D'):
    if model_choice == 'CNN3D':
        model = CNN3D(in_channels)

    if model_choice == 'UNet3D':
        encoder = UNet3DEncoder(in_channels=3)
        model = UNet3D(encoder)
    return model
