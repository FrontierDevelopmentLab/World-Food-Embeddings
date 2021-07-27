import torch
from pytorch_lightning import LightningModule
from torch.nn import BCEWithLogitsLoss
from wfe.models.modules.simple_cnn import CNN3D
from wfe.models.modules.unet3d import UNet3D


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
        self.log('train/loss', loss, prog_bar=True)
        return loss

    def validation_step(self, batch, batch_idx):
        img_stack = batch[0]
        label = batch[1]
        pred = self(img_stack)
        loss = self.criterion(pred, label)
        self.log('val/loss', loss, prog_bar=True)
        return loss

    def configure_optimizers(self):
        params = set(self.model.parameters())
        optimizer = torch.optim.Adam(params, lr=1e-3, weight_decay=1e-4)
        return optimizer


def get_model(in_channels, model_choice='UNet3D'):
    if model_choice == 'CNN3D':
        model = CNN3D(in_channels)

    if model_choice == 'UNet3D':
        model = UNet3D(in_channels)
    return model
