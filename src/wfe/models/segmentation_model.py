import torch
import torchmetrics
from pytorch_lightning import LightningModule
from torch.nn import BCEWithLogitsLoss
from wfe.models.modules.simple_cnn import CNN3D
from wfe.models.modules.unet3d import UNet3D
from wfe.models.modules.unet3d_encoder import UNet3DEncoder


class SegmentationModel(LightningModule):
    def __init__(self, in_channels, encoder=None, freeze_encoder=False):
        super().__init__()
        self.criterion = BCEWithLogitsLoss()
        self.encoder = encoder
        self.freeze_encoder = freeze_encoder
        self.model = get_model(self.encoder, in_channels, self.freeze_encoder)
        
    def forward(self, x):
        res = self.model(x)
        return res

    def training_step(self, batch, batch_idx):
        img_stack = batch['chip']
        label = batch['label']
        pred = self(img_stack)
        if len(pred.shape) == 4:
            pred = pred.squeeze(1)
            label = label.squeeze(1)
        loss = self.criterion(pred, label)

        sig_pred = torch.sigmoid(pred)
        acc = torchmetrics.functional.accuracy(sig_pred, label.int())
        iou = torchmetrics.functional.iou(sig_pred, label.int(), num_classes=2)
        self.log('train/loss', loss, prog_bar=True)
        self.log('train/acc', acc, prog_bar=True)
        self.log('train/iou', iou, prog_bar=True)
        return loss

    def validation_step(self, batch, batch_idx):
        img_stack = batch['chip']
        label = batch['label']
        pred = self(img_stack)
        if len(pred.shape) == 4:
            pred = pred.squeeze(1)
            label = label.squeeze(1)
        loss = self.criterion(pred, label)

        sig_pred = torch.sigmoid(pred)
        acc = torchmetrics.functional.accuracy(sig_pred, label.int())
        iou = torchmetrics.functional.iou(sig_pred, label.int(), num_classes=2)
        self.log('val/loss', loss, prog_bar=True)
        self.log('val/acc', acc, prog_bar=True)
        self.log('val/iou', iou, prog_bar=True)
        return loss

    def configure_optimizers(self):
        params = set(self.model.parameters())
        optimizer = torch.optim.Adam(params, lr=1e-3, weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer, 0.95)
        return [optimizer], [scheduler]

    def optimizer_zero_grad(self, epoch, batch_idx, optimizer, optimizer_idx):
        optimizer.zero_grad(set_to_none=True)


def get_model(encoder, in_channels, freeze_encoder_emb, model_choice='UNet3D'):
    if model_choice == 'CNN3D':
        model = CNN3D(in_channels)

    if model_choice == 'UNet3D':
        if encoder is None:
            print('something would be wrong',freeze_encoder_emb)
            encoder = UNet3DEncoder(in_channels=3)
            model = UNet3D(encoder, time_window=12, freeze_encoder=False)
        else:
            print('encoder is not none',freeze_encoder_emb)
            model = UNet3D(encoder, time_window=12, freeze_encoder=freeze_encoder_emb)
    return model
