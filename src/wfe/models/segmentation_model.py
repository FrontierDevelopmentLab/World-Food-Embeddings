import torch
import torchmetrics
from pytorch_lightning import LightningModule
from torch.nn import BCEWithLogitsLoss
from wfe.models.modules.simple_cnn import CNN3D
from wfe.models.modules.unet3d import UNet3D
from wfe.models.modules.unet3d_encoder import UNet3DEncoder
from wfe.models.wdsrnet3D_model import WDSRnet3D


class SegmentationModel(LightningModule):
    def __init__(
        self,
        in_channels,
        encoder=None,
        learning_rate: float = 0.03,
        momentum: float = 0.9,
        weight_decay: float = 1e-4,
        model_choice=None,
        **kwargs,
    ):
        super().__init__()
        self.save_hyperparameters()
        self.criterion = BCEWithLogitsLoss()
        self.encoder = encoder
        self.model = get_model(self.encoder, in_channels, model_choice, **kwargs)

    def forward(self, x):
        res = self.model(x)
        return res

    def training_step(self, batch, batch_idx):
        img_stack = batch['chip']
        label = batch['label']

        pred = self(img_stack)
        if len(pred.shape) == 4:
            pred = pred.squeeze(1)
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
        loss = self.criterion(pred, label)

        sig_pred = torch.sigmoid(pred)
        acc = torchmetrics.functional.accuracy(sig_pred, label.int())
        iou = torchmetrics.functional.iou(sig_pred, label.int(), num_classes=2)
        self.log('val/loss', loss, prog_bar=True)
        self.log('val/acc', acc, prog_bar=True)
        self.log('val/iou', iou, prog_bar=True)
        return loss

    def configure_optimizers(self):
        if self.hparams.model_choice == 'WDSRnet3D':
            optimizer = torch.optim.SGD(
                self.parameters(),
                self.hparams.learning_rate,
                momentum=self.hparams.momentum,
                weight_decay=self.hparams.weight_decay,
            )
            return optimizer
        else:
            params = set(self.model.parameters())
            optimizer = torch.optim.Adam(params, lr=self.hparams.learning_rate, weight_decay=1e-4)
            scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer, 0.95)
            return [optimizer], [scheduler]

    def optimizer_zero_grad(self, epoch, batch_idx, optimizer, optimizer_idx):
        optimizer.zero_grad(set_to_none=True)


def get_model(encoder, in_channels, model_choice='UNet3D', **kwargs):
    if model_choice == 'CNN3D':
        model = CNN3D(in_channels)
    elif model_choice == 'WDSRnet3D':
        model = WDSRnet3D(
            in_channels, **kwargs,
        )  # WDSRnet3D(3, 32, 8, 6, 1, 11, avg_pooling_size=512, classes=args.emb_dim)

    if model_choice == 'UNet3D':
        if encoder is None:
            encoder = UNet3DEncoder(in_channels=3)
            model = UNet3D(encoder, time_window=12, freeze_encoder=False)
        else:
            model = UNet3D(encoder, time_window=12, freeze_encoder=True)
    return model
