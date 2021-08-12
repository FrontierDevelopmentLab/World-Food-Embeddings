from typing import List, Tuple, Optional

import torch
from torch import nn
from torch import Tensor



class KroneckerTwin(nn.Module):

    def __init__(
        self,
        image_encoder: nn.Module,
        timeseries_encoder: nn.Module,
    ):
        """
        Input:
            image_encoder: backbone to encode an image.
            timeseries_encoder: backbone to encode a time-series of one pixel.
        """
        super().__init__()

        self.image_encoder = image_encoder
        self.timeseries_encoder = timeseries_encoder

    def forward(self, x: Tensor):
        '''
        Args:
            x: (B, C, T, H, W) tensor.
        Returns:
            z1, z2: spatio-temporal encodings that differ by permuting the order
            of spatial and temporal encoding.
        '''
        f = self.image_encoder
        h = self.timeseries_encoder

        B, C, T, H, W = x.shape

        ## Branch h(f(x))

        x1 = (x.permute(0, 2, 1, 3, 4)  # swap channels with time; (B, T, C, H, W)
              .view(B * T, C, H, W))  # revisits as batch-instances; (BT, C, H, W)
        _f = f(x1)  # spatial embedding; (BT, d)

        d = _f.shape[-1]
        _f = (_f.view(B, T, d)
              .permute(0, 2, 1)  # swap latent dim with time; (B, d, T)
              .view(B * d, T))  # latent dim as batch-instances; (Bd, T)
        z1 = h(_f)  # spatio-temporal embedding; (Bd, L)
        L = z1.shape[-1]
        z1 = (z1.view(B, d, L)
              .permute(0, 2, 1))  # (B, L, d)

        ## Branch f(h(x))

        x2 = (x.permute(0, 1, 3, 4, 2)  # swap space with time; (B, C, H, W, T)
              .view(B * C * H * W, T))  # pixels as batch-instances; (BCHW, T)
        _h = h(x2)  # (BCHW, L)

        L = _h.shape[-1]
        _h = (_h.view(B, C, H, W, L)
              .permute(0, 4, 1, 2, 3)  # swap latent dim with bands-space; (B, L, C, H, W)
              .view(B * L, C, H, W))  # latent dim as batch-instances; (BL, C, H, W)
        z2 = f(_h)  # spatio-temporal embedding; (BL, d)
        z2 = z2.view(B, L, d)

        return z1, z2



class KroneckerTwinLightning(LightningModule):
    def __init__(
        self,
        backbone,
        *args,
        **kwargs,
    ):
        super().__init__()
        self.save_hyperparameters()

        # create the encoders
        self.backbone = backbone

    def forward(self, x):
        '''
        Args:
            x: (B, C, T, H, W) tensor.
        Returns:
            z1, z2: spatio-temporal encodings that differ by permuting the order
            of spatial and temporal encoding.
        '''
        return self.backbone(x)

    def training_step(self, batch, batch_idx):
        x = batch
        z1, z2 = self(x)

        losses = []
        mse_z = F.mse_loss(z1, z2)
        losses.append(mse_z)

        log = {
            'train/mse_z': mse_z,
        }

        for i, acc in enumerate(accuracies):
            log[f'train/acc/subspace{i}'] = acc

        self.log_dict(log, on_step=True, on_epoch=False, prog_bar=True)
        return loss

    def validation_step(self, batch, batch_idx):
        if isinstance(batch, dict):
            img_q = batch['q']
            img_k = batch['k'][0]  # first item in the list of k's
        if self.hparams.emb_spaces == 1 and isinstance(img_k, torch.Tensor):
            img_k = [img_k]

        output, target = self(img_q, img_k)
        losses = []
        accuracies = []
        for out in output:
            losses.append(F.cross_entropy(out.float(), target.long()))
            accuracies.append(precision_at_k(out, target, top_k=(1,))[0])
        loss = torch.sum(torch.stack(losses))

        pos_logits = output[0][:, 0].mean()*self.hparams.softmax_temperature
        neg_logits = output[0][:, 1:].mean()*self.hparams.softmax_temperature
        log = {
            'val/loss': loss,
            'val/pos_dot': pos_logits,  # mean dot product of positives  (should be close to one)
            'val/neg_dot': neg_logits,  # mean dot product of negatives  (should be close to zero)
            'val/dif_dot': pos_logits - neg_logits,
        }
        for i, acc in enumerate(accuracies):
            log[f'val/acc/subspace{i}'] = acc

        self.log_dict(log, prog_bar=True)
        return loss

    def configure_optimizers(self):
        # self.hparams available because we called self.save_hyperparameters()
        params = chain(self.encoder_q.parameters(), self.heads_q.parameters())

        #optimizer = torch.optim.Adam(params, lr=self.hparams.learning_rate)
        optimizer = optim.SGD(params, self.hparams.learning_rate,
                              momentum=self.hparams.momentum,
                              weight_decay=self.hparams.weight_decay,)

        #scheduler = ExponentialLR(optimizer, 0.95)
        #scheduler = ReduceLROnPlateau(optimizer, mode='min', verbose=True,
        #                            factor=self.hparams.learning_rate_decay,
        #                            patience=self.hparams.learning_rate_patience,)
        scheduler = CosineAnnealingWarmRestarts(optimizer, T_0=10)

        #return [optimizer], [scheduler]
        return {'optimizer': optimizer, 'lr_scheduler': scheduler, 'monitor': 'val/loss'}

    #@staticmethod
    #def add_model_specific_args(parent_parser):
    #    parser = ArgumentParser(parents=[parent_parser], add_help=False)
    #    parser.add_argument('--base_encoder', type=str, default='resnet18')
    #    parser.add_argument('--emb_dim', type=int, default=128)
    #    parser.add_argument('--num_workers', type=int, default=32)
    #    parser.add_argument('--num_negatives', type=int, default=16384)
    #    parser.add_argument('--encoder_momentum', type=float, default=0.999)
    #    parser.add_argument('--softmax_temperature', type=float, default=0.07)
    #    parser.add_argument('--learning_rate', type=float, default=0.0001)  # 0.03
    #    parser.add_argument('--learning_rate_decay', type=float, default=0.5)
    #    parser.add_argument('--learning_rate_patience', type=int, default=5)
    #    parser.add_argument('--momentum', type=float, default=0.9)
    #    parser.add_argument('--weight_decay', type=float, default=1e-4)
    #    parser.add_argument('--batch_size', type=int, default=256)
    #    return parser


# utils
@torch.no_grad()
def concat_all_gather(tensor):
    """
    Performs all_gather operation on the provided tensors.
    *** Warning ***: torch.distributed.all_gather has no gradient.
    """
    tensors_gather = [
        torch.ones_like(tensor) for _ in range(torch.distributed.get_world_size())
    ]
    torch.distributed.all_gather(tensors_gather, tensor, async_op=False)

    output = torch.cat(tensors_gather, dim=0)
    return output


@torch.no_grad()
def batch_shuffle_ddp(x):  # pragma: no-cover
    """
    Batch shuffle, for making use of BatchNorm.
    *** Only support DistributedDataParallel (DDP) model. ***
    """
    # gather from all gpus
    batch_size_this = x.shape[0]
    x_gather = concat_all_gather(x)
    batch_size_all = x_gather.shape[0]

    num_gpus = batch_size_all // batch_size_this

    # random shuffle index
    idx_shuffle = torch.randperm(batch_size_all).cuda()

    # broadcast to all gpus
    torch.distributed.broadcast(idx_shuffle, src=0)

    # index for restoring
    idx_unshuffle = torch.argsort(idx_shuffle)

    # shuffled index for this gpu
    gpu_idx = torch.distributed.get_rank()
    idx_this = idx_shuffle.view(num_gpus, -1)[gpu_idx]

    return x_gather[idx_this], idx_unshuffle


@torch.no_grad()
def batch_unshuffle_ddp(x, idx_unshuffle):  # pragma: no-cover
    """
    Undo batch shuffle.
    *** Only support DistributedDataParallel (DDP) model. ***
    """
    # gather from all gpus
    batch_size_this = x.shape[0]
    x_gather = concat_all_gather(x)
    batch_size_all = x_gather.shape[0]

    num_gpus = batch_size_all // batch_size_this

    # restored index for this gpu
    gpu_idx = torch.distributed.get_rank()
    idx_this = idx_unshuffle.view(num_gpus, -1)[gpu_idx]

    return x_gather[idx_this]